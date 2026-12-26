// 中文：在当前布局下按方程族选择批量路径，保留原回调顺序和外层稀疏槽。
// English: Choose batching per equation family in the current layout, preserving callback order and outer sparse slots.
#ifdef SUNDIALS_ENABLE

#include "marco/Runtime/Solvers/IDA/Instance.h"
#include "ConstraintExecutionRuntime.h"
#include "StructuredKernelRegistry.h"
#include "StructuredInvocation.h"
#include "StructuredColoring.h"
#include "BatchPlanQuota.h"
#include "../SolverTiles.h"
#include "SchurProjection.h"
#include "C2ReconstructionRuntime.h"
#include "marco/Runtime/Simulation/Options.h"
#include "marco/Runtime/Solvers/IDA/Options.h"
#include "marco/Runtime/Solvers/IDA/Profiler.h"
#include "marco/Runtime/Solvers/KINSOL/Instance.h"
#include "marco/Runtime/Support/MemoryManagement.h"
#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <functional>
#include <iostream>
#include <limits>
#include <numeric>
#include <set>
#include <sstream>
#include <thread>
using namespace ::marco::runtime;
using namespace ::marco::runtime::sundials;
using namespace ::marco::runtime::sundials::ida;

namespace marco::runtime::sundials::ida {
#include "RuntimeDiagnosticsConfig.inc"

static uint64_t elapsedMillisecondsSince(
    std::chrono::steady_clock::time_point start) {
  auto elapsed = std::chrono::steady_clock::now() - start;
  return std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count();
}

static const char *getParallelIterationKindName(
    EquationsParallelIterationKind kind) {
  switch (kind) {
  case EquationsParallelIterationKind::Residuals:
    return "residual";
  case EquationsParallelIterationKind::Jacobian:
    return "Jacobian";
  }

  return "unknown";
}

static void printParallelIterationStats(
    EquationsParallelIterationKind kind,
    const std::vector<profiling::ParallelThreadWorkStats> &threadWork,
    const std::vector<std::thread::id> &threadIds) {
  std::cerr << "[IDA] " << getParallelIterationKindName(kind)
            << " parallel iteration work" << std::endl;

  for (size_t i = 0, e = threadWork.size(); i < e; ++i) {
    std::cerr << "  worker " << i << " (thread " << threadIds[i]
              << "): chunks=" << threadWork[i].chunks
              << ", scalar equations=" << threadWork[i].scalarEquations
              << std::endl;
  }
}

// Only one caller owns the legacy direction, prepared values, TLS lease and
// zero-seed fallback. Tiles may borrow disjoint slices after this binding.
// 每个外层族一个真实种子绑定。零种子也有合法空项，同一函数的不同变量
// 不共用可写种子。区间分块不扩增标量 AD 缓冲。
bool IDAInstance::prepareDirectFamilies() {
  if (!prepareStructuredFrame()) return false;
  const uint64_t count = getNumOfVectorizedEquations();
  uint64_t bytes = 0;
  if (!PreparationAccounting::multiply(count, sizeof(DirectFamily), bytes) ||
      !chargeRequiredPreparation(count, bytes))
    return false;
  directFamilies.clear();
  directFamilies.reserve(count);
  auto &pool = MemoryPoolManager::getInstance().get(memoryPoolId);
  for (Equation equation = 0; equation < count; ++equation) {
    auto n = getEquationFlatSize(equation);
    if (!n)
      continue;
    auto rank = getEquationRank(equation);
    if (!PreparationAccounting::multiply(rank, 2 * sizeof(int64_t), bytes) ||
        !chargeRequiredPreparation(rank, bytes))
      return false;
    auto &family = directFamilies.emplace_back();
    family.equation = equation;
    family.rows = n;
    getEquationIndicesFromFlatIndex(0, family.begin, equationRanges[equation]);
    getEquationEndIndices(equation, family.end);
    bool valid = true;
    iterateAccessedArrayVariables(equation, [&](Variable var) {
      if (!valid || equation >= jacobianFunctions.size() ||
          var >= jacobianFunctions[equation].size()) {
        valid = false;
        return;
      }
      const auto &sizes = jacobianFunctions[equation][var].second;
      if (!PreparationAccounting::multiply(sizes.size(), sizeof(uint64_t), bytes) ||
          bytes > UINT64_MAX - sizeof(DirectSeeds::value_type) - 4*sizeof(void*) ||
          !chargeRequiredPreparation(sizes.size() + 1,
              bytes + sizeof(DirectSeeds::value_type) + 4*sizeof(void*))) {
        valid = false;
        return;
      }
      auto &ids = family.seeds[var];
      ids.reserve(sizes.size());
      for (auto size : sizes) {
        if (!size || !PreparationAccounting::multiply(size, sizeof(double), bytes) ||
            !chargeRequiredPreparation(size, bytes)) {
          valid = false;
          return;
        }
        ids.push_back(pool.create(size));
      }
    });
    if (!valid) {
      std::cerr << "[IDA] Invalid or over-budget direct seed layout for equation "
                << equation << "\n";
      return false;
    }
  }
  if (callbackFrames) callbackFrames->prepare();
  return true;
}

// Preserve callback and failure order. V1/V2/V3 cover a whole family and
// promise no sub-range API. Never send their shared scratch to another thread.
// 族级决定只在当前行域和当前基有效。局部变量永不作外层种子。独立率方向
// 总是用原回调，之后仍在每一列叠加局部响应。
void IDAInstance::visitDirectFamilies(EquationsParallelIterationKind kind,
                                      bool combined, double time, double alpha, double *output,
                                      const int &failure, const DirectVisitor &visit) {
  const auto &simulation = marco::runtime::simulation::getOptions();
  const bool collect = simulation.debug || simulation.profiling;
  std::vector<profiling::ParallelThreadWorkStats> stats(collect ? 1 : 0);
  const bool residual = kind == EquationsParallelIterationKind::Residuals;
  const bool regular = !evaluatingBasisCandidate && !pendingBasisSwitch;
  const bool probe = isRuntimeIDAProbeEnabled();
  const auto start = probe ? std::chrono::steady_clock::now()
                           : std::chrono::steady_clock::time_point{};
  uint64_t processed = 0;
  std::optional<structured::Invocation> session;
  if (structuredFrame) session.emplace(*structuredFrame, threadPool);
  for (const auto &group : directFamilies) {
    const Equation eq = group.equation;
    const bool batch = regular &&
        (residual ? eq < batchResidualFunctions.size() &&
                        batchResidualFunctions[eq].function
                  : combined && eq < batchJacobianFunctions.size() &&
                        batchJacobianFunctions[eq].enabled);
    // Prepared values survive only an uninterrupted run of pure tangents.
    // 标量或未认证回调是屏障，不影响其它连续纯族共享同次准备值。
    if (combined && !residual && !batchPreparedAcrossFamilies &&
        (!batch || !batchJacobianFunctions[eq].pureTangent)) {
      for (auto &cache : batchPreparedGroups) {
        if (collect)
          epochPreparedPrimalValues += std::count(cache.ready.begin(),cache.ready.end(),uint8_t(1));
        std::fill(cache.ready.begin(),cache.ready.end(),0);
      }
    }
    if (batch) {
      visit(eq, group.begin, group.seeds, true);
    } else if (!(regular && (residual || combined) && !failure && callbackFrames &&
                 callbackFrames->visit(eq,time,alpha,output))) {
      auto indices = group.begin;
      do {
        visit(eq, indices, group.seeds, false);
      } while (advanceEquationIndicesUntil(indices, equationRanges[eq], group.end));
    }
    processed += group.rows;
    if (collect) {
      ++stats.front().chunks;
      stats.front().scalarEquations += group.rows;
    }
  }
  if (probe)
    std::cerr << "[ida-runtime-probe] " << getParallelIterationKindName(kind)
              << " iteration done scalar_equations=" << processed
              << " elapsed_ms=" << elapsedMillisecondsSince(start) << "\n";
  if (simulation.debug)
    printParallelIterationStats(kind, stats, {std::this_thread::get_id()});
  if (residual) {
    IDA_PROFILER_RESIDUALS_PARALLEL_WORK_RECORD(stats)
  } else {
    IDA_PROFILER_PARTIAL_DERIVATIVES_PARALLEL_WORK_RECORD(stats)
  }
}

bool IDAInstance::prepareBatchPrimalStorage() {
  for (auto &plan : batchJacobianFunctions) {
    if (!plan.enabled || !plan.preparedFunction) continue;
    if (!chargeBatchAnalysis(batchPreparedGroups.size() + 1)) continue;
    auto found = std::find_if(batchPreparedGroups.begin(), batchPreparedGroups.end(),
        [&](const auto &group) { return group.identity == plan.preparedIdentity; });
    if (found != batchPreparedGroups.end()) {
      if (found->values.size() != plan.preparedSlots) return false;
      plan.preparedGroup = std::distance(batchPreparedGroups.begin(), found);
      continue;
    }
    const uint64_t bytes = plan.preparedSlots * (sizeof(double) + 1) +
                           2 * sizeof(BatchPreparedGroup);
    // 中文：不能因请求过大的可选工作区耗尽剩余账本；只计实际预检工作并保留 V2。
    // Do not consume the remaining ledger merely by requesting an oversized
    // optional workspace; account for the actual preflight and keep V2.
    if (!chargeBatchAnalysis(1)) continue;
    if (bytes > batchAnalysisStorage) continue;
    if (!chargeBatchAnalysis(1, bytes)) continue;
    plan.preparedGroup = batchPreparedGroups.size();
    batchPreparedGroups.push_back({plan.preparedIdentity,
        std::vector<double>(plan.preparedSlots),
        std::vector<uint8_t>(plan.preparedSlots, 0)});
    if (marco::runtime::simulation::getOptions().profiling)
      std::cerr << "[ida-batch-preparation] group=" << plan.preparedGroup
                << " slots=" << plan.preparedSlots << "\n";
  }
  return true;
}

// Decide before building optional per-entry metadata. Both layouts consume
// the same registered V2 directions. Only the normal, unswitched one-field
// layout can bind a bit per colour as each required CSR entry is written.
// 中文：候选预付每列标签、每行一个 31 位掩码、每个种子槽及两向量。
// 实际覆盖仍由构造 CSR 的一趟访问逐位核验，禁止将此证明跨代复用。
bool IDAInstance::prepareStreamedColors() {
  const uint64_t n=scalarVariablesNumber;
  if (!frameElements || n<=batchAnalysisWork/16 || !n || n>UINT32_MAX ||
      scalarEquationsNumber!=n || variablesDimensions.size()!=1 ||
      variablesDimensions.front().rank()<2 ||
      variablesDimensions.front().rank()>3 ||
      stateVariablesMapping.size()!=1 || stateVariablesMapping.begin()->first ||
      getNumOfVectorizedEquations()!=1 || batchJacobianFunctions.size()!=1 ||
      !constraintComponents.empty() || !constraintComponentExecutions.empty() ||
      !constraintExecutionEpochs.empty() || !constraintStateSets.empty() ||
      pendingBasisSwitch || evaluatingBasisCandidate || basisEpoch ||
      modelEvents.isConfigured() || variableOffsets.empty() ||
      variableOffsets[0] || equationOffsets.empty() || equationOffsets[0])
    return true;
  auto &plan=batchJacobianFunctions.front();
  if (!plan.function || !plan.pureTangent || !plan.rowMetadataComplete ||
      plan.variables.size()!=1 || plan.variables.front() ||
      plan.count!=n || getEquationFlatSize(0)!=n ||
      structured::ColorStream::work(n)>batchAnalysisWork ||
      structured::ColorStream::storage(n)>batchAnalysisStorage) return true;
  if (!prepareStructuredFrame() || !structuredFrame) return false;
  structured::Coloring shape;
  shape.rank=variablesDimensions[0].rank();
  std::copy(variablesDimensions[0].begin(),variablesDimensions[0].end(),shape.extent.begin());
  structuredFrame->stream.prime(shape,n,[&](auto work,auto storage){
    return chargeBatchAnalysis(work,storage);
  });
  return true;
}

// 中文：在初始化或结构变更时建立颜色与 scatter；计算支持集可更精确，物理 CSR 顺序仍保持。
// English: Build colors and scatter at initialization or structural change; computation
// support may be tighter while physical CSR ordering is retained.
bool IDAInstance::prepareBatchJacobianPlans() {
  const uint64_t columns = getNumOfScalarVariables();
  if (structuredFrame && structuredFrame->stream.ready()) {
    if (batchJacobianFunctions.size()!=1 ||
        structuredFrame->stream.labels.size()!=columns) return false;
    auto &plan=batchJacobianFunctions[0];
    if (!plan.rowMetadataComplete || !plan.pureTangent || plan.count!=columns ||
        plan.enabled || plan.variables.size()!=1 || plan.variables[0])return false;
    plan.offsets={0};
    batchDirection.resize(columns);
    batchValues.resize(columns);
    plan.enabled=true;
    batchPreparedAcrossFamilies=true;
    if (marco::runtime::simulation::getOptions().profiling)
      std::cerr << "[ida-structured-stream] n=" << columns
                << " work=" << structured::ColorStream::work(columns)
                << " storage=" << structured::ColorStream::storage(columns)
                << " remaining=" << batchAnalysisWork
                << " word=" << structuredFrame->stream.active << "\n";
    return true;
  }
  // One transient incidence directory for both rounds of all families.
  // Bits enumerate physical scalar columns in their original order. Reset
  // only the columns actually used, including a partially rejected plan.
  // 两轮共用一个目录，位集仅用于有序访问；不保留全局列着色副本。
  const uint64_t masks = columns / 64 + !!(columns % 64);
  std::vector<std::vector<uint64_t>> users;
  std::vector<int64_t> color, forbidden;
  std::vector<uint64_t> live, active;
  // 中文：在细化消耗剩余可选预算前先保留保守计划和工作区，细化失败不能禁用它们。
  // Preserve conservative plans and workspace before spending the remaining
  // optional ledger on refinement. A missed refinement cannot disable them.
  bool exhaustedRefinement = false;
  for (bool refining : {false, true}) {
  if (refining && exhaustedRefinement) break;
  structured::BatchPlanQuota quota(columns,nonZeroValuesNumber,refining);
  if (!quota.pay(columns) || !quota.pay(nonZeroValuesNumber)) continue;
  auto pay = [&](uint64_t work, uint64_t bytes=0) { return quota.pay(work,bytes); };
  uint64_t maximumRows = 0;
  for (Equation equation = 0; equation < batchJacobianFunctions.size(); ++equation) {
    auto &registered = batchJacobianFunctions[equation];
    // A local row is not in the outer CSR. Its column directions cannot be
    // indexed through the outer offsets either. Only the direct part is
    // eligible here; Schur still adds the implicit response after this pass.
    // 逐族检查当前外层域。局部行和局部种子没有外层编号。
    if (!registered.function || !registered.rowMetadataComplete ||
        registered.count != getEquationFlatSize(equation) ||
        std::any_of(registered.variables.begin(), registered.variables.end(),
                    [&](Variable v) { return isLocalVariable(v); }))
      continue;
    BatchJacobianDescriptorV1 candidate;
    if (refining) {
      if (!registered.enabled || registered.supports.empty() ||
          !pay(registered.variables.size() + 1,
                               registered.variables.size() * sizeof(Variable)))
        continue;
      candidate.function = registered.function;
      candidate.count = registered.count;
      candidate.variables = registered.variables;
    }
    auto &plan = refining ? candidate : registered;
    if (marco::runtime::simulation::getOptions().profiling)
      std::cerr << "[ida-batch-plan] equation=" << equation
                << " refinement=" << refining
                << " rows=" << plan.count
                << " row_metadata_complete=" << plan.rowMetadataComplete
                << " remaining_work=" << quota.work
                << " remaining_storage=" << quota.storage << "\n";
    // The direct alternative is only considered for one complete field
    // when even the generic slot visits alone may exceed the remaining cap.
    // 无列偏移或跨族依赖；所有实际条目仍由同一散射消费者接收。
    if (!refining && plan.count == columns && columns &&
        batchJacobianFunctions.size() == 1 && variablesDimensions.size() == 1 &&
        plan.variables.size() == 1 && plan.variables[0] == 0 &&
        !variableOffsets.empty() && !variableOffsets[0] && !equationOffsets[0] &&
        jacobianMatrixData.size() == columns && variablesDimensions[0].rank() <= 3 &&
        columns >= 4096) {
      structured::Coloring hint;
      hint.rank = variablesDimensions[0].rank();
      std::copy(variablesDimensions[0].begin(), variablesDimensions[0].end(),
                hint.extent.begin());
      auto status = hint.prepare(jacobianMatrixData, plan,
          [&](auto work, auto bytes) { return pay(work, bytes); },
          quota.work, quota.storage);
      if (marco::runtime::simulation::getOptions().profiling)
        std::cerr << "[ida-structured-colors] status=" << status
                  << " colors=" << plan.colors.size() << " n=" << columns
                  << " work=" << quota.work
                  << " storage=" << quota.storage << "\n";
      if (status == structured::Coloring::Invalid) return false;
      if (status == structured::Coloring::Ready) {
        plan.offsets = {0};
        plan.enabled = true;
        maximumRows = plan.count;
        // Sole plan. Refinement must visit every conservative entry.
        // 仅此一族。若连逐项访问都不够，保留已检验的完整着色。
        uint64_t visits = 0;
        for (auto &group : plan.scatter) visits += group.size();
        exhaustedRefinement = visits > quota.work;
        continue;
      }
    }
    if (!refining && plan.count >= 4096 && variablesDimensions.size() > 1 &&
        constraintComponents.empty() && constraintExecutionEpochs.empty()) {
      auto result = structured::ColorStream::partition(
          jacobianMatrixData, variablesDimensions, variableOffsets,
          equationOffsets[equation], columns, plan, quota);
      if (result == structured::Coloring::Invalid) return false;
      if (result == structured::Coloring::Ready) {
        for (auto v : plan.variables) plan.offsets.push_back(variableOffsets[v]);
        plan.enabled = true;
        maximumRows = std::max(maximumRows,plan.count);
        if (marco::runtime::simulation::getOptions().profiling)
          std::cerr << "[ida-field-stream] equation=" << equation
                    << " colors=" << plan.colors.size() << "\n";
        continue;
      }
    }
    if (users.empty()) {
      using Incidence = std::vector<uint64_t>;
      const auto perColumn = sizeof(Incidence) + 3 * sizeof(uint64_t);
      if (columns > UINT64_MAX / (perColumn + sizeof(uint64_t)) ||
          !pay(columns + masks, columns * perColumn + masks * sizeof(uint64_t)))
        continue;
      users.resize(columns);
      color.assign(columns, -1);
      forbidden.assign(columns, -1);
      active.reserve(columns);
      live.resize(masks);
    }
    if (!pay(plan.count + active.size() * 2 + masks,
                             plan.count * sizeof(std::vector<uint64_t>)))
      continue;
    for (uint64_t column : active) {
      users[column].clear();
      color[column] = -1;
    }
    std::fill_n(forbidden.begin(), active.size(), -1);
    active.clear();
    const uint64_t first = equationOffsets[equation];
    bool available = true;
    // 中文：该 mask 只细化计算；物理 CSR 条目及顺序仍与注册完全一致，被排除条目明确赋零。
    // This mask refines computation only. Physical CSR entries and their order
    // remain exactly as registered; excluded entries are explicitly zeroed.
    std::vector<std::vector<uint8_t>> support;
    if (refining) {
      if (!pay(plan.count,
              plan.count * sizeof(std::vector<uint8_t>))) continue;
      support.resize(plan.count);
      uint64_t searchWork = 1;
      for (size_t size = variableOffsets.size(); size; size >>= 1) ++searchWork;
      for (uint64_t row = 0; row < plan.count && available; ++row) {
        const auto &entries = jacobianMatrixData[first + row];
        if (!pay(entries.size() * (registered.supports.size() + searchWork),
                                 entries.size())) {
          available = false;
          break;
        }
        support[row].reserve(entries.size());
        for (const auto &entry : entries) {
          if (entry.first < 0 || static_cast<uint64_t>(entry.first) >= columns)
            return false;
          auto upper = std::upper_bound(variableOffsets.begin(),
                                        variableOffsets.end(), entry.first);
          auto variable = std::distance(variableOffsets.begin(), upper) - 1;
          int32_t possible = 1;
          for (const auto &binding : registered.supports)
            if (binding.variable == static_cast<uint64_t>(variable)) {
              if (!pay(binding.queryWork)) {
                available = false;
                break;
              }
              possible = binding.function(row, entry.first - variableOffsets[variable]);
              break;
            }
          if (!available) break;
          if (possible != 0 && possible != 1) return false;
          support[row].push_back(possible);
        }
      }
    }
    auto supported = [&](uint64_t row, uint64_t entry) {
      return support.empty() || support[row][entry] != 0;
    };
    for (uint64_t row = 0; row < plan.count && available; ++row) {
      const auto &entries = jacobianMatrixData[first + row];
      if (!pay(entries.size(),
                               2 * entries.size() * sizeof(uint64_t))) {
        available = false;
        break;
      }
      for (uint64_t position = 0; position < entries.size(); ++position) {
        const auto &entry = entries[position];
        if (entry.first < 0 || static_cast<uint64_t>(entry.first) >= columns)
          return false;
        if (supported(row, position)) {
          auto col = uint64_t(entry.first);
          users[col].push_back(row);
          live[col / 64] |= uint64_t(1) << (col % 64);
        }
      }
    }
    if (!available) break; // chargeBatchAnalysis has exhausted the ledger.
    for (size_t i = 0; i < masks; ++i) {
      for (auto bits = live[i]; bits; bits &= bits - 1)
        active.push_back(i * 64 + __builtin_ctzll(bits));
      live[i] = 0;
    }
    // 中文：完整邻接列表相同的列构成可互换 clique，包含交错数组坐标。
    //       哈希只定位候选，每个接受组都核对完整列表；按首列访问组、按标量顺序访问成员，保证着色确定性。
    // Equal complete incidence lists identify a clique of interchangeable
    // columns, including interleaved array coordinates. Hashes only locate
    // candidates: every accepted group checks the full list. Visit groups by
    // their first column and members in scalar order for deterministic coloring.
    std::unordered_map<uint64_t, std::vector<uint64_t>> candidates;
    std::vector<std::vector<uint64_t>> groups;
    for (uint64_t column : active) {
      if (!pay(users[column].size() + 1, 2 * sizeof(uint64_t))) {
        available = false;
        break;
      }
      uint64_t hash = 14695981039346656037ull;
      for (uint64_t row : users[column])
        hash = (hash ^ row) * 1099511628211ull;
      auto found = candidates.find(hash);
      uint64_t selectedGroup = groups.size();
      if (found != candidates.end()) {
        for (uint64_t index : found->second) {
          if (!pay(users[column].size() + 1)) {
            available = false;
            break;
          }
          if (users[column] == users[groups[index].front()]) {
            selectedGroup = index;
            break;
          }
        }
      }
      if (!available) break;
      if (selectedGroup == groups.size()) {
        if (!pay(1, 128 + 2 * sizeof(groups.front()))) {
          available = false;
          break;
        }
        candidates[hash].push_back(selectedGroup);
        groups.emplace_back();
      }
      groups[selectedGroup].push_back(column);
    }
    uint64_t colors = 0;
    for (const auto &group : groups) {
      if (!available) break;
      const uint64_t column = group.front();
      // 中文：所有成员在 clique 外具有相同邻居；只检查一次这些邻居，再为组内成员分配不同颜色。
      // All members have exactly the same neighbors outside their own clique.
      // Inspect those neighbors once and assign a different color to each member.
      for (uint64_t row : users[column]) {
        const auto &entries = jacobianMatrixData[first + row];
        if (!pay(entries.size())) {
          available = false;
          break;
        }
        for (uint64_t position = 0; position < entries.size(); ++position)
          if (supported(row, position) && color[entries[position].first] >= 0)
            forbidden[color[entries[position].first]] = column;
      }
      if (!available) break;
      uint64_t selected = 0;
      for (uint64_t member : group) {
        while (selected < colors && forbidden[selected] == static_cast<int64_t>(column)) {
          if (!pay(1)) {
            available = false;
            break;
          }
          ++selected;
        }
        if (!available) break;
        color[member] = selected;
        colors = std::max(colors, ++selected);
      }
    }
    // 中文：独立检查已接受行的颜色不变量；着色错误是内部缺陷，不能当作优化未命中或发布错误计划。
    // Independently check the accepted row-color invariant; a coloring bug
    // is not an optimization miss and must not publish an incorrect plan.
    std::fill_n(forbidden.begin(), active.size(), -1);
    for (uint64_t row = 0; row < plan.count && available; ++row) {
      const auto &entries = jacobianMatrixData[first + row];
      if (!pay(entries.size())) {
        available = false;
        break;
      }
      for (uint64_t position = 0; position < entries.size(); ++position) {
        if (!supported(row, position)) continue;
        const auto &entry = entries[position];
        int64_t selected = color[entry.first];
        if (selected < 0 || static_cast<uint64_t>(selected) >= columns ||
            forbidden[selected] == static_cast<int64_t>(row))
          return false;
        forbidden[selected] = row;
      }
    }
    if (!available || !colors ||
        !pay(2 * active.size(), colors * sizeof(std::vector<uint64_t>) +
                                               2 * active.size() * sizeof(uint64_t)))
      continue;
    plan.colors.resize(colors);
    for (uint64_t column : active)
      plan.colors[color[column]].push_back(column);
    if (!pay(plan.count, colors * sizeof(plan.scatter.front())))
      continue;
    plan.scatter.resize(colors);
    for (uint64_t row = 0; row < plan.count; ++row) {
      const auto &entries = jacobianMatrixData[first + row];
      if (!pay(entries.size(),
              2 * entries.size() * sizeof(std::pair<uint64_t, uint64_t>))) {
        available = false;
        break;
      }
      for (uint64_t entry = 0; entry < entries.size(); ++entry) {
        if (supported(row, entry))
          plan.scatter[color[entries[entry].first]].emplace_back(row, entry);
        else
          plan.structuralZeros.emplace_back(row, entry);
      }
    }
    if (!available) {
      plan.colors.clear();
      plan.scatter.clear();
      plan.structuralZeros.clear();
      continue;
    }
    plan.offsets.reserve(plan.variables.size());
    for (Variable variable : plan.variables)
      plan.offsets.push_back(variableOffsets[variable]);
    plan.enabled = true;
    if (marco::runtime::simulation::getOptions().profiling)
      std::cerr << "[ida-batch-support] equation=" << equation
                << " predicates=" << (refining ? registered.supports.size() : 0)
                << " pure_tangent=" << registered.pureTangent
                << " structural_zeros=" << plan.structuralZeros.size()
                << " colors=" << colors << " rows=" << plan.count
                << " remaining_work=" << quota.work << "\n";
    maximumRows = std::max(maximumRows, plan.count);
    if (refining) {
      registered.colors = std::move(candidate.colors);
      registered.scatter = std::move(candidate.scatter);
      registered.offsets = std::move(candidate.offsets);
      registered.structuralZeros = std::move(candidate.structuralZeros);
    }
  }
  if (refining) break;
  if (!maximumRows)
    return true;
  if (!pay(1, (columns + 2 * maximumRows) * sizeof(double))) {
    for (auto &plan : batchJacobianFunctions) {
      plan.enabled = false;
      plan.colors.clear();
      plan.scatter.clear();
      plan.offsets.clear();
      plan.structuralZeros.clear();
    }
    return true;
  }
  batchDirection.resize(columns);
  batchValues.resize(maximumRows);
  batchBaseline.resize(maximumRows);
  // 中文：保守计划及必需工作区已经存在，可选 preparation 不适配时不能禁用它们。
  // Conservative plans and their mandatory workspace already exist. Optional
  // preparation cannot disable them when it does not fit.
  if (!prepareBatchPrimalStorage()) return false;
  }
  // 中文：标量后备或未认证 V1 方程族可能有可见副作用；此时 preparation 仅限同族的颜色遍历。
  //       不能仅因时间相同就跨中间回调传递准备结果。
  // A scalar fallback or uncertified V1 family may have observable effects.
  // In that case keep preparation local to one family's color sweep, never
  // transport it across intervening callbacks merely because time is equal.
  batchPreparedAcrossFamilies =
      batchJacobianFunctions.size() == getNumOfVectorizedEquations() &&
      std::all_of(batchJacobianFunctions.begin(), batchJacobianFunctions.end(),
          [](const auto &plan) { return plan.enabled && plan.pureTangent; });
  return true;
}

// 中文：方向 seed 每颜色重置；只有已认证纯 tangent 路径可省零 seed baseline，准备值只属于当前回调。
// English: Reset direction seeds per color; only certified pure tangent may omit the zero-seed
// baseline, and prepared values belong to this callback.
int IDAInstance::evaluateBatchJacobian(Equation equation, double time,
                                       double alpha) {
  auto &plan = batchJacobianFunctions[equation];
  assert(plan.enabled);

  for (const auto &location : plan.structuralZeros)
    jacobianMatrixData[equationOffsets[equation] + location.first]
                      [location.second].second = 0;
  std::fill(batchDirection.begin(), batchDirection.end(), 0);
  auto evaluate = [&](double *output, bool baseline) {
    if (marco::runtime::simulation::getOptions().profiling) {
      ++epochBatchJacobianCalls;
      epochBatchJacobianBaselines += baseline;
    }
    int result;
    if (plan.preparedGroup < batchPreparedGroups.size()) {
      if (!batchPreparedScopeActive || baseline) return -1;
      auto &group = batchPreparedGroups[plan.preparedGroup];
      result = plan.preparedFunction(time, alpha, batchDirection.data(),
          plan.offsets.data(), output, plan.count, group.values.data(),
          group.ready.data());
    } else {
      result = plan.function(time, alpha, batchDirection.data(),
                             plan.offsets.data(), output, plan.count);
    }
    if (result)
      return result < 0 ? -1 : 1;
    for (uint64_t row = 0; row < plan.count; ++row)
      if (!std::isfinite(output[row]))
        return 1;
    return 0;
  };
  if (structuredFrame && structuredFrame->stream.ready())
    return structuredFrame->stream.apply(jacobianMatrixData,batchDirection,batchValues,evaluate);
  if (!plan.pureTangent)
    if (int result = evaluate(batchBaseline.data(), true))
      return result;
  for (uint64_t color = 0; color < plan.colors.size(); ++color) {
    for (uint64_t column : plan.colors[color])
      batchDirection[column] = 1;
    if (int result = evaluate(batchValues.data(), false))
      return result;
    for (const auto &location : plan.scatter[color]) {
      auto &entry = jacobianMatrixData[equationOffsets[equation] + location.first]
                                      [location.second];
      entry.second = plan.pureTangent ? batchValues[location.first]
          : batchValues[location.first] - batchBaseline[location.first];
      if (!std::isfinite(entry.second)) return 1;
    }
    for (uint64_t column : plan.colors[color])
      batchDirection[column] = 0;
  }
  return 0;
}

// A rejected descriptor never starts a tile. A failing kernel is not retried:
// the existing transaction owns all partially written scratch and rollback.
// 拒绝无效视图。已启动的核失败后由外层原事务回滚，不转标量重跑。
int structured::execute(MarcoRangeKernelFn fn, const MarcoRangeKernelDesc &d,
                        double t, int64_t begin, int64_t end, void *scratch) {
  if (!fn || !std::isfinite(t) || !valid(d,begin,end)) return -1;
  return begin==end ? 0 : fn(t,&d,begin,end,scratch);
}
// Maximal unit-stride runs; a requested subset can shorten any run.
// 每个起点记录连续后缀长度。请求子集、缓存已命中行均可截短实际调用。
void structured::plan(const Lane *lanes, uint64_t n, Run *runs) {
  for (uint64_t i=n;i-->0;) {
    const auto &a=lanes[i];
    if (!a.family) continue;
    auto &r=runs[i];
    r={1,a.lhs,a.rhs,0,a.family->residual};
    if (i+1<n && lanes[i+1].family==a.family &&
        lanes[i+1].lhs==a.lhs+1 && lanes[i+1].rhs==a.rhs+1)
      r.length+=runs[i+1].length;
  }
}

void structured::planCopy(Run &run, const Run *next, const Lane &lane,
                          uint64_t target, const Lane *nextLane) {
  if (!lane.family || (target!=lane.lhs && target!=lane.rhs)) return;
  run={1,0,target==lane.lhs?lane.rhs:lane.lhs,target,lane.family->recover};
  if (next && nextLane && nextLane->family==lane.family && next->length &&
      next->target==target+1 && next->right==run.right+1)
    run.length+=next->length;
}

int structured::dispatch(const Run &run, unsigned role, double t,
                         const double *point, double *out, int64_t size,
                         ThreadPool *pool) {
  // Read-only borrow. Never install the pointer in the registered family.
  // 输入只读。重定位后不保留任何跨试探指针。
  if (!point || !out || size<=0 || uint64_t(size)>run.length) return -1;
  auto *p=const_cast<double *>(point);
  MarcoStridedSlice in[]={{p+run.right,0,1,size},{p+run.left,0,1,size}};
  MarcoStridedSlice result{out,0,1,size};
  MarcoRangeKernelDesc desc{role,1,{0},{size},{1},in,
      role==MARCO_RANGE_C2_RECOVER?1u:2u,&result,1,nullptr};
  // Current generated copy/difference bodies stream at most three doubles
  // per lane. Require >= 256 KiB of traffic per tile even for the copy.
  // 仅已登记的纯区间核。每块至少 256 KiB 搬运量，小族直接在调用线程运行。
  constexpr uint64_t grain = 16384;
  if (pool && size >= 2 * int64_t(grain)) {
    const unsigned count = std::min<uint64_t>(tiles::capacity(pool), size / grain);
    if (count > 1) {
      if (!std::isfinite(t) || !run.fn || !valid(desc, 0, size)) return -1;
      return tiles::run(*pool, count, size, [&](unsigned, int64_t lo, int64_t hi) {
        return run.fn(t, &desc, lo, hi, nullptr);
      });
    }
  }
  return execute(run.fn,desc,t,0,size);
}
} // namespace marco::runtime::sundials::ida
#endif
