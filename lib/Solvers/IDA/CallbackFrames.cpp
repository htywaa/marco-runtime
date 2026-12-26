// 中文：将已证明可隔离的标量调用绑定到工作线程私有帧，同步汇合后才接收整批结果。
// English: Bind isolated scalar calls to worker-private frames and accept a batch only after its workers join.
#include "CallbackFrames.h"
#ifdef SUNDIALS_ENABLE
#include "../SolverTiles.h"
#include "C2ReconstructionRuntime.h"
#include "ConstraintExecutionRuntime.h"
#include "StablePointValues.h"
#include "marco/Runtime/Simulation/Options.h"
#include "marco/Runtime/Support/MemoryManagement.h"
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <iostream>

namespace marco::runtime::sundials::ida {
#include "SparseRowLookup.inc"

CallbackFrames::Worker *CallbackFrames::active() {
  auto *scope = structured::Invocation::current();
  return scope ? scope->frame.callback : nullptr;
}

// Optional compiler evidence. The previous ABI is the fallback when the
// import or proof is missing. No IDA API participates in scalar execution.
// 中文：编译器只登记可隔离调用的地址子集；无证明的旧程序保留原路径。
extern "C" void marcoIDABindFrameCallbacks(void *owner, uint64_t n,
                                           const void *const *table) {
  static_cast<IDAInstance *>(owner)->bindFrameCallbacks(n, table);
}
void IDAInstance::bindFrameCallbacks(uint64_t n, const void *const *table) {
  if (initialized || callbackFrames || !n || n > 65536 || !table) {
    batchResidualRegistrationValid = false;
    return;
  }
  if (tiles::capacity(&threadPool) < 2 || n > batchAnalysisWork ||
      256 + 64 * n > batchAnalysisStorage ||
      !chargeBatchAnalysis(n, 256 + n * 64))
    return;
  callbackFrames = std::make_shared<CallbackFrames>(*this, n, table);
}
CallbackFrames::CallbackFrames(Owner &owner, uint64_t n,
                               const void *const *table)
    : x(owner) {
  for (uint32_t i = 0; i < n; ++i)
    allowed.emplace(table[i], i);
  if (marco::runtime::simulation::getOptions().profiling)
    measured.resize(n);
}
CallbackFrames::~CallbackFrames() {
  if (!marco::runtime::simulation::getOptions().profiling)
    return;
  // Ordinals refer to the frozen input bitcode, never to ASLR addresses.
  // 中文：旁录只报告本模块实际表序，不以函数名授予并行资格。
  for (size_t i = 0; i < measured.size(); ++i)
    if (measured[i])
      std::cerr << "[ida-worker-slot] slot=" << i << " count=" << measured[i]
                << "\n";
  for (unsigned i = 0; i < Roles; ++i) {
    auto &s = stats[i];
    if (s.calls)
      std::cerr << "[ida-worker-frame] role=" << i
                << " admitted=" << allowed.size() << " tiles=" << s.lanes
                << " calls=" << s.calls << " terms=" << s.points
                << " declined=" << s.replayed << "\n";
  }
}
bool CallbackFrames::charge(uint64_t n, uint64_t bytes) {
  return n <= x.batchAnalysisWork && bytes <= x.batchAnalysisStorage &&
         x.chargeBatchAnalysis(n, bytes);
}

// Physical worker index, not chunks, determines the seed footprint. The
// original AD prologue initializes every read seed at every invocation.
// 中文：上游保证槽与实参一一对应。只按物理并发数准备，保留原清零序。
void CallbackFrames::prepare() {
  direct.clear();
  workers.clear();
  epoch = x.basisEpoch;
  const auto p = tiles::capacity(&x.threadPool);
  if (p < 2 || x.constraintComponentExecutions.size() != 1 ||
      x.scalarEquationsNumber < 1024 || !x.precomputedAccesses ||
      x.constraintComponentExecutions.front()->hasSwitchCandidate ||
      x.evaluatingBasisCandidate || x.pendingBasisSwitch || allowed.empty())
    return;
  std::array<uint64_t, 64> extent{};
  size_t count = 0;
  for (const auto &family : x.jacobianFunctions)
    for (const auto &[fn, sizes] : family) {
      if (!fn)
        continue;
      if (sizes.size() > extent.size())
        return;
      count = std::max(count, sizes.size());
      for (size_t i = 0; i < sizes.size(); ++i) {
        if (!sizes[i] || sizes[i] > (1 << 20))
          return;
        extent[i] = std::max(extent[i], sizes[i]);
      }
    }
  uint64_t slots = 0;
  for (auto n : extent)
    slots += n;
  if (!charge(p * (slots + count + 1),
              p * (sizeof(Worker) + count * 48 + slots * 8 + 131072)))
    return;
  workers.resize(p);
  for (auto &w : workers) {
    w.owner = &x;
    w.frame.callback = &w;
    w.frame.elements = slots;
    w.frame.values.resize(slots);
    w.arena.resize(65536 / sizeof(std::max_align_t));
    w.storage.resize(8192);
    // Invocation-local double planes, not permanent IDs in the process
    // pool. The generated leaf can only borrow a live slot via the guard.
    // 中文：重绑定销毁旧帧，种子不在进程池中逐次累积。
    size_t offset = 0;
    for (size_t i = 0; i < count; ++i) {
      w.ids.push_back(i);
      w.seeds[i] = w.frame.values.data() + offset;
      offset += extent[i];
    }
    w.memory.seeds = w.seeds.data();
    w.memory.base = reinterpret_cast<std::byte *>(w.arena.data());
    w.memory.available = w.arena.size() * sizeof(std::max_align_t);
    w.memory.pool = x.memoryPoolId;
    w.memory.ids = w.ids.data();
  }
  // The sparse pattern is already immutable at this point. Do not wait
  // until after the optional finite publication work has consumed the
  // instance's analysis allowance. No refund, including on non-use.
  // 中文：绑定工作帧时预付真实局部列和一次耦合计划，后续试探不重领。
  couplingCredit = 0;
  auto *f = x.constraintComponentExecutions.front()->reconstruction.get();
  if (f && f->hierarchical()) {
    const auto n = f->layout.size, nnz = f->layout.columnIndices.size();
    if (n <= UINT32_MAX && nnz <= UINT32_MAX &&
        charge(n + nnz, 4 * (n + nnz))) {
      stamp.assign(n, 0);
      order.reserve(nnz);
      if (!f->columnWork.ready && !f->columnWork.jobs.capacity())
        reserve(f->columnWork, nnz);
      const auto nz = f->stableRows.size();
      if (nz <= UINT32_MAX && charge(nz + n, (nz + n) * sizeof(Job)))
        couplingCredit = nz + n;
    }
    if (!measured.empty())
      std::cerr << "[ida-worker-frame] prepaid=" << couplingCredit
                << " columnPairs=" << f->columnWork.jobs.capacity()
                << " remaining=" << x.batchAnalysisWork
                << " storage=" << x.batchAnalysisStorage << "\n";
  }
  const auto families = x.getNumOfVectorizedEquations();
  if (families > 65536 || !charge(families, families * sizeof(Direct)))
    return;
  direct.resize(families);
  for (const auto &g : x.directFamilies)
    if (!x.isLocalEquation(g.equation) && g.rows >= 48)
      prepareDirect(g.equation, direct[g.equation], g.rows);
}

uint64_t *structured::CallbackWorker::borrow(const void *key, uint64_t n) {
  if (!key || !n)
    return nullptr;
  for (unsigned i = 0; i < layouts; ++i)
    if (caches[i].layout == key) {
      if (caches[i].count != n)
        memory.decline();
      return storage.data() + caches[i].begin;
    }
  if (layouts == caches.size() || n > storage.size() - used)
    return nullptr;
  auto *start = storage.data() + used;
  std::fill_n(start, n, 0);
  caches[layouts++] = {key, used, n};
  used += n;
  return start;
}

// Only the committed event state of this owner is shared while the caller
// is awaiting the join. ProposalReadScope is thread local and never copied.
// 中文：不复制提案读作用域。只读等待并行汇合的本实例已提交事件侧。
void CallbackFrames::checkEventOwner(const Owner *owner) {
  if (auto *w = active(); w && w->owner != owner)
    w->memory.decline();
}
uint64_t *CallbackFrames::borrow(const void *key, uint64_t n) {
  auto *w = active();
  // A private one-word bitmap of completed error checks must never
  // survive a sweep, even when point values have a longer certificate.
  // 中文：只借当前遍历；旧钩子对超上限尺寸返回空指针，按全域执行。
  if (n == ((uint64_t(1) << 63) | 1)) {
    if (!w && !StablePointLease::freshTraversal())
      return nullptr;
    n = 1;
  }
  return w ? w->borrow(key, n) : StablePointLease::borrow(key, n);
}

// The decline boundary spans only a trivial loop and generated C leaves.
// A partial destination is never inspected or published before the join.
// 中文：只允许无析构的标量调用栈。越界、诊断或非有限时丢弃整片重算。
// Pins are local to this synchronous sweep. Preserve the current seed IDs,
// actual column coordinates and alpha for every individual scalar.
// 中文：原值仅在本轮同输入分片内有效，主元、方向和回调身份均逐项保留。
int CallbackFrames::invoke(Worker &w, const Task &t, uint64_t begin,
                           uint64_t end) {
  if (setjmp(w.memory.escape))
    return 1;
  for (uint64_t i = begin; i < end; ++i) {
    const Job &job = t.jobs[t.order ? t.order[i] : i];
    w.memory.used = 0;
    w.memory.count = job.seeds;
    double value;
    if (t.role == Residual)
      value = reinterpret_cast<ResidualFunction>(const_cast<void *>(job.fn))(
          t.time, job.row);
    else if (t.role == Private)
      value = reinterpret_cast<MarcoC2PrivateJacobianV2>(const_cast<void *>(
          job.local))(t.context, t.time, t.point, job.row, job.column, t.alpha,
                      w.memory.pool, w.ids.data());
    else
      value = reinterpret_cast<JacobianFunction>(const_cast<void *>(job.fn))(
          t.time, job.row, job.column, t.alpha, w.memory.pool, w.ids.data());
    if (!std::isfinite(value))
      return 1;
    t.out[job.out] = value;
  }
  return 0;
}

bool CallbackFrames::run(const Task &task, uint64_t n) {
  if (n < 48 || !enabled() || epoch != x.basisEpoch ||
      x.modelEvents.proposalActive())
    return false;
  unsigned p =
      std::min<size_t>(workers.size(), n / (task.role == Residual ? 24 : 48));
  if (p < 2)
    return false;
  auto &s = stats[task.role];
  ++s.calls;
  s.points += n;
  s.lanes += p;
  std::fenv_t saved;
  if (std::fegetenv(&saved))
    return false;
  const int status = tiles::run(
      x.threadPool, p, n, [&](unsigned lane, uint64_t first, uint64_t last) {
        if (active() || isolated::Call::current)
          return 1;
        Worker &w = workers[lane];
        structured::Invocation session(w.frame, x.threadPool);
        w.used = 0;
        w.layouts = 0;
        struct Guard {
          int previous = errno;
          ~Guard() {
            isolated::Call::current = nullptr;
            errno = previous;
          }
        } guard;
        isolated::Call::current = &w.memory;
        return invoke(w, task, first, last);
      });
  if (status) {
    ++s.replayed;
    // A decline may have interrupted the AD seed epilogue.
    // 中文：提前退出可能跳过恢复种子的尾段，重入前归零。
    for (auto &w : workers)
      std::fill(w.frame.values.begin(), w.frame.values.end(), 0.);
    std::fesetenv(&saved);
    return false;
  }
  if (!measured.empty())
    for (uint64_t i = 0; i < n; ++i)
      ++measured[allowed.at(
          task.jobs[task.order ? task.order[i] : i].target(task.role))];
  return true;
}

// The complete direct-column map is determined by this execution epoch.
// Rebuild on remapping. No numeric entry or raw row-storage pointer survives.
// 中文：按当前基的真实稀疏槽绑定坐标，跨重建只留位置，本遍写回原行。
void CallbackFrames::prepareDirect(Equation eq, Direct &d, uint64_t n) {
  const auto rank = x.getEquationRank(eq);
  if (rank > 4 || n > UINT32_MAX || !charge(n, n * (rank * 8 + sizeof(Job))))
    return;
  auto *res = reinterpret_cast<const void *>(x.residualFunctions[eq]);
  d.f.ready = eligible(res);
  if (d.f.ready)
    d.f.jobs.reserve(n);
  std::vector<int64_t> at;
  x.getEquationBeginIndices(eq, at);
  d.coordinates.resize(n * rank);
  // Count the actual access domain before optional indexing. The Schur fill
  // is not a bound on useful callback work. Reject oversize/ragged inputs.
  // 中文：先按真实读映射计费，不按含消元填充的外层行宽分配。
  uint64_t width = 0;
  bool jac = eq < x.jacobianFunctions.size();
  if (eq < x.variableAccesses.size())
    for (const auto &access : x.variableAccesses[eq]) {
      if (x.isLocalVariable(access.first))
        continue;
      if (x.getVariableRank(access.first) > 4)
        jac = false;
      ++width;
    }
  if (eq < x.variableRangeAccesses.size())
    for (const auto &[var, box] : x.variableRangeAccesses[eq]) {
      if (x.isLocalVariable(var))
        continue;
      uint64_t count = 1;
      if (box.size() > 4 || x.getVariableRank(var) > 4)
        jac = false;
      for (const auto &axis : box) {
        auto w = uint64_t(axis.end) - uint64_t(axis.begin);
        if (axis.end <= axis.begin || w > 65536 / count) {
          jac = false;
          break;
        }
        count *= w;
      }
      width += count;
      if (width > 65536) {
        jac = false;
        break;
      }
    }
  if (jac && width <= 65536 && width * n <= 1000000 &&
      charge(n * width + width, n * width * 88 + width * 224)) {
    d.slots.reserve(width * n);
    d.indices.reserve(width * n);
    d.j.jobs.reserve(width * n);
    d.values.reserve(width * n);
  } else
    jac = false;
  const auto off = x.equationOffsets[eq];
  for (uint64_t i = 0; i < n; ++i) {
    auto *coords = rank ? d.coordinates.data() + i * rank : nullptr;
    if (rank)
      std::copy_n(at.data(), rank, coords);
    if (d.f.ready)
      d.f.jobs.push_back({res, coords, nullptr, uint32_t(i), 0});
    if (jac) {
      auto &row = x.jacobianMatrixData[off + i];
      const auto cols = x.computeAccessedJacobianColumns(eq, at.data(), false);
      const bool sorted = orderedColumns(row);
      if (cols.size() > width)
        jac = false;
      for (auto &col : cols) {
        if (!jac || col.second.size() > 4 ||
            col.first >= x.jacobianFunctions[eq].size()) {
          jac = false;
          break;
        }
        auto &[fn, sizes] = x.jacobianFunctions[eq][col.first];
        const void *target = reinterpret_cast<const void *>(fn);
        if (!target || !eligible(target)) {
          jac = false;
          break;
        }
        auto index =
            x.variableOffsets[col.first] +
            getVariableFlatIndex(x.variablesDimensions[col.first], col.second);
        auto it = findColumn(row, index, sorted);
        if (it == row.end()) {
          jac = false;
          break;
        }
        auto &indices = d.indices.emplace_back();
        std::copy(col.second.begin(), col.second.end(), indices.begin());
        d.slots.push_back({uint32_t(i), uint32_t(it - row.begin())});
        d.j.jobs.push_back({target, coords, nullptr, uint32_t(d.j.jobs.size()),
                            uint32_t(sizes.size())});
      }
    }
    if (i + 1 < n && !advanceEquationIndices(at, x.equationRanges[eq])) {
      d.f.ready = false;
      return;
    }
  }
  if (!jac)
    return;
  d.values.resize(d.slots.size());
  for (size_t i = 0; i < d.values.size(); ++i)
    d.j.jobs[i].column = d.indices[i].data();
  d.j.ready = true;
}

bool CallbackFrames::visit(Equation eq, double t, double alpha, double *r) {
  if (eq >= direct.size() || !enabled())
    return false;
  auto &d = direct[eq];
  auto &terms = r ? d.f : d.j;
  const auto n = terms.jobs.size();
  const auto base = x.equationOffsets[eq];
  if (!terms.ready || !run({r ? Residual : Partial, terms.jobs.data(), t, alpha,
                            r ? r + base : d.values.data(), nullptr, nullptr},
                           n))
    return false;
  if (!r) {
    const auto rows = x.getEquationFlatSize(eq);
    for (uint64_t k = 0; k < rows; ++k)
      for (auto &entry : x.jacobianMatrixData[base + k])
        entry.second = 0;
    for (size_t i = 0; i < n; ++i) {
      auto &slot = d.slots[i];
      x.jacobianMatrixData[base + slot.row][slot.offset].second = d.values[i];
    }
  }
  if (marco::runtime::simulation::getOptions().profiling) {
    if (r)
      x.epochScalarResidualCalls += n;
    else
      x.epochScalarJacobianCalls += n;
  }
  return true;
}

// J12 and J21 use the original coupling descriptors. Prebind each output to
// its unique CSC slot. An uncertified member keeps that traversal serial.
// 中文：局部和外部两类方向各有唯一的 CSC 槽。不完整的证明不接管数值遍历。
bool CallbackFrames::reserve(Terms &terms, uint64_t n) {
  if (!enabled() || n < 48 || n > UINT32_MAX)
    return false;
  if (terms.jobs.capacity() >= n)
    return true;
  if (couplingCredit >= n)
    couplingCredit -= n;
  else if (!charge(n, n * sizeof(Job)))
    return false;
  terms.jobs.reserve(n);
  return true;
}
bool CallbackFrames::append(Terms &terms, Equation eq,
                            const std::vector<int64_t> &at,
                            const JacobianColumn &col, uint64_t target) {
  if (eq >= x.jacobianFunctions.size() ||
      col.first >= x.jacobianFunctions[eq].size() || target > UINT32_MAX)
    return false;
  auto &[fn, sizes] = x.jacobianFunctions[eq][col.first];
  auto *ptr = reinterpret_cast<const void *>(fn);
  if (!fn || !eligible(ptr))
    return false;
  terms.jobs.push_back({ptr, at.data(), col.second.data(), uint32_t(target),
                        uint32_t(sizes.size())});
  return true;
}

bool CallbackFrames::evaluate(Role role, const Terms &terms, double t,
                              double alpha, double *data) {
  return terms.ready &&
         run({role, terms.jobs.data(), t, alpha, data, nullptr, nullptr},
             terms.jobs.size());
}

// Gather the *requested* sparse coordinates. No dependency between rows of
// a Jacobian at an immutable point. Keep unknown effects as hard boundaries,
// and never repeat prefix discovery for an ineligible tail.
// 中文：同一输入上的独立偏导只做一次派发，孔洞不外包，已知行逐项复用。
// 无法证明的回调仍是边界，失败时整个区间交回原有顺序求值。
bool CallbackFrames::local(Group &g, Local &f, bool installed, double time,
                           const double *point,
                           const std::vector<uint64_t> *subset, double *out,
                           uint64_t &pos, uint64_t &next) {
  if (!enabled() || !f.hierarchical() || g.hasSwitchCandidate ||
      epoch != x.basisEpoch)
    return false;
  auto &l = f.layout;
  // One structural binding, two independently certified function addresses.
  // 中文：同一原行列只登记一次坐标，不混用原值和局部输入来源。
  auto &table = f.columnWork;
  auto &lease = f.originalRows;
  const size_t n = subset ? subset->size() : l.size;
  next = n;
  if (n - pos < 24 || n > l.size || l.size > UINT32_MAX)
    return false;
  auto at = [&](size_t p) { return subset ? (*subset)[p] : p; };
  if (!table.ready) {
    if (!table.jobs.empty() || !reserve(table, l.columnIndices.size()))
      return false;
    table.jobs.resize(l.columnIndices.size());
    for (uint64_t r = 0; r < l.size; ++r) {
      auto eq = g.localScalarRows[r].first;
      for (uint64_t k = l.rowPointers[r]; k < l.rowPointers[r + 1]; ++k) {
        const auto &b = f.jacobians[k];
        if (!b.evaluate)
          continue;
        const auto var =
            g.localScalarColumns[f.localForPrivate[l.columnIndices[k]]].first;
        if (eq >= x.jacobianFunctions.size() ||
            var >= x.jacobianFunctions[eq].size())
          return false;
        const auto &[fn, sizes] = x.jacobianFunctions[eq][var];
        auto *p = reinterpret_cast<const void *>(fn);
        auto *v = reinterpret_cast<const void *>(b.evaluate);
        table.jobs[k] = {p && eligible(p) ? p : nullptr,
                         b.rows->data(),
                         b.columns->data(),
                         uint32_t(k),
                         uint32_t(sizes.size()),
                         eligible(v) ? v : nullptr};
      }
    }
    table.ready = true;
  }
  if (order.capacity() < table.jobs.size() || stamp.size() < l.size) {
    if (!charge(l.size + table.jobs.size(), 4 * (l.size + table.jobs.size())))
      return false;
    order.reserve(table.jobs.size());
    stamp.assign(l.size, 0);
  }
  if (!++generation) {
    std::fill(stamp.begin(), stamp.end(), 0);
    ++generation;
  }
  order.clear();
  uint64_t end = pos;
  for (; end < n; ++end) {
    auto r = at(end);
    if (r >= l.size || stamp[r] == generation)
      return false;
    stamp[r] = generation;
    const auto first = l.rowPointers[r], last = l.rowPointers[r + 1];
    if (lease.active && (lease.ready[r] & 2)) {
      std::copy(lease.jacobian.begin() + first, lease.jacobian.begin() + last,
                out + first);
      continue;
    }
    bool valid = true;
    const auto count = order.size();
    for (auto k = first; k < last; ++k) {
      if (table.jobs[k].target(installed ? Original : Private))
        order.push_back(uint32_t(k));
      else if (!f.jacobians[k].evaluate)
        out[k] = f.jacobians[k].unitCoefficient;
      else {
        valid = false;
        break;
      }
    }
    if (!valid) {
      order.resize(count);
      next = end + 1;
      break;
    }
  }
  if (order.size() < 192)
    return false;
  if (!run({installed ? Original : Private, table.jobs.data(), time, 0, out,
            point, f.registration->descriptor.context, order.data()},
           order.size())) {
    next = n;
    return false;
  }
  if (lease.active) {
    for (auto i = pos; i < end; ++i) {
      auto r = at(i);
      if (lease.ready[r] & 2)
        continue;
      auto first = l.rowPointers[r], last = l.rowPointers[r + 1];
      std::copy(out + first, out + last, lease.jacobian.begin() + first);
      lease.ready[r] |= 2;
    }
  }
  pos = end - 1;
  return true;
}
} // namespace marco::runtime::sundials::ida
#endif
