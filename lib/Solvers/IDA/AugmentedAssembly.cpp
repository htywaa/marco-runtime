// 中文：在当前基上拼接外层与局部原行，独立核验稀疏布局和数值健康。
// English: Assemble outer and original local rows in the current basis. Check sparsity and numerical health independently.
#include "AugmentedLinearSolver.h"
#ifdef SUNDIALS_ENABLE
#include "C2ReconstructionHealth.h"
#include "ConstraintExecutionRuntime.h"
#include "FixedTimeExecution.h"
#include "marco/Runtime/Simulation/Options.h"
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>

namespace marco::runtime::sundials::ida {
#include "SparseRowLookup.inc"

AugmentedLinearSolver::Result AugmentedLinearSolver::pattern(Group &g,
                                                             Frame &f) {
  // One current, source-certified closure with no incoming local columns.
  // Missing stable indexing is not evidence that all other columns are zero.
  // 中文：只处理已有完整外部转置的一组。跨组或缺少转置仍用原拓扑路径。
  if (!g.dependencies.empty() || !g.hasCoordinateChart ||
      f.stableColumnOffsets.empty() || !f.current ||
      f.trial.epoch != f.layout.epoch || x.pendingBasisSwitch || x.evaluatingBasisCandidate ||
      !x.precomputedAccesses || g.outerCouplingColumns.empty())
    return decline("layout", true);
  if (x.scalarVariablesNumber > 1000000 || g.localScalars > 1000000 ||
      x.nonZeroValuesNumber > 100000000 ||
      f.layout.columnIndices.size() > 8000000 || f.stableRows.size() > 8000000)
    return decline("size", true);
  n = x.scalarVariablesNumber;
  m = g.localScalars;
  const auto count = g.outerCouplingColumns.size();
  if (n <= 0 || m <= 0 || uint64_t(n) != x.jacobianMatrixData.size() ||
      uint64_t(m) != f.layout.size || g.localScalarRows.size() != size_t(m) ||
      f.layout.rowPointers.size() != size_t(m) + 1 ||
      f.layout.rowPointers.back() != f.layout.columnIndices.size() ||
      f.privateForLocal.size() != size_t(m) ||
      f.localForPrivate.size() != size_t(m) ||
      f.stableColumnOffsets.size() != count + 1 ||
      f.stableColumnOffsets.front() ||
      f.stableColumnOffsets.back() != f.stableRows.size())
    return Result::Invalid;

  // Count once, then transpose in original row order. Store identities and
  // offsets, never a previous residual, coefficient or model pointer.
  // 中文：行域、列映射按真实读取建立。只运输位置，不借前次系数。
  if (!x.chargeRequiredPreparation(n + m + x.nonZeroValuesNumber,
                                   128 * (n + m + 1)))
    return Result::Invalid;
  const Index size = n + m;
  starts.assign(size + 1, 0);
  auto flat = [&](const JacobianColumn &v) -> Index {
    return x.variableOffsets[v.first] +
           getVariableFlatIndex(x.variablesDimensions[v.first], v.second);
  };
  // isLocalVariable also excludes every standby handle from IDA. Only
  // remove a registered alternative if *no* active owner in any domain
  // claims it. A missing coordinate of a live handle is still a hard miss.
  // 只排除本代次完全未启用的候选句柄，不能把活动域中的孔洞当作零。
  const auto standby = [&](Variable v) {
    for (const auto &d : x.constraintVariableExecutions)
      if (d.variable == v) return false;
    bool inactive = false;
    for (const auto &d : x.constraintExecutionEpochVariables) {
      if (d.variable != v) continue;
      const auto active = x.activeConstraintStateSets.find(d.domainId);
      if (active == x.activeConstraintStateSets.end() || active->second == d.epochId)
        return false;
      inactive = true;
    }
    for (const auto &d : x.constraintStateSetVariables) {
      if (d.variable != v) continue;
      const auto active = x.activeConstraintStateSets.find(d.componentId);
      if (active == x.activeConstraintStateSets.end() || active->second == d.stateSetId)
        return false;
      inactive = true;
    }
    return inactive;
  };
  auto add = [&](Index c) -> bool {
    if (c < 0 || c >= size)
      return false;
    ++starts[c + 1];
    return true;
  };
  for (Equation eq = 0; eq < x.equationRanges.size(); ++eq) {
    if (x.isLocalEquation(eq) || !x.getEquationFlatSize(eq))
      continue;
    std::vector<int64_t> at;
    x.getEquationBeginIndices(eq, at);
    do {
      const auto index = x.equationOffsets[eq] +
                         getEquationFlatIndex(at, x.equationRanges[eq]);
      if (index >= uint64_t(n))
        return Result::Invalid;
      auto &slots = x.jacobianMatrixData[index];
      auto cols = x.computeAccessedJacobianColumns(eq, at.data(), true);
      const bool sorted = orderedColumns(slots);
      if (!x.chargeRequiredPreparation(cols.size(),
                                       cols.size() * (128 + 8 * at.size())))
        return Result::Invalid;
      for (const auto &column : cols) {
        if (x.isLocalVariable(column.first)) {
          auto it = g.localColumnIndices.find(column);
          if (it == g.localColumnIndices.end()) {
            if (standby(column.first)) continue;
            return decline("partial-chart",true);
          }
          if (it->second >= uint64_t(m))
            return Result::Invalid;
          auto c = n + Index(f.privateForLocal[it->second]);
          if (c < n || !add(c))
            return Result::Invalid;
          local.push_back({eq, at, it->second, c});
        } else {
          auto c = flat(column);
          auto slot = findColumn(slots, c, sorted);
          if (slot == slots.end() || c >= n || !add(c))
            return Result::Invalid;
          direct.push_back({Index(index), slot - slots.begin(), c});
        }
      }
    } while (advanceEquationIndices(at, x.equationRanges[eq]));
  }
  const uint64_t terms = direct.size() + local.size() + f.stableRows.size() +
                         f.layout.columnIndices.size();
  if (policy == C2Linear::Automatic && g.componentOuterCouplingColumns.size() <= 1 &&
      x.nonZeroValuesNumber < 2 * terms)
    return decline("ratio", true);
  if (terms > 8000000 || terms > uint64_t(std::numeric_limits<Index>::max()))
    return decline("storage", true);
  // 中文：展开前限制比较矩阵的填充和中间稀疏乘积。
  // Cap comparison fill and intermediate sparse products before expansion.
  if (!x.chargeRequiredPreparation(
          32 * terms + 32 * uint64_t(m),
          224 * terms + 24 * 64 * (m + f.layout.columnIndices.size()) +
              384 * uint64_t(size)))
    return Result::Invalid;
  outerIndex.reserve(count);
  external.reserve(f.stableRows.size());
  for (size_t i = 0; i < count; ++i) {
    const auto &column = g.outerCouplingColumns[i];
    if (x.isLocalVariable(column.first))
      return Result::Invalid;
    auto c = flat(column);
    if (c < 0 || c >= n)
      return Result::Invalid;
    outerIndex.push_back(c);
    auto lo = f.stableColumnOffsets[i], hi = f.stableColumnOffsets[i + 1];
    if (lo > hi || hi > f.stableRows.size())
      return Result::Invalid;
    for (auto k = lo; k < hi; ++k) {
      auto r = f.stableRows[k];
      if (r >= uint64_t(m) || g.isTransported(r) || !add(c))
        return Result::Invalid;
      external.push_back({i, r, c});
    }
  }
  for (auto c : f.layout.columnIndices)
    if (c >= uint64_t(m) || !add(n + c))
      return Result::Invalid;
  std::partial_sum(starts.begin(), starts.end(), starts.begin());
  if (uint64_t(starts.back()) != terms)
    return Result::Invalid;
  auto next = starts;
  row.resize(terms);
  matrix.resize(terms);
  auto bind = [&](Index &c, Index r) {
    c = next[c]++;
    row[c] = r;
  };
  for (auto &entry : direct)
    bind(entry.out, entry.r);
  for (auto &entry : local)
    bind(entry.out,
         x.equationOffsets[entry.eq] +
             getEquationFlatIndex(entry.at, x.equationRanges[entry.eq]));
  for (auto &entry : external)
    bind(entry.out, n + entry.r);
  privateSlots.reserve(f.layout.columnIndices.size());
  for (Index r = 0; r < m; ++r) {
    for (auto k = f.layout.rowPointers[r]; k < f.layout.rowPointers[r + 1];
         ++k) {
      Index out = n + f.layout.columnIndices[k];
      bind(out, n + r);
      privateSlots.push_back(out);
    }
  }
  for (Index i = 0; i < size; ++i) {
    if (next[i] != starts[i + 1])
      return Result::Invalid;
    for (Index z = starts[i] + 1; z < starts[i + 1]; ++z)
      if (row[z - 1] >= row[z])
        return Result::Invalid;
  }
  weights = N_VClone(x.variablesVector);
  if (!weights)
    return Result::Invalid;
  bounds.resize(m);
  solution.resize(size);
  scaled.resize(terms);
  rowscale.resize(size);
  colscale.resize(size);
  update.resize(size);
  residual.resize(size);
  scale.resize(size);
  // Bind immutable coupling columns only after exact CSC uniqueness.
  // 中文：原始 CSR 和 CSC 唯一性校验后再发放本图的并行坐标。
  if (auto *w = x.callbackFrames.get(); !atPoint && w) {
    if (w->reserve(localJobs, local.size()))
      localJobs.ready =
          std::all_of(local.begin(), local.end(), [&](const auto &e) {
            return w->append(localJobs, e.eq, e.at,
                             g.localScalarColumns[e.local], e.out);
          });
    if (w->reserve(exteriorJobs, external.size()))
      exteriorJobs.ready =
          std::all_of(external.begin(), external.end(), [&](const auto &e) {
            const auto &[eq, at] = g.localScalarRows[e.r];
            return w->append(exteriorJobs, eq, at,
                             g.outerCouplingColumns[e.column], e.out);
          });
  }
  layout = &f;
  epoch = x.basisEpoch;
  return Result::Ready;
}

bool AugmentedLinearSolver::healthy(Group &g, Frame &f, const Vector &j) {
  if (!weights || f.responseRoles.size() != size_t(m))
    return false;
  if (atPoint) {
    // Fixed-state verification uses current physical-value weights,
    // never the integrator's potentially different internal vector.
    // 按物理值建立图的误差权重，率响应不得代替它。
    auto *out = N_VGetArrayPointer(weights);
    auto *absolute = N_VGetArrayPointer(x.tolerancesVector);
    if (!out || !absolute)
      return false;
    std::fill_n(out, n, 0.);
    for (Variable v = 0; v < x.getNumOfArrayVariables(); ++v) {
      if (x.isLocalVariable(v))
        continue;
      const auto &dims = x.variablesDimensions[v];
      auto c = x.variableOffsets[v];
      for (auto i = dims.indicesBegin(), end = dims.indicesEnd(); i != end;
           ++i, ++c) {
        if (c >= uint64_t(n))
          return false;
        auto value = x.algebraicAndStateVariablesGetters[v](*i);
        auto w = absolute[c] + getOptions().relativeTolerance * std::abs(value);
        if (!(w > 0) || !std::isfinite(w))
          return false;
        out[c] = 1 / w;
      }
    }
  } else if (IDAGetErrWeights(x.idaMemory, weights) != IDA_SUCCESS)
    return false;
  const double *ew = N_VGetArrayPointer(weights);
  if (!ew)
    return false;
  std::fill(bounds.begin(), bounds.end(), 0);
  for (const auto &e : external) {
    auto weight = ew[outerIndex[e.column]];
    if (!(weight > 0) || !std::isfinite(weight))
      return false;
    const double perturbation = 1.0 / weight;
    if (!(perturbation > 0) || !std::isfinite(perturbation))
      return false;
    auto v = std::abs(static_cast<long double>(matrix[e.out])) * perturbation;
    bounds[e.r] = std::max(bounds[e.r], v);
  }
  if (!comparison.enclose(f.layout.rowPointers, f.layout.columnIndices, j,
                          bounds, response))
    return false;
  // Only the upper bounds enter a temporary certificate. They must satisfy
  // the original classification, including chart and all condition layers.
  // 中文：上界只用于证明健康，绝不覆盖原始响应统计或触发猜测的换基。
  auto health = f.health;
  health.responseAvailable = true;
  double chart = 0;
  for (Index i = 0; i < m; ++i) {
    const auto c = f.localForPrivate[i];
    auto nominal = g.solver->getScalarVariableNominal(c);
    if (!std::isfinite(nominal) || !(nominal > 0) ||
        response[i] >= std::numeric_limits<double>::max())
      return false;
    double a = std::nextafter(double(response[i] / nominal), INFINITY);
    if (!std::isfinite(a))
      return false;
    health.originalResponseAmplification =
        std::max(health.originalResponseAmplification, a);
    if (f.responseRoles[c] & Frame::FeedbackRole)
      health.feedbackResponseAmplification =
          std::max(health.feedbackResponseAmplification, a);
    if (f.responseRoles[c] & Frame::ChartRole)
      chart = std::max(chart, a);
  }
  worstBound = std::max(worstBound, chart);
  auto status = reconstruction_health::classify(health, f.conditionHealth, f.hierarchical(),
                                                false, true, chart);
  return status == ConstraintBasisHealthAction::Accept ||
         (!g.hasSwitchCandidate &&
          status == ConstraintBasisHealthAction::RequestSwitch);
}

AugmentedLinearSolver::Result AugmentedLinearSolver::prepare(double t,
                                                             double cj) {
  auto &g = *x.constraintComponentExecutions.front();
  if (!g.reconstruction)
    return decline("no-reconstruction", true);
  auto &f = *g.reconstruction;
  if (!layout) {
    auto status = pattern(g, f);
    if (status != Result::Ready)
      return status;
  }
  if (layout != &f || epoch != x.basisEpoch || !f.current || !f.core ||
      !x.factorizeC2Reconstruction(g, t))
    return Result::Invalid;
  auto *j = f.core->getOriginalJacobian(f.trial);
  if (!j || j->size() != privateSlots.size())
    return Result::Invalid;
  for (const auto &e : direct)
    matrix[e.out] = x.jacobianMatrixData[e.r][e.slot].second;
  auto parallel = [&](CallbackFrames::Role role,
                      const CallbackFrames::Terms &jobs, double alpha) {
    if (atPoint || !x.callbackFrames ||
        !x.callbackFrames->evaluate(role, jobs, t, alpha, matrix.data()))
      return false;
    if (marco::runtime::simulation::getOptions().profiling) {
      x.epochSchurJacobianCalls += jobs.jobs.size();
      g.schurScalarJacobianCalls += jobs.jobs.size();
    }
    return true;
  };
  if (!parallel(CallbackFrames::LocalColumn, localJobs, 0))
    for (const auto &e : local) {
      const auto &column = g.localScalarColumns[e.local];
      if (!x.evaluateConstraintJacobian(g, e.eq, e.at, column, t, 0,
                                        matrix[e.out]))
        return Result::Invalid;
    }
  if (!parallel(CallbackFrames::Exterior, exteriorJobs, cj))
    for (const auto &e : external) {
      const auto &[eq, at] = g.localScalarRows[e.r];
      if (!x.evaluateConstraintJacobian(g, eq, at,
                                        g.outerCouplingColumns[e.column], t, cj,
                                        matrix[e.out]))
        return Result::Invalid;
    }
  for (size_t i = 0; i < j->size(); ++i)
    matrix[privateSlots[i]] = (*j)[i];
  if (!std::all_of(matrix.begin(), matrix.end(),
                   [](double v) { return std::isfinite(v); }))
    return Result::Invalid;
  if (!healthy(g, f, *j))
    return decline("response-bound");
  if (atPoint)
    return Result::Ready;
  if (!factor())
    return decline("factor");
  ++jacobians;
  prepared = true;
  return Result::Ready;
}
} // namespace marco::runtime::sundials::ida
#endif
