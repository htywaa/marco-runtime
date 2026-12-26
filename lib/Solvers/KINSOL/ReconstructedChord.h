#ifndef MARCO_RUNTIME_KINSOL_RECONSTRUCTEDCHORD_H
#define MARCO_RUNTIME_KINSOL_RECONSTRUCTEDCHORD_H

#include "marco/Runtime/Solvers/KINSOL/ReconstructedNonlinearSystem.h"
#include <cfenv>
#include <cmath>
#include <limits>

namespace marco::runtime::sundials::kinsol {

// 中文：步端因子仅作为观测用预条件器，不能充当插值时刻的雅可比、残差或点证书。
// Private output-only consumer. The endpoint is a preconditioner, never
// a residual or a point certificate. No factor is relabelled as J(t).
class ReconstructedChord {
  using Core = ReconstructedNonlinearSystem;

public:
  enum class Result { Pass, Retry, Invalid };
  static Result solve(Core &core, const Core::Trial &end, double t,
                      std::vector<double> &x, std::vector<double> &rhs,
                      std::vector<double> &delta, unsigned &iterations) {
    iterations = 0;
    const auto &c = core.configuration;
    const size_t n = core.layout.size;
    if (x.size() != n || rhs.size() != n || delta.size() != n ||
        &x == &rhs || &x == &delta || &rhs == &delta || !(t < end.time) ||
        !core.matches(end) || !core.qualified || !core.factorized)
      return Result::Invalid;
    for (unsigned i = 0; i != 4; ++i) {
      if (std::fegetround() != FE_TONEAREST) return Result::Retry;
      for (double v : x)
        if (!std::isfinite(v)) return Result::Retry;
      ++iterations;
      // 中文：在当前外部输入和独立私有候选上调用与原检查相同的原行回调。
      // The same private original row callbacks as inspect(), with the
      // current exterior and a separate, unpublished interior candidate.
      auto status = core.callbacks.residual(t, x.data(), rhs.data());
      if (status == Core::Evaluation::CallbackFailure) return Result::Invalid;
      if (status != Core::Evaluation::Success) return Result::Retry;
      bool residualOK = true;
      for (size_t j = 0; j != n; ++j) {
        if (!std::isfinite(rhs[j])) return Result::Retry;
        residualOK &= std::abs(rhs[j]) * c.originalResidualScale[j] <=
                      c.solver.functionNormTolerance;
        rhs[j] = -rhs[j];
      }
      // 中文：若联合仿射解已满足原行界，零步即合格，另解固定外部输入的问题反而可能引入舍入扰动；一旦移动还须检查修正量。
      // A completed, checked joint affine solve can already be a root.
      // qualifyRecovered() requires precisely these original row bounds.
      // In that case C2 has taken a zero step. Do not perturb a rounded
      // joint solution by solving a different, exterior-frozen problem.
      // After any movement, require the correction test below as well.
      if (i == 0 && residualOK)
        return std::fegetround() == FE_TONEAREST ? Result::Pass : Result::Retry;
      // 中文：沿用包含直接定义、各条件层、反馈与原线性缺陷核验的完整逆作用。
      // The existing inverse action includes definitions, all condition
      // layers, feedback and the original linear-defect check.
      if (!core.solveLinear(end, rhs, delta))
        return core.getFailure() == Core::Failure::NumericalFailure ||
                       core.getFailure() == Core::Failure::DomainFailure
                   ? Result::Retry
                   : Result::Invalid;
      bool small = true;
      for (size_t j = 0; j != n; ++j) {
        if (!std::isfinite(delta[j])) return Result::Retry;
        const long double bound = c.solver.scaledStepTolerance *
            (static_cast<long double>(c.nominals[j]) + std::abs(x[j]));
        small &= std::abs(delta[j]) <= bound;
      }
      if (residualOK && small)
        return std::fegetround() == FE_TONEAREST ? Result::Pass : Result::Retry;
      if (i == 3) break;
      bool moved = false;
      for (size_t j = 0; j != n; ++j) {
        const double v = x[j] + delta[j];
        moved |= x[j] != v;
        x[j] = v;
      }
      if (!moved) break;
    }
    return Result::Retry;
  }
};

} // namespace marco::runtime::sundials::kinsol
#endif
