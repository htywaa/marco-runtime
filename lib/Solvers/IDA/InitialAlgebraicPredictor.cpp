// 中文：沿已知状态切线估计代数变量的初始变化率，预测不可用与模型回调失败分别上报。
// English: Estimate initial algebraic rates along the known state tangent. Distinguish an unavailable prediction from a failed model callback.
#include "marco/Runtime/Solvers/IDA/InitialAlgebraicPredictor.h"

#ifdef SUNDIALS_ENABLE
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <type_traits>

namespace marco::runtime::sundials::ida {
InitialAlgebraicPredictor::Result InitialAlgebraicPredictor::prepare(
    double time, double upperTime, uint64_t nonZeros,
    const std::vector<uint8_t> &states, N_Vector values, N_Vector derivatives,
    N_Vector destination, const Residual &residual, const Jacobian &jacobian) {
  auto unavailable = [](const char *why) { return Result{Status::Unavailable, why}; };
  auto failure = [](const char *why) { return Result{Status::Failure, why}; };
  const size_t count = states.size();
  if (!count || !values || !derivatives || !destination ||
      NV_LENGTH_S(values) != count || NV_LENGTH_S(derivatives) != count ||
      NV_LENGTH_S(destination) != count || !residual || !jacobian ||
      !std::isfinite(time) || std::isnan(upperTime) ||
      std::any_of(states.begin(), states.end(), [](uint8_t x) { return x > 1; }))
    return failure("invalid initial predictor registration or vector layout");
  if (std::find(states.begin(), states.end(), uint8_t(0)) == states.end() ||
      std::find(states.begin(), states.end(), uint8_t(1)) == states.end())
    return unavailable("not a mixed differential/algebraic system");
  if (!(upperTime > time))
    return unavailable("no positive physical prediction interval");

  // 中文：此差分尺度仅供预测，不是积分首步；严格停在下一真实事件／终点前。
  // This finite-difference scale is not an integration step. Stay strictly
  // before the next physical event/end, without merging adjacent times.
  double step = std::min(std::cbrt(std::numeric_limits<double>::epsilon()) *
                             std::max(1.0, std::abs(time)),
                         (upperTime - time) / 4);
  if (!std::isfinite(step) || !(step > 0) || time + step / 4 == time ||
      !(time + step < upperTime))
    return unavailable("no representable interior prediction times");

  using Vector = std::unique_ptr<std::remove_pointer_t<N_Vector>, decltype(&N_VDestroy)>;
  auto clone = [&](N_Vector from) { return Vector(N_VClone(from), N_VDestroy); };
  try {
    auto base = clone(values), trial = clone(values), evaluated = clone(values);
    if (!base || !trial || !evaluated)
      return failure("initial predictor vector allocation failed");
    for (size_t i = 0; i < count; ++i)
      if (!std::isfinite(NV_Ith_S(values, i)) ||
          !std::isfinite(NV_Ith_S(derivatives, i)))
        return failure("nonfinite consistent initial vector");
    int status = residual(time, values, derivatives, base.get());
    if (status)
      return status < 0 ? failure("initial predictor base residual callback failed")
                        : unavailable("base residual evaluation unavailable");
    for (size_t i = 0; i < count; ++i)
      if (!std::isfinite(NV_Ith_S(base.get(), i)))
        return failure("nonfinite initial predictor base residual");

    // 中文：沿已知state切向差分原F；相邻Richardson方向核对只决定预测可用性。
    // 没有依赖被置零；代数方向和state加速度由同一原F/J的W求解。
    // Difference original F along the known state tangent. Adjacent Richardson
    // directions decide predictor availability, never structure or accuracy
    // acceptance. Unknown algebraic directions are solved through original W.
    std::vector<double> first(count), previous(count), direction(count);
    for (unsigned level = 0; level != 3; ++level) {
      const double delta = std::ldexp(step, -int(level));
      N_VScale(1, values, trial.get());
      for (size_t i = 0; i < count; ++i)
        if (states[i])
          NV_Ith_S(trial.get(), i) += delta * NV_Ith_S(derivatives, i);
      status = residual(time + delta, trial.get(), derivatives, evaluated.get());
      if (status)
        return status < 0 ? failure("initial predictor trial callback failed")
                          : unavailable("prediction trial outside evaluation domain");
      for (size_t i = 0; i < count; ++i) {
        const double current =
            (NV_Ith_S(evaluated.get(), i) - NV_Ith_S(base.get(), i)) / delta;
        if (!std::isfinite(current))
          return unavailable("nonfinite prediction direction");
        if (level == 1)
          first[i] = 2 * current - previous[i];
        if (level == 2) {
          direction[i] = 2 * current - previous[i];
          if (std::abs(direction[i] - first[i]) >
              1e-5 * (1 + std::abs(direction[i]) + std::abs(first[i])))
            return unavailable("adjacent prediction directions did not stabilize");
        }
        previous[i] = current;
      }
    }

    using Kernel = kinsol::SparseNonlinearSystem;
    using Matrix = std::unique_ptr<std::remove_pointer_t<SUNMatrix>, decltype(&SUNMatDestroy)>;
    Matrix zeroJacobian(nullptr, SUNMatDestroy);
    int callbackStatus = 0;
    // 中文：只使用已有稀疏内核的分解／右端求解，不调用KINSol或另起迭代。
    // Reuse sparse factorization/RHS solving only; no new nonlinear loop.
    Kernel kernel({count, nonZeros, 1, 1, 1, true, true},
        [&](N_Vector, N_Vector output) {
          callbackStatus = residual(time, values, derivatives, output);
          return callbackStatus;
        },
        [&](N_Vector, N_Vector residuals, SUNMatrix output) {
          callbackStatus = jacobian(time, 0, values, derivatives, residuals, output);
          if (callbackStatus) return callbackStatus;
          if (!zeroJacobian) zeroJacobian.reset(SUNMatClone(output));
          if (!zeroJacobian || SUNMatCopy(output, zeroJacobian.get())) return -1;
          callbackStatus = jacobian(time, 1, values, derivatives, residuals, output);
          if (callbackStatus) return callbackStatus;
          auto *rows = SUNSparseMatrix_IndexPointers(output);
          auto *cols = SUNSparseMatrix_IndexValues(output);
          auto *data = SUNSparseMatrix_Data(output);
          auto *zeroRows = SUNSparseMatrix_IndexPointers(zeroJacobian.get());
          auto *zeroCols = SUNSparseMatrix_IndexValues(zeroJacobian.get());
          auto *zeroData = SUNSparseMatrix_Data(zeroJacobian.get());
          if (rows[0] != 0 || rows[count] < 0 || uint64_t(rows[count]) > nonZeros)
            return -1;
          for (size_t i = 0; i <= count; ++i)
            if (rows[i] != zeroRows[i] || (i && rows[i] < rows[i-1])) return -1;
          for (sunindextype k = 0; k < rows[count]; ++k) {
            if (cols[k] != zeroCols[k] || cols[k] < 0 || size_t(cols[k]) >= count)
              return -1;
            data[k] = states[cols[k]] ? data[k] - zeroData[k] : zeroData[k];
            if (!std::isfinite(data[k])) return -1;
          }
          return 0;
        });
    if (!kernel.initialize()) return failure("initial predictor sparse allocation failed");
    N_VScale(1, values, kernel.getVariablesVector());
    auto factored = kernel.factorizeWithStatus(time);
    if (factored == Kernel::FactorizationStatus::Singular)
      return unavailable("initial predictor W is singular at this point");
    if (factored != Kernel::FactorizationStatus::Success)
      return callbackStatus > 0 ? unavailable("initial predictor F/J unavailable")
                                : failure("initial predictor F/J or factorization failed");
    for (double &value : direction) value = -value;
    std::vector<double> tangent;
    if (!kernel.solveFactorized(direction, tangent) || tangent.size() != count)
      return failure("initial predictor sparse tangent solve failed");

    // 中文：用实际W验证线性求解后再一次性发布；state y'始终保留CalcIC结果。
    // Validate against actual W, then publish once. CalcIC's state y' is intact.
    SUNMatrix matrix = kernel.getJacobianMatrix();
    auto *rows = SUNSparseMatrix_IndexPointers(matrix);
    auto *cols = SUNSparseMatrix_IndexValues(matrix);
    auto *data = SUNSparseMatrix_Data(matrix);
    for (size_t i = 0; i < count; ++i) {
      double sum = -direction[i], scale = std::abs(direction[i]);
      if (!std::isfinite(tangent[i])) return unavailable("nonfinite predicted tangent");
      for (auto k = rows[i]; k < rows[i+1]; ++k) {
        const double term = data[k] * tangent[cols[k]];
        sum += term; scale += std::abs(term);
      }
      if (!std::isfinite(sum) || std::abs(sum) > 1e-8 * (1 + scale))
        return unavailable("prediction linear solve check failed");
    }
    N_VScale(1, derivatives, destination);
    for (size_t i = 0; i < count; ++i)
      if (!states[i]) NV_Ith_S(destination, i) = tangent[i];
    return {Status::Prepared, "original F/J algebraic predictor prepared"};
  } catch (...) {
    return failure("initial predictor callback or allocation threw an exception");
  }
}
} // namespace marco::runtime::sundials::ida
#endif
