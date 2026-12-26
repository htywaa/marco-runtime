// 中文：在固定状态下校正代数量和状态导数，候选通过原方程检查后才能用于发表。
// English: Correct algebraic values and rates at fixed state. Publication also requires the original equations to accept the candidate.
#include "FixedTimeExecution.h"

#ifdef SUNDIALS_ENABLE
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>

namespace marco::runtime::sundials::ida {
FixedStatePointExecution::FixedStatePointExecution(
    AlgebraicExecution::Kernel::Configuration configuration,
    std::vector<uint8_t> states, Residual residual, Jacobian jacobian,
    std::vector<double> nominals, std::vector<double> absoluteTolerances,
    double relativeTolerance)
    : states(std::move(states)), residual(std::move(residual)),
      jacobian(std::move(jacobian)), physicalNominals(nominals),
      physicalResidualScale(configuration.size) {
  if (this->states.size() != configuration.size ||
      std::any_of(this->states.begin(), this->states.end(),
                  [](uint8_t value) { return value > 1; })) {
    failure = "invalid fixed-state point role binding";
    return;
  }
  execution = std::make_unique<AlgebraicExecution>(configuration,
      [this](double time, N_Vector values, N_Vector result) {
        if (!unpack(values)) return -1;
        return this->residual(time, pointValues, pointDerivatives, result);
      },
      [this](double time, N_Vector values, N_Vector residuals, SUNMatrix matrix) {
        physicalScaleValid = false;
        if (!unpack(values)) return -1;
        return this->jacobian(time, pointValues, pointDerivatives, residuals, matrix);
      }, std::move(nominals), std::move(absoluteTolerances), relativeTolerance);
}

FixedStatePointExecution::~FixedStatePointExecution() {
  if (pointValues) N_VDestroy(pointValues);
  if (pointDerivatives) N_VDestroy(pointDerivatives);
  if (unknowns) N_VDestroy(unknowns);
}

bool FixedStatePointExecution::unpack(N_Vector values) {
  if (!active || !values || !pointValues || !pointDerivatives) return false;
  const double *u = N_VGetArrayPointer(values);
  double *y = N_VGetArrayPointer(pointValues);
  double *yp = N_VGetArrayPointer(pointDerivatives);
  for (size_t i = 0; i < states.size(); ++i) {
    if (!std::isfinite(u[i])) return false;
    (states[i] ? yp[i] : y[i]) = u[i];
  }
  return true;
}

bool FixedStatePointExecution::capturePhysicalJacobian(
    const std::vector<std::vector<std::pair<sunindextype, double>>> &rows) {
  physicalScaleValid = false;
  if (!active || !physicalScaleRequired || rows.size() != states.size() ||
      physicalNominals.size() != states.size())
    return false;
  for (size_t i = 0; i < rows.size(); ++i) {
    double magnitude = 0;
    for (const auto &[column, value] : rows[i]) {
      if (column < 0 || static_cast<size_t>(column) >= physicalNominals.size())
        return false;
      const double nominal = physicalNominals[column];
      if (!(nominal > 0) || !std::isfinite(nominal) || !std::isfinite(value))
        return false;
      magnitude += std::abs(value) * nominal;
      if (!std::isfinite(magnitude)) return false;
    }
    physicalResidualScale[i] = 1 / std::max(1.0, magnitude);
    if (!(physicalResidualScale[i] > 0)) return false;
  }
  physicalScaleValid = true;
  return true;
}

bool FixedStatePointExecution::solve(double time, N_Vector values,
                                    N_Vector derivatives) {
  return solve(time, values, derivatives, nullptr);
}

bool FixedStatePointExecution::solve(double time, N_Vector values,
                                    N_Vector derivatives,
                                    PublicationAffineExecution *completion) {
  return solve(time, values, derivatives, completion, std::nullopt);
}

bool FixedStatePointExecution::solve(double time, N_Vector values,
                                    N_Vector derivatives,
                                    PublicationAffineExecution *completion,
                                    std::optional<double> functionNormLimit,
                                    bool completionOnly) {
  return solveTrial(time, values, derivatives, completion, functionNormLimit, completionOnly, false);
}

bool FixedStatePointExecution::solveTrial(double time, N_Vector values,
                                         N_Vector derivatives,
                                         PublicationAffineExecution *completion,
                                         std::optional<double> functionNormLimit,
                                         bool completionOnly, bool tryPublication, bool blockCorrection) {
  retryFull = false;
  publicationNorm = 0;
  auto reject = [&](const char *reason) { failure = reason; return false; };
  if (!execution || active || !std::isfinite(time) || !values || !derivatives ||
      static_cast<uint64_t>(NV_LENGTH_S(values)) != states.size() ||
      static_cast<uint64_t>(NV_LENGTH_S(derivatives)) != states.size())
    return reject("invalid or reentrant fixed-state point");
  // Every call starts from the supplied physical point. The owner restores
  // all opaque model data after failure; this class never writes the caller's
  // vectors until the original residual and correction guards pass. Explicit
  // rate roles label the correction diagnostic, not a true-error guarantee.
  // 中文：每次重载真实入口；既有双门通过前不写调用者。率角色仅明确
  // 修正诊断的对象，不将该诊断解释为独立率真误差保证。
  if (!pointValues) pointValues = N_VClone(values);
  if (!pointDerivatives) pointDerivatives = N_VClone(derivatives);
  if (!unknowns) unknowns = N_VClone(values);
  if (!pointValues || !pointDerivatives || !unknowns)
    return reject("fixed-state point allocation failed");
  N_VScale(1, values, pointValues);
  N_VScale(1, derivatives, pointDerivatives);
  const double *entry = N_VGetArrayPointer(values);
  const double *entryRates = N_VGetArrayPointer(derivatives);
  double *u = N_VGetArrayPointer(unknowns);
  for (size_t i = 0; i < states.size(); ++i) {
    if (!std::isfinite(entry[i]) || !std::isfinite(entryRates[i]))
      return reject("nonfinite fixed-state point entry");
    u[i] = states[i] ? entryRates[i] : entry[i];
  }
  struct Active {
    bool &value;
    Active(bool &value) : value(value) { value = true; }
    ~Active() { value = false; }
  } scope(active);
  failure.clear();
  physicalScaleValid = false;
  physicalScalePending = physicalScaleRequired;
  AlgebraicExecution::ResidualScaleProvider scale;
  if (physicalScaleRequired)
    scale = [this]() -> const std::vector<double> * {
      if (!physicalScalePending || !physicalScaleValid) return nullptr;
      // The owner freezes the entry row weights for this nonlinear solve.
      // Later Jacobians still propagate both local response directions and
      // assemble the full point matrix, including after a move.
      // 中文：同一求解中只消费一次物理行尺度，新点重新请求原行投影。
      physicalScalePending = false;
      return &physicalResidualScale;
    };
  AlgebraicExecution::SourceAffineCompletion affine;
  if (completion) {
    affine.complete = [this, completion](double t, N_Vector u) {
      if (!unpack(u)) return static_cast<const std::vector<uint8_t> *>(nullptr);
      return completion->complete(t, pointValues, pointDerivatives, u);
    };
    affine.isCurrent = [this, completion](double t, N_Vector u) {
      return unpack(u) && completion->validateRecovered(t, pointValues, pointDerivatives, u);
    };
  }
  if (tryPublication) {
    if (!completion || completionOnly || !physicalScaleRequired ||
        !execution->kernel || !execution->residualScratch || !execution->scaled)
      return reject("missing certified publication context");
    Active smooth(quickActive);
    auto mask = affine.complete(time, unknowns);
    if (!mask) return reject("source-affine publication completion failed");
    // 中文：负返回码表示回调失败，不能按数值未达标重试。
    // A negative return is a hard callback failure, not a numerical miss.
    int status = execution->residual(time, unknowns, execution->residualScratch);
    if (status < 0) return reject("publication original residual callback failed");
    // 中文：插值门限仅适用于快速分支，重试时仍用调用者的严格设置。
    // Only the quick branch receives the explicit interpolation limit.
    // A retry re-enters with the unchanged strict setting from the owner.
    if (!functionNormLimit) return reject("missing smooth publication limit");
    if (status || !certificate.check(states, *mask, entry, entryRates, u,
              N_VGetArrayPointer(pointValues), N_VGetArrayPointer(pointDerivatives),
              N_VGetArrayPointer(execution->residualScratch), *functionNormLimit, publicationNorm) ||
        !completion->matchesCompleted(time) || !affine.isCurrent(time, unknowns)) {
      retryFull = true;
      return reject("publication requires full verification");
    }
  } else {
    bool accepted = functionNormLimit
        ? execution->solveBoundLimit(time, unknowns, scale, states, affine,
                                     *functionNormLimit, completionOnly, completion, blockCorrection)
        : execution->solveBoundPoint(time, unknowns, scale, states, affine, completionOnly, completion, blockCorrection);
    if (!accepted) {
      failure = execution->error();
      if (completion && !completion->error().empty())
        failure += "; " + completion->error();
      return false;
    }
  }
  if (!unpack(unknowns)) return reject("nonfinite fixed-state point result");
  double *y = N_VGetArrayPointer(pointValues);
  double *yp = N_VGetArrayPointer(pointDerivatives);
  for (size_t i = 0; i < states.size(); ++i) {
    if ((states[i] && std::memcmp(y+i, entry+i, sizeof(double))) ||
        (!states[i] && std::memcmp(yp+i, entryRates+i, sizeof(double))) ||
        (completionOnly && !states[i] && std::memcmp(y+i, entry+i, sizeof(double))))
      return reject("fixed-state point changed a protected coordinate");
  }
  for (size_t i = 0; i < states.size(); ++i)
    if (states[i]) N_VGetArrayPointer(derivatives)[i] = yp[i];
    else N_VGetArrayPointer(values)[i] = y[i];
  return true;
}

void FixedStatePointExecution::certifyPublication(
    uint64_t epoch, const ModelEventsRegistryV1::State &side) {
  certificate.reset();
  if (execution && execution->scaled && execution->kernel && !physicalScalePending &&
      execution->kernel->getResidualScale().size() == states.size())
    certificate.certify(epoch, side, execution->kernel->getResidualScale());
}

void FixedStatePointExecution::printStatistics() const {
  std::cerr << "[fixed-state-point] states="
            << std::count(states.begin(), states.end(), uint8_t(1))
            << " size=" << states.size() << "\n";
  // This nonlinear solve is nested in IDA. The whole-system algebraic
  // counter (zero IDASolve calls) only applies to a stateless model.
  // 中文：点求解只报告本层统计，IDA 调用次数归外层实例。
  if (execution) {
    if (execution->kernel)
      execution->kernel->printStatistics("fixed_state_point");
    std::cerr << "[fixed-state-point-accuracy] function_tolerance="
              << execution->configuration.functionNormTolerance
              << " step_tolerance=" << execution->configuration.scaledStepTolerance
              << " correction_norm=" << execution->maximumCorrection()
              << " correction_contract=legacy_coordinate_guard"
              << " residual_norm=" << execution->maximumResidual() << '\n';
  }
}
} // namespace marco::runtime::sundials::ida
#endif
