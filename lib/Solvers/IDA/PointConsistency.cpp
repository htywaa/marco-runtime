// 中文：为常规发表与事件私有初猜建立同一固定点检查，回滚由各自的入口所有者负责。
// English: Apply the same fixed-point checks to publication and private event guesses. Each caller owns rollback to its entry state.
#ifdef SUNDIALS_ENABLE

#include "ConstraintExecutionRuntime.h"
#include "FixedTimeExecution.h"
#include "marco/Runtime/Solvers/IDA/Instance.h"
#include "marco/Runtime/Solvers/IDA/Options.h"
#include "marco/Runtime/Solvers/KINSOL/Options.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <new>

namespace marco::runtime::sundials::ida {

AlgebraicExecution *IDAInstance::getAlgebraicExecution() const {
  return fixedTimeExecution ? fixedTimeExecution->algebraic.get() : nullptr;
}

bool IDAInstance::fixedTimeTrialActive() const {
  return getAlgebraicExecution() || preparingInitialAlgebraicPredictor ||
         (fixedTimeExecution && fixedTimeExecution->point &&
          fixedTimeExecution->point->isActive());
}

bool IDAInstance::hasFixedStatePointContract() const {
  // The capability is additive: legacy C2 binaries keep their original path.
  // Once advertised, every required state column must have the independent
  // rate callback. A partial registration must never silently fall back.
  // 中文：旧C2二进制保持原路径；声明新能力后，缺失状态列必须报错。
  return scalarVariablesNumber && !constraintComponentExecutions.empty() &&
         !getAlgebraicExecution() &&
         std::any_of(jacobianFunctions.begin(), jacobianFunctions.end(),
                     [](const auto &row) { return !row.independentSeeds.empty(); });
}

bool IDAInstance::makePublishedPointConsistent(realtype time) {
  return prepareFixedStatePoint(time,FixedPointPurpose::Publication);
}

bool IDAInstance::prepareFixedStatePoint(realtype time,FixedPointPurpose purpose) {
  const bool eventGuess=purpose==FixedPointPurpose::EventInitialGuess;
  const bool rateOutput = purpose == FixedPointPurpose::StableRateOutput;
  if (rateOutput && (!constraintComponents.empty() || !constraintExecutionEpochs.empty() ||
                     !constraintComponentExecutions.empty() || !fixedTimeExecution ||
                     !fixedTimeExecution->publication ||
                     !fixedTimeExecution->publication->coversRatesOnly()))
    return false;
  if (!rateOutput && !hasFixedStatePointContract()) {
    if(eventGuess) return false;
    for(const auto &group:constraintComponentExecutions)
      if(!group->transportedRows.empty()) {
        std::cerr<<"[IDA] transported original rows require fixed-state publication\n";
        return false;
      }
    return true;
  }
  auto reject = [&](const char *reason) {
    std::cerr << "[IDA] fixed-state point " << reason << '\n';
    return false;
  };
  // 中文：只有实际约束执行才有准备凭据；普通路径须确认两表均空，且均依赖已初始化布局。
  // Only an actual constraint execution has a preparation receipt. The
  // ordinary role binding above instead certifies that both registries are
  // empty. Both purposes still require the original initialized layout.
  if (!initialized || !jacobianRegistrationValid || (!rateOutput && !constraintPreparationValid) ||
      !std::isfinite(time) || !variablesVector || !derivativesVector ||
      !idVector || !tolerancesVector)
    return reject("invalid initialized role/layout binding");
  if (fixedTimeExecution && !fixedTimeExecution->publicationRegistrationValid)
    return reject("invalid source-affine publication registration");
  if (!modelEvents.hasCompleteCheckpoint())
    return reject("missing required complete-model checkpoint");
  if (evaluatingBasisCandidate || pendingBasisSwitch || (physicalEventEntry && !eventGuess))
    return reject("unsupported publication during an unfinished discontinuity");
  if (eventGuess) {
    if (!fixedTimeExecution || !fixedTimeExecution->holdsEventPointScope(time,basisEpoch,modelEvents.state()) ||
        !physicalEventEntry || !modelEventConsistencyActive ||
        !continuousEventSideEntered || !fixedTimeExecution->point || !fixedTimeExecution->publication ||
        fixedTimeExecution->pointEpoch!=basisEpoch)
      return reject("invalid private event initial-guess binding");
  }
  for (const auto &row : jacobianFunctions) {
    if (!row.independentSeedsFrozen)
      return reject("unfrozen Jacobian capability");
    for (Variable variable = 0; variable < row.size(); ++variable)
      if (row[variable].first && stateVariablesMapping.count(variable) &&
          !isLocalVariable(variable) && !row.independentSeeds.count(variable))
        return reject("missing independent state-rate Jacobian capability");
  }

  // Certified entry scales, capacity and roles may survive. No factor,
  // reconstructed value, response or health result survives a trial/epoch.
  // The ledger belongs to the instance; failed work is never refunded.
  // 中文：只复用容量/角色；试探数值与证书失效，累计计费不随失败或epoch清零。
  auto charge = [&](uint64_t count, uint64_t width) {
    uint64_t bytes;
    return PreparationAccounting::multiply(count, width, bytes) &&
           chargeRequiredPreparation(count, bytes);
  };
  try {
    if (!fixedTimeExecution || !fixedTimeExecution->point ||
        fixedTimeExecution->pointEpoch != basisEpoch) {
      if (!charge(1, sizeof(FixedTimeExecution) + sizeof(FixedStatePointExecution)) ||
          !charge(scalarVariablesNumber, sizeof(uint8_t) + 8 * sizeof(double)) ||
          !charge(nonZeroValuesNumber, sizeof(double) + sizeof(sunindextype)) ||
          scalarVariablesNumber == std::numeric_limits<uint64_t>::max() ||
          !charge(scalarVariablesNumber + 1, sizeof(sunindextype)))
        return reject("resource_failure before point workspace allocation");
      std::vector<uint8_t> states(scalarVariablesNumber);
      std::vector<double> nominals(scalarVariablesNumber);
      std::vector<double> tolerances(scalarVariablesNumber);
      const double *roles = N_VGetArrayPointer(idVector);
      for (uint64_t i = 0; i < scalarVariablesNumber; ++i) {
        if (roles[i] != 0 && roles[i] != 1)
          return reject("invalid registered scalar role");
        states[i] = roles[i] == 1;
        tolerances[i] = N_VGetArrayPointer(tolerancesVector)[i];
      }
      for (Variable variable = 0; variable < getNumOfArrayVariables(); ++variable) {
        const auto &dimensions = variablesDimensions[variable];
        const uint64_t size = getVariableFlatSize(variable);
        uint64_t flat = 0;
        for (auto index = dimensions.indicesBegin(), end = dimensions.indicesEnd();
             flat < size && index != end; ++index, ++flat) {
          uint64_t offset = variableOffsets[variable] + flat;
          if (offset >= scalarVariablesNumber ||
              bool(states[offset]) != bool(stateVariablesMapping.count(variable)))
            return reject("inconsistent registered state role or layout");
          auto getter = variable < variableNominalGetters.size()
                            ? variableNominalGetters[variable] : nullptr;
          nominals[offset] = getter ? getter(*index)
              : std::max(1.0, std::abs(N_VGetArrayPointer(variablesVector)[offset]));
        }
      }
      double tolerance = getOptions().nonlinConvCoefIC *
          std::min(getOptions().relativeTolerance, getOptions().absoluteTolerance);
      double maximumStep = kinsol::getOptions().maxNewtonStep;
      if (maximumStep <= 0)
        maximumStep = std::max(100.0, 10 * std::sqrt(double(scalarVariablesNumber)));
      AlgebraicExecution::Kernel::Configuration configuration{
          scalarVariablesNumber, nonZeroValuesNumber, tolerance, tolerance,
          maximumStep, true, false};
      auto point = std::make_unique<FixedStatePointExecution>(configuration,
          std::move(states),
          [this](double t, N_Vector y, N_Vector yp, N_Vector residuals) {
            return residualFunction(t, y, yp, residuals, this);
          },
          [this](double t, N_Vector y, N_Vector yp, N_Vector residuals,
                 SUNMatrix matrix) {
            return assembleJacobian(JacobianPurpose::FixedStatePoint, t, 0,
                                    y, yp, residuals, matrix, this);
          }, std::move(nominals), std::move(tolerances),
          getOptions().relativeTolerance);
      point->requirePhysicalResidualScale();
      if (fixedTimeExecution && fixedTimeExecution->publication && !rateOutput) {
        const auto &side = modelEvents.state();
        const __uint128_t bytes = __uint128_t(scalarVariablesNumber) * sizeof(double) +
                                  side.truth.size() + side.active.size();
        if (bytes <= std::numeric_limits<uint64_t>::max() &&
            chargeBatchAnalysis(scalarVariablesNumber, uint64_t(bytes)))
          point->certificate.reserve(scalarVariablesNumber, side);
      }
      if (!fixedTimeExecution)
        fixedTimeExecution = std::make_unique<FixedTimeExecution>();
      fixedTimeExecution->point = std::move(point);
      fixedTimeExecution->pointEpoch = basisEpoch;
    }

    // This is a private publication entry, not the accepted integration
    // checkpoint (which can be later than the requested interpolated output).
    // No IDA history, event anchor, basis, ownership or layout is modified.
    // 中文：发布入口独立保存；接受积分点可能晚于输出，不能用它覆盖此入口。
    AcceptedConstraintCheckpoint entry;
    if (!eventGuess) {
      if (!charge(1, sizeof(AcceptedConstraintCheckpoint)) ||
          !charge(scalarVariablesNumber, 2 * sizeof(realtype)) ||
          !charge(getNumOfArrayVariables(), sizeof(std::vector<realtype>)) ||
          !charge(modelEvents.checkpointBytes(), 1) ||
          !charge(modelEvents.state().truth.size(), 1) ||
          !charge(modelEvents.state().active.size(), 1) ||
          !charge(modelEvents.state().anchorGaps.size(), sizeof(double)) ||
          !charge(modelEvents.state().anchorDirections.size(), sizeof(int)))
        return reject("resource_failure before publication checkpoint");
      for (const auto &dimensions : variablesDimensions) {
        uint64_t size = 1;
        for (uint64_t dimension : dimensions)
          if (!PreparationAccounting::multiply(size, dimension, size))
            return reject("resource_failure: checkpoint extent overflow");
        if (!charge(size, sizeof(realtype)) ||
            !charge(dimensions.rank(), sizeof(uint64_t)))
          return reject("resource_failure before model checkpoint");
      }
      if (!captureConstraintCheckpoint(time, entry))
        return reject("checkpoint capture failed before point solve");
    }
    const auto entryEpoch = basisEpoch;
    const bool entryExpectedFailure = expectedConstraintFailure;
    const bool entryEventsFailed = modelEventsFailed;
    bool success = false;
    const char *failure = "nonlinear solve failed";
    struct PointArithmetic {
      StablePointValues &slots;
      explicit PointArithmetic(StablePointValues &slots) : slots(slots) { slots.invalidate(); }
      ~PointArithmetic() { slots.invalidate(); }
    } arithmetic(fixedTimeExecution->directPointValues);
    auto &point = *fixedTimeExecution->point;
    try {
      // A rate-only certificate describes the affine subset, not the entire
      // mixed DAE. The independent F/J checks above authorize the strict
      // point solve for interpolated algebraics outside that subset.
      // 中文：率证书不覆盖混合系统的代数值。仅纯状态布局可只恢复率。
      const bool completionOnly = rateOutput &&
          stateVariablesMapping.size() == getNumOfArrayVariables();
      const bool publication = purpose == FixedPointPurpose::Publication;
      const bool ordinary = publication && time < endTime && fixedTimeExecution->publication &&
          !physicalEventEntry && !modelEventConsistencyActive &&
          // 中文：已接受历史中可有较晚的停止事件，早于该事件的插值仍属于当前侧。
          // A later TSTOP can already be pending in the accepted IDA history.
          // The interpolant still belongs to the earlier, unchanged side.
          (!pendingModelEvent || time < pendingModelEvent->time) &&
          continuousEventSideEntered && !fixedTimeExecution->eventExterior &&
          modelEvents.nextTime(std::nextafter(time, -INFINITY), time) != time;
      bool quick = point.certificate.enter(time, startTime, entryEpoch, modelEvents.state(),
                                           ordinary, forceFullPublication());
      auto &dense = fixedTimeExecution->dense;
      if (dense.preparing && !quick) {
        dense.reset();
        if (!refreshConstraintComponents(time)) return reject("deferred entry recovery failed");
      }
      // 中文：数值未达标只从入口重试一次；回调或恢复失败、代次变化及真实换基请求须立即上报。
      // A numerical miss retries exactly once from the captured entry. A
      // failed callback/restore, changed epoch or real basis request is fatal.
      for (;;) {
        invalidateConstraintPreparationTrials(quick && dense.preparing);
        auto limit = eventGuess ? std::nullopt : getOptions().publicationFunctionNormTolerance;
        if (quick) {
          const auto &options = getOptions();
          const double base = options.nonlinConvCoefIC *
              std::min(options.relativeTolerance, options.absoluteTolerance);
          limit = PublicationCertificate::smoothLimit(
              limit ? std::min(*limit, base) : base, options.relativeTolerance);
        }
        success = point.solveTrial(
            time, variablesVector, derivativesVector, fixedTimeExecution->publication.get(),
            limit, completionOnly, quick,
            publication && !fixedTimeExecution->publication && dense.localChart &&
                canDeferLocalRecovery(time));
        bool retry = !success && quick &&
            (point.needsFullSolve() || (dense.preparing && dense.retry));
        if (pendingBasisSwitch || basisEpoch != entryEpoch) {
          failure = pendingBasisSwitch ? "basis request during fixed point" :
                                         "internal error: publication changed the basis epoch";
          success = retry = false;
        } else if (success) {
          copyVariablesIntoMARCO(variablesVector, derivativesVector);
          success = modelEvents.restoreTime(time);
          if (!success) failure = "model time publication failed";
          else if (!validateTransportedSourceRows(time)) {
            success = false;
            retry = quick;
            failure = "transported original row did not close at physical publication";
          } else if (eventGuess && !fixedTimeExecution->holdsEventPointScope(
                           time,basisEpoch,modelEvents.state())) {
            success = false;
            failure = "private event side changed during initial guess";
          } else if (quick && !point.certificate.accepts(basisEpoch, modelEvents.state())) {
            success = false;
            retry = true;
          }
        }
        if (tracePublicationGate())
          std::cerr << "[ida-publication] t=" << time << " mode="
                    << (eventGuess ? "event" : completionOnly ? "rate" : !quick ? "full" :
                        retry ? "retry" : "fast") << " ok=" << success
                    << " norm=" << point.observedNorm() << '\n';
        if (!quick && success && publication && fixedTimeExecution->publication)
          point.certifyPublication(basisEpoch, modelEvents.state());
        if (!retry) break;
        point.certificate.reset();
        const bool deferred = dense.preparing;
        invalidateConstraintPreparationTrials();
        fixedTimeExecution->directPointValues.invalidate();
        if (!restoreConstraintCheckpoint(entry)) {
          expectedConstraintFailure = modelEventsFailed = true;
          return reject("cannot restore publication fallback checkpoint");
        }
        expectedConstraintFailure = entryExpectedFailure;
        modelEventsFailed = entryEventsFailed;
        if (deferred && !refreshConstraintComponents(time))
          return reject("cannot rebuild the original interpolation after a numerical miss");
        quick = false;
        failure = "full verification after publication miss failed";
      }
    } catch (const std::bad_alloc &) {
      success = false;
      failure = "resource_failure in point solve";
    } catch (...) {
      success = false;
      failure = "callback exception in point solve";
    }
    invalidateConstraintPreparationTrials(success && fixedTimeExecution->dense.preparing);
    if (success)
      return true;
    point.certificate.reset();

    // 中文：事件协调器持有迭代与物理入口，必须将失败原因及待办换基请求交还给它。
    // The event coordinator already holds the iteration and physical entry.
    // Return the cause to that owner, including a real pending basis request.
    if (eventGuess) {
      std::cerr << "[IDA] private event initial guess failed: " << failure
                << " detail=" << fixedTimeExecution->point->error() << '\n';
      return false;
    }
    // Restore the complete private entry, including opaque model values and
    // warm starts. Retain cumulative work and the requested failure cause.
    // A restore failure is fail-stop, never a successful old-path fallback.
    // 中文：失败完整撤销；计费不退款，恢复失败不能伪装旧路径成功。
    bool restored = false;
    try { restored = restoreConstraintCheckpoint(entry); } catch (...) {}
    expectedConstraintFailure = entryExpectedFailure || !restored;
    modelEventsFailed = entryEventsFailed || !restored;
    std::cerr << "[IDA] fixed-state point " << failure << " restored=" << restored
              << " detail=" << fixedTimeExecution->point->error() << '\n';
    return false;
  } catch (const std::bad_alloc &) {
    return reject("resource_failure in point preparation");
  } catch (...) {
    return reject("callback exception in point preparation");
  }
}
} // namespace marco::runtime::sundials::ida
#endif
