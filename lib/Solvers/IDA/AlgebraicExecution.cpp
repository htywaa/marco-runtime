// 中文：在固定时间求解当前代数系统，试探结果只有通过残差与修正量复验才能写回。
// English: Solve the current algebraic system at fixed time and write back a trial only after checking residuals and corrections.
#include "marco/Runtime/Solvers/IDA/AlgebraicExecution.h"

#ifdef SUNDIALS_ENABLE
#include "PublicationAffineExecution.h"
#include "AugmentedLinearSolver.h"
#include "marco/Runtime/Simulation/Options.h"
#include <algorithm>
#include <cmath>
#include <exception>
#include <iostream>
#include <limits>

namespace marco::runtime::sundials::ida {
AlgebraicExecution::AlgebraicExecution(
    Kernel::Configuration configuration, Residual residual, Jacobian jacobian,
    std::vector<double> nominals, std::vector<double> absoluteTolerances,
    double relativeTolerance)
    : configuration(configuration), residual(std::move(residual)),
      jacobian(std::move(jacobian)), nominals(std::move(nominals)),
      absoluteTolerances(std::move(absoluteTolerances)),
      relativeTolerance(relativeTolerance) {
  kernel = std::make_unique<Kernel>(configuration,
      [this](N_Vector values, N_Vector result) {
        return this->residual(currentTime, values, result);
      },
      [this](N_Vector values, N_Vector residuals, SUNMatrix matrix) {
        return this->jacobian(currentTime, values, residuals, matrix);
      });
}

AlgebraicExecution::~AlgebraicExecution() {
  if (residualScratch)
    N_VDestroy(residualScratch);
}

bool AlgebraicExecution::solve(double time, N_Vector destination) {
  return solve(time, destination, {});
}

bool AlgebraicExecution::solve(double time, N_Vector destination,
                              const ResidualScaleProvider &physicalScale) {
  return solve(time, destination, physicalScale, {});
}

bool AlgebraicExecution::solve(double time, N_Vector destination,
                              const ResidualScaleProvider &physicalScale,
                              const std::vector<uint8_t> &rateColumns) {
  return solve(time,destination,physicalScale,rateColumns,{});
}

bool AlgebraicExecution::solveWithFunctionNormLimit(
    double time, N_Vector destination, const ResidualScaleProvider &physicalScale,
    const std::vector<uint8_t> &rateColumns,
    const SourceAffineCompletion &completion, double limit, bool completionOnly) {
  return solveBoundLimit(time, destination, physicalScale, rateColumns, completion,
                         limit, completionOnly, nullptr);
}

bool AlgebraicExecution::solveBoundLimit(
    double time, N_Vector destination, const ResidualScaleProvider &physicalScale,
    const std::vector<uint8_t> &rateColumns, const SourceAffineCompletion &completion,
    double limit, bool completionOnly, PublicationAffineExecution *source,
    bool blockCorrection) {
  if (active || !kernel || !(limit > 0) || !std::isfinite(limit)) {
    failure = "invalid or reentrant publication tolerance override";
    return false;
  }
  const double previous = configuration.functionNormTolerance;
  if (limit >= previous)
    return solveBoundPoint(time, destination, physicalScale, rateColumns, completion, completionOnly, source, blockCorrection);

  // Apply one bound to the native stop and the original-equation check.
  // The destination is private until both the solve and restoration succeed.
  // 中文：同一阈值约束原生停止与原行复验，恢复成功后才允许发表私有解。
  if (!kernel->setFunctionNormTolerance(limit)) {
    failure = "unable to set publication function tolerance";
    return false;
  }
  configuration.functionNormTolerance = limit;
  bool accepted = false;
  std::exception_ptr solveError;
  try {
    accepted = solveBoundPoint(time, destination, physicalScale, rateColumns, completion, completionOnly, source, blockCorrection);
  } catch (...) {
    solveError = std::current_exception();
  }
  configuration.functionNormTolerance = previous;
  if (!kernel->setFunctionNormTolerance(previous)) {
    kernel.reset();
    failure = "unable to restore publication function tolerance";
    return false;
  }
  if (solveError) std::rethrow_exception(solveError);
  return accepted;
}

bool AlgebraicExecution::solve(double time, N_Vector destination,
                              const ResidualScaleProvider &physicalScale,
                              const std::vector<uint8_t> &rateColumns,
                              const SourceAffineCompletion &completion) {
  return solvePoint(time, destination, physicalScale, rateColumns, completion, false);
}

bool AlgebraicExecution::solvePoint(double time, N_Vector destination,
                                    const ResidualScaleProvider &physicalScale,
                                    const std::vector<uint8_t> &rateColumns,
                                    const SourceAffineCompletion &completion,
                                    bool completionOnly) {
  return solveBoundPoint(time, destination, physicalScale, rateColumns, completion, completionOnly, nullptr);
}

bool AlgebraicExecution::solveBoundPoint(double time, N_Vector destination,
                                    const ResidualScaleProvider &physicalScale,
                                    const std::vector<uint8_t> &rateColumns,
                                    const SourceAffineCompletion &completion,
                                    bool completionOnly, PublicationAffineExecution *source,
                                    bool blockCorrection) {
  if (active) {
    failure = "reentrant algebraic execution";
    return false;
  }
  struct Scope {
    bool &active;
    explicit Scope(bool &active) : active(active) { active = true; }
    ~Scope() { active = false; }
  } scope(active);
  failure.clear();
  correctionNorm = residualNorm = 0;
  currentTime = time;
  auto reject = [&](const char *reason) { failure = reason; return false; };
  if (!std::isfinite(time) || !destination ||
      nominals.size() != configuration.size ||
      absoluteTolerances.size() != configuration.size ||
      (!rateColumns.empty() &&
       (rateColumns.size() != configuration.size ||
        std::any_of(rateColumns.begin(), rateColumns.end(),
                    [](uint8_t role) { return role > 1; }))) ||
      !(relativeTolerance > 0) || !std::isfinite(relativeTolerance) ||
      !kernel || !kernel->initialize())
    return reject("invalid algebraic configuration or allocation failure");
  for (double tolerance : absoluteTolerances)
    if (!(tolerance > 0) || !std::isfinite(tolerance))
      return reject("invalid algebraic absolute tolerance");
  N_Vector values = kernel->getVariablesVector();
  N_VScale(1, destination, values);
  if (!residualScratch) {
    residualScratch = N_VClone(values);
    if (!residualScratch)
      return reject("algebraic residual allocation failed");
  }
  try {
    const std::vector<uint8_t> *certified=nullptr;
    auto completeCandidate=[&]() {
      if (!completion.complete && !completion.isCurrent) return true;
      if (!completion.complete || !completion.isCurrent) {
        failure="incomplete source-affine lifecycle binding";return false;
      }
      certified=completion.complete(time,values);
      if (!certified) {failure="source-affine completion failed";return false;}
      return true;
    };
    // 中文：nominal身份固定，残差行却可能随活动分支改变。每次固定时刻
    // 求解用当前真实J重新建立行尺度，随后在本次迭代和验收内固定。这里只
    // 管理零状态适配器的尺度，不改变C2跨候选健康证书的尺度契约。
    // Nominal identities remain fixed, but active residual rows can change.
    // Establish row scales from the actual entry J for each fixed-time solve,
    // then freeze them throughout its iterations and acceptance. This adapter
    // does not change C2's cross-candidate health-certificate scaling.
    bool needsScaling = true;
    // 中文：同刻事件后再次发布输出时，当前点可能已通过既定精度门。
    // KINSOL 的初始猜测门比正常收敛门严格，重复迭代可能在舍入极限
    // 停滞。先以新鲜F/J执行同一验收，不复用旧数值、不放宽任何门。
    // A repeated event/output solve can already satisfy the established
    // accuracy contract, yet miss KINSOL's stricter initial-guess threshold.
    // Recheck fresh F/J before iteration instead of stalling at roundoff.
    // Complete a candidate exactly once, then perform read/verification work.
    // A new candidate from KINSOL requires new completion; checkAccuracy never
    // starts another source solve or changes a candidate while validating it.
    // 中文：数值完成与资格复验分开，校验器不再隐式启动完整求解。
    if (!completeCandidate()) return false;
    std::vector<double> pointDirection;
    const bool projected = source && !completionOnly && configuration.maximumNewtonStep > 0 &&
        std::isfinite(configuration.maximumNewtonStep) && source->hasStableCorrection(time);
    std::vector<double> initialScales;
    AccuracyStatus accuracy = checkBoundAccuracy(time, values, needsScaling, physicalScale,
        rateColumns, completion, certified, &pointDirection, projected || blockCorrection, source,
        completionOnly ? nullptr : &initialScales);
    if (accuracy == AccuracyStatus::TryInitialMove) {
      // A bounded, already defect-checked Newton direction. Only private
      // unknowns can move. Re-complete afterwards, keep the entry weights,
      // and recheck every guard with freshly assembled operators.
      // 初值允许一个小步，入口尺度冻结；不使用陈旧修正认证新试探。
      auto *u = N_VGetArrayPointer(values);
      std::vector<double> saved(u, u + configuration.size);
      for (size_t i = 0; i < saved.size(); ++i) {
        u[i] += pointDirection[i];
        if (!std::isfinite(u[i])) return reject("nonfinite initial correction");
      }
      pointDirection.clear();
      if (!completeCandidate()) return false;
      accuracy = checkBoundAccuracy(time, values, needsScaling, physicalScale,
          rateColumns, completion, certified, nullptr, false, source, &initialScales);
      if (accuracy == AccuracyStatus::RestoreInitial) {
        std::copy(saved.begin(), saved.end(), u);
        if (!completeCandidate()) return false;
        accuracy = checkBoundAccuracy(time, values, needsScaling, physicalScale,
            rateColumns, completion, certified, &pointDirection, projected);
      }
    }
    if (projected && accuracy == AccuracyStatus::NeedsSolve && !pointDirection.empty()) {
      // On a completed graph J dx = -F supplies the retained (Schur) direction.
      // Direct coordinates are source functions of the new retained values.
      // Only a fully re-evaluated point can pass. 双尺度、原行和失败撤销照常生效。
      double norm = 0;
      const auto &scales = kernel->getVariableScale();
      for (size_t i = 0; i < pointDirection.size(); ++i)
        norm = std::hypot(norm, pointDirection[i] * scales[i]);
      const double limit = configuration.maximumNewtonStep;
      if (std::isfinite(norm) && norm > 0) {
        if (!source->advanceFeedback(time, values, pointDirection, norm > limit ? limit / norm : 1.0))
          return reject("invalid projected publication correction");
        pointDirection.clear();
        if (!completeCandidate()) return false;
        accuracy = checkAccuracy(time, values, needsScaling, physicalScale,
                                 rateColumns, completion, certified, &pointDirection);
      } else {
        // 中文：未得到有界候选时保留入口，由原求解器及求解后的新检查决定是否接受。
        // No bounded candidate was formed. Let the existing native stop and
        // its fresh post-solve check decide this unchanged point.
        pointDirection.clear();
      }
    }
    auto correctedPoint=[&]() {
      // 中文：每次发表只试一个有界候选，改变输入后必须重验原残差、修正和绑定。
      // One bounded candidate per publication. Every modified input must
      // satisfy the original residual, fresh correction and binding again.
      double norm = 0;
      const auto &scale = kernel->getVariableScale();
      for (size_t i = 0; i < pointDirection.size(); ++i)
        norm = std::hypot(norm, pointDirection[i] * scale[i]);
      if (!std::isfinite(norm) || !(norm > 0) ||
          !std::isfinite(configuration.maximumNewtonStep) ||
          !(configuration.maximumNewtonStep > 0))
        return reject("invalid scaled algebraic publication step");
      const double fraction = norm > configuration.maximumNewtonStep
          ? configuration.maximumNewtonStep / norm : 1.;
      double *candidate = N_VGetArrayPointer(values);
      for (size_t i = 0; i < pointDirection.size(); ++i) {
        candidate[i] += fraction * pointDirection[i];
        if (!std::isfinite(candidate[i]))
          return reject("nonfinite algebraic publication candidate");
      }
      if (!completeCandidate()) return false;
      accuracy = checkAccuracy(time, values, needsScaling, physicalScale,
                               rateColumns, completion, certified);
      return true;
    };
    // Only an open, same-epoch chart interval may spend its entry
    // correction here. Keep the entry weights and re-evaluate the complete
    // original F/J and correction at the moved point before accepting it.
    // 仅同代次开区间借用入口牛顿方向，不借用数值证书或放宽验收门。
    if (blockCorrection && !source && !completionOnly &&
        accuracy==AccuracyStatus::NeedsSolve && !pointDirection.empty()) {
      if (!correctedPoint()) return false;
      pointDirection.clear();
      if (accuracy!=AccuracyStatus::Accepted) N_VScale(1,destination,values);
    }
    if (accuracy == AccuracyStatus::Failure)
      return false;
    if (accuracy == AccuracyStatus::UncertifiedFactorization && !scaled)
      return reject("algebraic initialization Jacobian unavailable or singular");
    if (accuracy != AccuracyStatus::Accepted) {
      // 中文：仅观察率时固定状态与外部代数量，任何未满足的原行都会阻止输出。
      // A rate-only observation fixes the exterior algebraic values as well as
      // the accepted states. An unresolved original row rejects this output.
      if (completionOnly)
        return false;
      auto status = kernel->solve(time);
      if (status != Kernel::SolveStatus::Success)
        return reject(status == Kernel::SolveStatus::FatalFailure
                          ? "algebraic callback or solver failure"
                          : "algebraic nonlinear convergence failure");
      // Bind the direction to the actual returned point. A native residual
      // stop can leave an unresolved algebraic coordinate even after a move.
      // 中文：原生只保证其停止条件。移动后必须先完整回代，再用新点的原 F/J。
      const bool unchanged = kernel->getLastSolveFlag() == KIN_INITIAL_GUESS_OK &&
                             kernel->getLastNonlinearIterations() == 0;
      if (!unchanged || pointDirection.empty()) {
        pointDirection.clear();
        if (!completeCandidate()) return false;
        accuracy = checkAccuracy(time, values, needsScaling, physicalScale,
                                 rateColumns, completion, certified, &pointDirection);
      }
      if (accuracy == AccuracyStatus::NeedsSolve && !pointDirection.empty() &&
          !correctedPoint()) return false;
      if (accuracy == AccuracyStatus::Failure)
        return false;
      if (accuracy == AccuracyStatus::UncertifiedFactorization)
        return reject("algebraic acceptance Jacobian unavailable or singular");
      if (accuracy != AccuracyStatus::Accepted)
        return false; // Fresh check supplied the failing object and guard.
    }
    N_VScale(1, values, destination);
    return true;
  } catch (...) {
    return reject("algebraic callback threw an exception");
  }
}

AlgebraicExecution::AccuracyStatus
AlgebraicExecution::checkAccuracy(double time, N_Vector values,
                                  bool &needsScaling) {
  return checkAccuracy(time, values, needsScaling, {});
}

AlgebraicExecution::AccuracyStatus
AlgebraicExecution::checkAccuracy(double time, N_Vector values,
                                  bool &needsScaling,
                                  const ResidualScaleProvider &physicalScale) {
  return checkAccuracy(time, values, needsScaling, physicalScale, {});
}

AlgebraicExecution::AccuracyStatus
AlgebraicExecution::checkAccuracy(double time, N_Vector values,
                                  bool &needsScaling,
                                  const ResidualScaleProvider &physicalScale,
                                  const std::vector<uint8_t> &rateColumns) {
  return checkAccuracy(time,values,needsScaling,physicalScale,rateColumns,{});
}

AlgebraicExecution::AccuracyStatus
AlgebraicExecution::checkAccuracy(double time, N_Vector values,
                                  bool &needsScaling,
                                  const ResidualScaleProvider &physicalScale,
                                  const std::vector<uint8_t> &rateColumns,
                                  const SourceAffineCompletion &completion,
                                  const std::vector<uint8_t> *certified,
                                  std::vector<double> *pointDirection) {
  return checkBoundAccuracy(time, values, needsScaling, physicalScale, rateColumns,
                            completion, certified, pointDirection, false);
}

// 中文：区分仍需迭代、无法证明分解和真正失败，让调用者选择合法的后续路径。
// English: Distinguish further iteration from missing factorization evidence and hard failure so the caller can select a valid continuation.
AlgebraicExecution::AccuracyStatus AlgebraicExecution::checkBoundAccuracy(
    double time, N_Vector values, bool &needsScaling, const ResidualScaleProvider &physicalScale,
    const std::vector<uint8_t> &rateColumns, const SourceAffineCompletion &completion,
    const std::vector<uint8_t> *certified, std::vector<double> *pointDirection,
    bool retainFullDirection, PublicationAffineExecution *source,
    std::vector<double> *entryRows) {
  failure.clear();
  auto reject = [&](const char *reason) {
    failure = reason;
    return AccuracyStatus::Failure;
  };
  if (completion.complete || completion.isCurrent) {
    if (!completion.complete || !completion.isCurrent)
      return reject("incomplete source-affine lifecycle binding");
    if (!certified || certified->size()!=configuration.size ||
        rateColumns.size()!=configuration.size)
      return reject("source-affine completion failed or invalid column binding");
    for (uint64_t i=0;i<configuration.size;++i)
      if ((*certified)[i]>1 || ((*certified)[i] && !rateColumns[i]))
        return reject("source-affine completion attempted to certify a non-rate column");
  }
  // Use one acceptance gate for both representations. An unqualified
  // direction cannot move the trial or supply values to KINSOL.
  // 同一原行与修正门。由原生命周期所有者决定是否进行私有试探。
  auto assess = [&](const std::vector<double> &rowWeights,
                    std::vector<double> correction, bool border) {
    if (rowWeights.size()!=configuration.size ||
        (border && correction.size()!=configuration.size))
      return reject("invalid fixed point linear solution");
    std::vector<double> rhs(configuration.size);
    residualNorm = correctionNorm = 0;
    double algebraicCorrectionNorm = 0, rateCorrectionNorm = 0, unprovedRateCorrectionNorm = 0;
    for (uint64_t i = 0; i < configuration.size; ++i) {
      rhs[i] = -N_VGetArrayPointer(residualScratch)[i];
      if (!std::isfinite(rhs[i]))
        return reject("nonfinite algebraic residual");
      residualNorm = std::max(residualNorm,
          std::abs(rhs[i]) * rowWeights[i]);
    }
    if (!border && !kernel->solveFactorized(rhs, correction))
      return reject("algebraic acceptance correction unavailable");
    for (uint64_t i = 0; i < configuration.size; ++i) {
      double value = N_VGetArrayPointer(values)[i];
      double weight = absoluteTolerances[i] + relativeTolerance * std::abs(value);
      if (!std::isfinite(value) || !std::isfinite(correction[i]) ||
          !(weight > 0) || !std::isfinite(weight))
        return reject("nonfinite algebraic solution or accuracy weight");
      const double ratio = std::abs(correction[i]) / weight;
      if (!certified || !(*certified)[i])
        correctionNorm = std::max(correctionNorm, ratio);
      double &roleNorm = !rateColumns.empty() && rateColumns[i]
                             ? rateCorrectionNorm : algebraicCorrectionNorm;
      roleNorm = std::max(roleNorm, ratio);
      if (!rateColumns.empty() && rateColumns[i] && (!certified || !(*certified)[i]))
        unprovedRateCorrectionNorm=std::max(unprovedRateCorrectionNorm,ratio);
    }
    if (certified && !completion.isCurrent(time,values))
      return reject("source-affine point or binding invalidated during full F/J");
    // The source-bound completion, if present, ACTUALLY solved its affine rate
    // block. Only its exact rate columns replace the legacy correction guard;
    // full original R/F/J, finite correction, all other columns and rollback
    // remain mandatory. This does not certify forward error or trajectory error.
    // 中文：只替换本点实际解过的获证率列；原式/全J/其它列和回滚保护不变。
    // Without a completion this remains the old convergence safeguard. The role-separated norms
    // identify its provenance; neither norm certifies a true point error.
    // In particular, the state-rate absolute scale is still the legacy value
    // coordinate scale, pending a separately qualified replacement.
    // 中文：保留旧收敛保护并明确其来源；两类修正范数都不认证真误差。
    // 率列仍用历史数值坐标尺度，不能据此宣称率具有独立绝对精度。
    if (simulation::getOptions().profiling && border)
      std::cerr << "[ida-augmented-check] time=" << time << " border=" << border
                << " residual=" << residualNorm << " correction=" << correctionNorm
                << " algebraic=" << algebraicCorrectionNorm
                << " unproved_rates=" << unprovedRateCorrectionNorm
                << " tolerance=" << configuration.functionNormTolerance << "\n";
    if (residualNorm <= configuration.functionNormTolerance && correctionNorm <= 1)
      return AccuracyStatus::Accepted;
    if (border) {
      if (!pointDirection || !entryRows || !entryRows->empty() || correctionNorm > 1)
        return AccuracyStatus::NeedsSolve;
      double norm = 0;
      for (size_t i = 0; i < correction.size(); ++i)
        norm = std::hypot(norm, correction[i] / nominals[i]);
      if (!std::isfinite(norm) || !(norm > 0) ||
          !std::isfinite(configuration.maximumNewtonStep) ||
          norm > configuration.maximumNewtonStep)
        return AccuracyStatus::NeedsSolve;
      *pointDirection = std::move(correction);
      return AccuracyStatus::TryInitialMove;
    }
    if (pointDirection && retainFullDirection)
      *pointDirection = std::move(correction);
    else if (pointDirection && !rateColumns.empty() &&
        residualNorm <= configuration.functionNormTolerance &&
        algebraicCorrectionNorm > 1)
      *pointDirection = std::move(correction);
    if (rateColumns.empty())
      failure = "algebraic residual or solution-correction accuracy not met";
    else if (residualNorm > configuration.functionNormTolerance)
      failure = "algebraic residual accuracy not met";
    else {
      failure = unprovedRateCorrectionNorm > 1
          ? "remaining Newton-correction guard not met for state rate; legacy coordinate scale, not a true-error bound"
          : "remaining Newton-correction guard not met for algebraic value";
      failure += " (algebraic C=" + std::to_string(algebraicCorrectionNorm) +
                 ", state-rate C=" + std::to_string(rateCorrectionNorm) + ")";
    }
    return AccuracyStatus::NeedsSolve;
  };
  if (source && certified && physicalScale && needsScaling && entryRows) {
    std::vector<double> rows,correction;
    auto eval = [&](bool prepare) {
      int rc=residual(time,values,residualScratch);
      if (rc || !prepare) return rc;
      return jacobian(time,values,residualScratch,kernel->getJacobianMatrix());
    };
    using Border=AugmentedLinearSolver;
    auto route=Border::verifyInitial(*source,time,nominals,eval,
        N_VGetArrayPointer(residualScratch),rows,correction);
    if (route==Border::Result::Invalid)
      return reject("initial augmented verification callback failed");
    if (route==Border::Result::Ready) {
      if (!entryRows->empty()) rows = *entryRows;
      auto status=assess(rows,std::move(correction),true);
      if (status == AccuracyStatus::TryInitialMove) {
        entryRows->swap(rows);
        return status;
      }
      if (status==AccuracyStatus::Failure) return status;
      if (status==AccuracyStatus::Accepted) {
        std::vector<double> weights(nominals.size());
        for (size_t i=0;i<weights.size();++i) weights[i]=1./nominals[i];
        if (!physicalScale() || !kernel->setScaling(weights,rows))
          return reject("invalid initial verification scale");
        scaled=true;
        needsScaling=false;
        return status;
      }
    }
    if (!entryRows->empty()) return AccuracyStatus::RestoreInitial;
  }
  // 中文：迭代前后共用原来的双门。当前trial的真实J用于解修正，
  // 回调／资源／非有限失败直接传播。迭代前无法取得分解证书时保留原
  // 求解路线；迭代后的证书仍是发布硬门。KLU旧pivot的refactor失败
  // 不是当前矩阵数学奇异的证明，不能把可选前检变成额外准入条件。
  // Both entry and post-iteration use the original two gates. The actual
  // current-trial J determines the correction. Do not hide failed callbacks,
  // resource failures or nonfinite values. An uncertified pre-iteration
  // factorization leaves the original solve intact; post-solve certification
  // remains mandatory. A failed old-pivot KLU refactor is not a mathematical
  // singularity proof and cannot become an extra model admission requirement.
  auto factorization = kernel->factorizeWithStatus(time);
  if (factorization == Kernel::FactorizationStatus::Singular)
    return AccuracyStatus::UncertifiedFactorization;
  if (factorization != Kernel::FactorizationStatus::Success)
    return reject("algebraic acceptance F/J failed or Jacobian singular");
  if (needsScaling) {
    if (!kernel->setScalingFromVariableNominals(nominals))
      return reject("algebraic nominal scaling unavailable");
    if (physicalScale) {
      const auto *physical = physicalScale();
      if (!physical || physical->size() != configuration.size)
        return reject("physical residual scale missing from current Jacobian");
      auto rows = kernel->getResidualScale();
      for (uint64_t i = 0; i < configuration.size; ++i) {
        if (!((*physical)[i] > 0) || !std::isfinite((*physical)[i]))
          return reject("invalid physical residual scale");
        rows[i] = std::min(rows[i], (*physical)[i]);
      }
      if (!kernel->setScaling(kernel->getVariableScale(), rows))
        return reject("physical residual scaling unavailable");
    }
    scaled = true;
    needsScaling = false;
  }
  if (residual(time, values, residualScratch) != 0)
    return reject("algebraic acceptance F/J failed or Jacobian singular");
  return assess(kernel->getResidualScale(),{},false);
}

void AlgebraicExecution::printStatistics() const {
  if (kernel) kernel->printStatistics("algebraic_execution");
  std::cerr << "[algebraic-execution] size=" << configuration.size
            << " IDASolve_calls=0 initial_step=not_applicable"
            << " function_tolerance=" << configuration.functionNormTolerance
            << " step_tolerance=" << configuration.scaledStepTolerance
            << " correction_norm=" << correctionNorm
            << " correction_contract=legacy_coordinate_guard"
            << " residual_norm=" << residualNorm << std::endl;
}
} // namespace marco::runtime::sundials::ida
#endif
