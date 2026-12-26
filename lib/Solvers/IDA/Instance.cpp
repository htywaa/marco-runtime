// 中文：由登记的物理方程构造当前积分系统。事件和换基都从已接受检查点开始，试探不得污染对外状态。
// English: Build the active integration system from registered physical equations. Events and basis changes start at accepted checkpoints and isolate trial state.
#ifdef SUNDIALS_ENABLE

#include "marco/Runtime/Solvers/IDA/Instance.h"
#include "SubBlockViewV1.h"
#include "../DimensionlessScaling.h"
#include "ConstraintExecutionRuntime.h"
#include "SchurProjection.h"
#include "C2ReconstructionRuntime.h"
#include "FixedTimeExecution.h"
#include "IntegrationKrylov.h"
#include "StructuredInvocation.h"
#include "AugmentedLinearSolver.h"
#include "DeviceExecutionBackend.h"
#include "DirectTraversal.h"
#include "marco/Runtime/Solvers/IDA/AlgebraicExecution.h"
#include "marco/Runtime/Solvers/IDA/InitialAlgebraicPredictor.h"
#include "marco/Runtime/Simulation/Options.h"
#include "marco/Runtime/Solvers/IDA/Options.h"
#include "marco/Runtime/Solvers/IDA/Profiler.h"
#include "marco/Runtime/Solvers/KINSOL/Instance.h"
#include "marco/Runtime/Solvers/IDA/DirectStorage.h"
#include "ContiguousVarRun.h"
#include "marco/Runtime/Solvers/KINSOL/Options.h"
#include "marco/Runtime/Support/MemoryManagement.h"
#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <set>
#include <sstream>
#include <thread>
#include <tuple>

using namespace ::marco::runtime;
using namespace ::marco::runtime::sundials;
using namespace ::marco::runtime::sundials::ida;

//===---------------------------------------------------------------------===//
// Solver
//===---------------------------------------------------------------------===//

namespace marco::runtime::sundials::ida {
#include "SparseRowLookup.inc"
// 中文：私有生成钩子可选；旧模型与旧运行库仍使用自带栈空间的回调。
// Optional private code-generation hook. Older models and old runtimes
// retain the original callback with its own stack storage.
extern "C" void *_MidaBorrowStablePointValuesV1(const void *layout, uint64_t words) {
  return CallbackFrames::borrow(layout, words);
}
#include "RuntimeDiagnosticsConfig.inc"

static uint64_t elapsedMillisecondsSince(
    std::chrono::steady_clock::time_point start) {
  auto elapsed = std::chrono::steady_clock::now() - start;
  return std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count();
}

ConstraintConditionEstimate
estimateConstraintCondition(const std::vector<double> &matrix, uint64_t size) {
  // 中文：该 dense LU 仅服务小型局部 condition block 的诊断/测试；完整
  // component Jacobian 始终留在 sparse KLU 路径，不构造全局 dense 矩阵。
  // English: This dense LU is only for diagnostics/tests of small local
  // condition blocks. Full component Jacobians stay on the sparse KLU path and
  // are never materialized as global dense matrices.
  ConstraintConditionEstimate result;
  if (size == 0 || matrix.size() != size * size) {
    result.rankDeficient = true;
    result.oneNormCondition = std::numeric_limits<double>::infinity();
    return result;
  }

  double infinityNorm = 0;
  double oneNorm = 0;
  for (uint64_t row = 0; row < size; ++row) {
    double rowSum = 0;
    for (uint64_t column = 0; column < size; ++column) {
      rowSum += std::abs(matrix[row * size + column]);
    }
    infinityNorm = std::max(infinityNorm, rowSum);
  }
  for (uint64_t column = 0; column < size; ++column) {
    double columnSum = 0;
    for (uint64_t row = 0; row < size; ++row) {
      columnSum += std::abs(matrix[row * size + column]);
    }
    oneNorm = std::max(oneNorm, columnSum);
  }

  const double threshold =
      100 * std::numeric_limits<double>::epsilon() *
      std::max(1.0, infinityNorm);
  std::vector<double> lu = matrix;
  std::vector<uint64_t> permutation(size);
  for (uint64_t i = 0; i < size; ++i) {
    permutation[i] = i;
  }

  result.minimumPivot = std::numeric_limits<double>::infinity();
  for (uint64_t column = 0; column < size; ++column) {
    uint64_t pivotRow = column;
    double pivotMagnitude = std::abs(lu[column * size + column]);
    for (uint64_t row = column + 1; row < size; ++row) {
      double candidate = std::abs(lu[row * size + column]);
      if (candidate > pivotMagnitude) {
        pivotMagnitude = candidate;
        pivotRow = row;
      }
    }

    if (pivotMagnitude <= threshold || !std::isfinite(pivotMagnitude)) {
      result.rankDeficient = true;
      break;
    }
    if (pivotRow != column) {
      for (uint64_t j = 0; j < size; ++j) {
        std::swap(lu[column * size + j], lu[pivotRow * size + j]);
      }
      std::swap(permutation[column], permutation[pivotRow]);
    }

    double pivot = std::abs(lu[column * size + column]);
    result.minimumPivot = std::min(result.minimumPivot, pivot);
    result.maximumPivot = std::max(result.maximumPivot, pivot);
    ++result.rank;
    for (uint64_t row = column + 1; row < size; ++row) {
      lu[row * size + column] /= lu[column * size + column];
      for (uint64_t j = column + 1; j < size; ++j) {
        lu[row * size + j] -=
            lu[row * size + column] * lu[column * size + j];
      }
    }
  }

  if (result.rank != size) {
    result.rankDeficient = true;
    result.oneNormCondition = std::numeric_limits<double>::infinity();
    if (!std::isfinite(result.minimumPivot)) {
      result.minimumPivot = 0;
    }
    return result;
  }

  double inverseOneNorm = 0;
  std::vector<double> rhs(size);
  std::vector<double> y(size);
  std::vector<double> x(size);
  for (uint64_t inverseColumn = 0; inverseColumn < size; ++inverseColumn) {
    for (uint64_t row = 0; row < size; ++row) {
      rhs[row] = permutation[row] == inverseColumn ? 1.0 : 0.0;
      y[row] = rhs[row];
      for (uint64_t j = 0; j < row; ++j) {
        y[row] -= lu[row * size + j] * y[j];
      }
    }
    for (uint64_t reverse = size; reverse > 0; --reverse) {
      uint64_t row = reverse - 1;
      x[row] = y[row];
      for (uint64_t j = row + 1; j < size; ++j) {
        x[row] -= lu[row * size + j] * x[j];
      }
      x[row] /= lu[row * size + row];
    }
    double columnSum = 0;
    for (double value : x) {
      columnSum += std::abs(value);
    }
    inverseOneNorm = std::max(inverseOneNorm, columnSum);
  }

  result.oneNormCondition = oneNorm * inverseOneNorm;
  result.reciprocalCondition =
      result.oneNormCondition > 0 ? 1.0 / result.oneNormCondition : 1;
  return result;
}

bool requiresDynamicStateSelection(
    const ConstraintConditionEstimate &estimate, bool failedLocalTrial) {
  constexpr double hardConditionLimit = 1e8;
  constexpr double failedTrialConditionLimit = 1e6;
  return estimate.rankDeficient ||
         !std::isfinite(estimate.oneNormCondition) ||
         estimate.oneNormCondition >= hardConditionLimit ||
         (failedLocalTrial &&
          estimate.oneNormCondition >= failedTrialConditionLimit);
}

bool shouldRequestConstraintStateSetSwitch(
    const ConstraintConditionEstimate &estimate, bool failedLocalTrial) {
  constexpr double switchHysteresisLimit = 1e3;
  return requiresDynamicStateSelection(estimate, failedLocalTrial) ||
         (std::isfinite(estimate.oneNormCondition) &&
          estimate.oneNormCondition >= switchHysteresisLimit);
}


ConstraintBasisHealthAction classifyConstraintBasisHealth(
    const ConstraintBasisHealthCertificate &certificate,
    bool failedLocalTrial) {
  // 中文：既有公开C++接口和原联合chart语义保持不变。
  // Preserve the existing symbol and joint-chart contract for all old callers.
  return classifyExecutionHealth(certificate, failedLocalTrial, true);
}

ConstraintBasisHealthAction classifyConstraintReconstructionHealth(
    const ConstraintReconstructionHealthCertificate &certificate,
    bool failedLocalTrial,bool hasCoordinateChart) {
  // 中文：相同数值政策作用于新表示的实际反馈闭包；不写回V1证书。
  // Apply the same numeric policy to the actual reconstructed feedback
  // closure. Never store this result in a V1 full-closure field.
  ConstraintBasisHealthCertificate applicable;
  applicable.chart=certificate.composedChart;
  applicable.localClosure=certificate.feedback;
  applicable.responseAmplification=certificate.feedbackResponseAmplification;
  applicable.responseAvailable=certificate.responseAvailable;
  return classifyExecutionHealth(applicable,failedLocalTrial,hasCoordinateChart);
}

IDARestartRecoveryState createIDARestartRecoveryState(
    double acceptedStep, double outputStep, double configuredInitialStep,
    double configuredMinimumStep, double configuredMaximumStep) {
  // 中文：IDAReInit 丢弃高阶历史，因此以最近 accepted step 为锚点选择较小
  // 初始步长，并在后续 accepted steps 中逐级恢复 step/order 上限。
  // English: IDAReInit discards high-order history. Anchor a smaller initial
  // step to the latest accepted step and restore step/order limits gradually
  // over subsequent accepted steps.
  IDARestartRecoveryState state;
  double referenceStep = std::abs(acceptedStep);
  if (!(referenceStep > 0) || !std::isfinite(referenceStep)) {
    referenceStep = std::abs(configuredInitialStep);
  }
  if (!(referenceStep > 0) || !std::isfinite(referenceStep)) {
    referenceStep = std::abs(outputStep);
  }
  if (!(referenceStep > 0) || !std::isfinite(referenceStep)) {
    return state;
  }
  if (configuredMaximumStep > 0 &&
      std::isfinite(configuredMaximumStep)) {
    referenceStep = std::min(referenceStep, configuredMaximumStep);
  }
  double minimumStep =
      configuredMinimumStep > 0 && std::isfinite(configuredMinimumStep)
          ? configuredMinimumStep
          : 0;
  state.initialStep = std::max(minimumStep, referenceStep * 0.25);
  state.targetStep = std::max(state.initialStep, referenceStep);
  state.currentStepLimit =
      std::min(state.targetStep, state.initialStep * 2);
  state.currentMaximumOrder = 1;
  state.targetMaximumOrder = 5;
  state.active = true;
  return state;
}

bool advanceIDARestartRecoveryState(IDARestartRecoveryState &state) {
  if (!state.active) {
    return true;
  }
  ++state.acceptedSteps;
  state.currentMaximumOrder =
      std::min(state.targetMaximumOrder, state.currentMaximumOrder + 1);
  state.currentStepLimit =
      std::min(state.targetStep, state.currentStepLimit * 2);
  bool complete = state.currentMaximumOrder == state.targetMaximumOrder &&
                  state.currentStepLimit >= state.targetStep;
  if (complete) {
    state.active = false;
  }
  return complete;
}

bool isSafeConstraintStateSetCandidate(bool localSolveSucceeded,
                                       double maximumCondition,
                                       double maximumConstraintResidual,
                                       double maximumOuterStateJump) {
  return localSolveSucceeded && std::isfinite(maximumCondition) &&
         maximumCondition <= 1e4 &&
         std::isfinite(maximumConstraintResidual) &&
         maximumConstraintResidual <= 1e-10 &&
         std::isfinite(maximumOuterStateJump) &&
         maximumOuterStateJump <= 1e-9;
}

bool hasCompleteConstraintResidualCertificate(
    const ConstraintResidualRoleCounts &expected,
    const ConstraintResidualRoleCounts &observed) {
  return observed.position == expected.position &&
         observed.tangent == expected.tangent &&
         observed.highest == expected.highest &&
         observed.support == expected.support;
}

std::optional<double> getMaximumConstraintSwitchScopeCondition(
    const std::vector<ConstraintSwitchHealthSample> &samples,
    ConstraintSwitchScope scope) {
  std::optional<double> result;
  for (const ConstraintSwitchHealthSample &sample : samples) {
    if (sample.scope != scope) {
      continue;
    }
    if (!std::isfinite(sample.condition)) {
      return std::numeric_limits<double>::infinity();
    }
    result = std::max(result.value_or(0), sample.condition);
  }
  return result;
}

static auto constraintExecutionEpochOrdering(
    const ConstraintExecutionEpochCandidate &candidate) {
  return std::tuple(candidate.preferDummyScalars,
                    candidate.defaultDummyScalars,
                    std::numeric_limits<uint64_t>::max() -
                        candidate.avoidDummyScalars,
                    candidate.condition, candidate.epochId);
}

std::optional<uint64_t> selectConstraintExecutionEpoch(
    const std::vector<ConstraintExecutionEpochCandidate> &candidates) {
  // 中文：只在 safe candidates 中按 stateSelect 软代价、condition 和稳定 ID
  // 排序；硬约束已由编译期 epoch certificate 保证。
  // English: Rank only safe candidates by stateSelect soft cost, condition,
  // and stable ID. Compile-time epoch certificates already enforce hard
  // constraints.
  const ConstraintExecutionEpochCandidate *best = nullptr;
  for (const ConstraintExecutionEpochCandidate &candidate : candidates) {
    if (!candidate.safe) {
      continue;
    }
    if (best == nullptr || constraintExecutionEpochOrdering(candidate) <
                               constraintExecutionEpochOrdering(*best)) {
      best = &candidate;
    }
  }
  return best == nullptr ? std::nullopt
                         : std::optional<uint64_t>(best->epochId);
}

bool shouldSuppressIDAError(int errorCode, bool pendingBasisSwitch,
                            bool expectedConstraintFailure) {
  return (pendingBasisSwitch || expectedConstraintFailure) &&
         (errorCode == IDA_RES_FAIL || errorCode == IDA_REP_RES_ERR);
}

bool composeExecutionGroupDerivative(
    double directDerivative,
    const std::vector<double> &crossDerivatives,
    const std::vector<double> &dependencyResponses, double &result) {
  if (!std::isfinite(directDerivative) ||
      crossDerivatives.size() != dependencyResponses.size()) {
    return false;
  }
  // 中文：DAG sensitivity 按拓扑序合成 direct term 与上游 local response；
  // 非有限输入立即拒绝，不能静默污染 Schur correction。
  // English: Compose the direct term with upstream local responses in DAG
  // order. Reject non-finite inputs immediately rather than silently
  // contaminating the Schur correction.
  result = directDerivative;
  for (uint64_t i = 0; i < crossDerivatives.size(); ++i) {
    if (!std::isfinite(crossDerivatives[i]) ||
        !std::isfinite(dependencyResponses[i])) {
      return false;
    }
    result -= crossDerivatives[i] * dependencyResponses[i];
  }
  return std::isfinite(result);
}

IDAInstance::IDAInstance()
    : startTime(simulation::getOptions().startTime),
      endTime(simulation::getOptions().endTime),
      timeStep(getOptions().timeStep) {
#if SUNDIALS_VERSION_MAJOR >= 7
#ifdef MPI_ENABLE
  comm = MPI_COMM_WORLD;
#else
  comm = SUN_COMM_NULL;
#endif
#endif

  // Initially there is are no variables or equations in the instance.
  variableOffsets.push_back(0);
  equationOffsets.push_back(0);

  if (marco::runtime::simulation::getOptions().debug) {
    std::cerr << "[IDA] Instance created" << std::endl;
  }
}

IDAInstance::~IDAInstance() {
  if (marco::runtime::simulation::getOptions().profiling && initialized &&
      getNumOfScalarEquations() != 0) {
    std::cerr << "[ida-statistics] phase=final_epoch instance=" << this
              << " epoch=" << statisticsEpoch
              << " time=" << currentTime << std::endl;
    printStatistics();
  }
  if (marco::runtime::simulation::getOptions().profiling)
    printConstraintExecutionStatistics("[ida-local-statistics]");
  if (isStage6GRuntimeProbeEnabled() && !constraintComponents.empty()) {
    printConstraintProbeSummary();
  }

  // 中文：初始化可能在分配向量后、IDACreate 前因晚期结构证书失败；只释放实际已构造的资源。
  // Initialization can reject a late structural certificate after allocating
  // vectors but before IDACreate. Release only resources actually constructed.
  if (idaMemory) IDAFree(&idaMemory);
  if (fixedTimeExecution)
    fixedTimeExecution->integrationCorrector.reset();
  if (linearSolver) SUNLinSolFree(linearSolver);
  if (sparseMatrix) SUNMatDestroy(sparseMatrix);
  if (variablesVector) N_VDestroy(variablesVector);
  if (derivativesVector) N_VDestroy(derivativesVector);
  if (idVector) N_VDestroy(idVector);
  if (tolerancesVector) N_VDestroy(tolerancesVector);

#if SUNDIALS_VERSION_MAJOR >= 6
  if (ctx != nullptr) {
    SUNContext_Free(&ctx);
  }
#endif

  if (marco::runtime::simulation::getOptions().debug) {
    std::cerr << "[IDA] Instance destroyed" << std::endl;
  }
}

void IDAInstance::setStartTime(double time) {
  startTime = time;

  if (marco::runtime::simulation::getOptions().debug) {
    std::cerr << "[IDA] Start time set to " << startTime << std::endl;
  }
}

void IDAInstance::setEndTime(double time) {
  endTime = time;

  if (marco::runtime::simulation::getOptions().debug) {
    std::cerr << "[IDA] End time set to " << endTime << std::endl;
  }
}

void IDAInstance::setTimeStep(double step) {
  assert(step > 0);
  timeStep = step;

  if (marco::runtime::simulation::getOptions().debug) {
    std::cerr << "[IDA] Time step set to " << timeStep << std::endl;
  }
}

void IDAInstance::setSuppressAlgebraicErrorTest(bool suppress) {
  modelSuppressAlgebraicErrorTest = suppress ? SUNTRUE : SUNFALSE;
}

void IDAInstance::registerConstraintComponent(uint64_t componentId) {
  // 中文：注册阶段只收集编译期 descriptor，不分配 IDA/KINSOL 对象；所有 owner
  // 与 square 证书会在 initialize 前统一验证。
  // English: Registration only collects compile-time descriptors and allocates
  // no IDA/KINSOL objects. Ownership and square certificates are validated as a
  // whole before initialization.
  constraintComponents[componentId] = {componentId, 0, 0, 0, 0,
                                       0,           0, 0, 0};
}

void IDAInstance::registerConstraintComponentRoleOwnership(
    uint64_t componentId, const char *role, uint64_t ownedScalars,
    uint64_t residualScalars) {
  if (constraintComponents.find(componentId) == constraintComponents.end()) {
    registerConstraintComponent(componentId);
  }
  ConstraintComponentDescriptor &component =
      constraintComponents[componentId];
  std::string roleName = role ? role : "unknown";
  if (roleName == "position") {
    component.positionScalars = ownedScalars;
    component.residualPositionScalars = residualScalars;
  } else if (roleName == "tangent") {
    component.tangentScalars = ownedScalars;
    component.residualTangentScalars = residualScalars;
  } else if (roleName == "highest") {
    component.highestScalars = ownedScalars;
    component.residualHighestScalars = residualScalars;
  } else if (roleName == "auxiliary_support") {
    component.supportScalars = ownedScalars;
    component.residualSupportScalars = residualScalars;
  }
}

void IDAInstance::registerConstraintEquation(uint64_t componentId,
                                             Equation equation,
                                             const char *role,
                                             uint64_t order,
                                             const char *matchedVariableName) {
  if (constraintComponents.find(componentId) == constraintComponents.end()) {
    registerConstraintComponent(componentId);
  }
  constraintEquations.push_back({componentId, equation,
                                 role ? role : "unknown", order,
                                 matchedVariableName ? matchedVariableName
                                                     : ""});
}

void IDAInstance::registerConstraintVariable(uint64_t componentId,
                                             Variable variable,
                                             const char *role,
                                             const char *name) {
  if (constraintComponents.find(componentId) == constraintComponents.end()) {
    registerConstraintComponent(componentId);
  }
  constraintVariables.push_back(
      {componentId, variable, role ? role : "unknown", name ? name : ""});
}

void IDAInstance::registerSolverExecutionGroup(uint64_t groupId,
                                               const char *kind,
                                               const char *mode,
                                               uint64_t topologicalOrder) {
  SolverExecutionGroupDescriptor descriptor{
      groupId,
      kind ? kind : "unknown",
      mode ? mode : "unknown",
      topologicalOrder,
      0,
      0,
      0,
      0,
      {},
      {}};
  auto [it, inserted] =
      solverExecutionGroups.emplace(groupId, std::move(descriptor));
  if (!inserted) {
    it->second.kind = "invalid_duplicate";
  }
}

void IDAInstance::registerSolverExecutionGroupCertificate(
    uint64_t groupId, uint64_t outerEquationScalars,
    uint64_t outerVariableScalars, uint64_t localEquationScalars,
    uint64_t localVariableScalars) {
  auto group = solverExecutionGroups.find(groupId);
  if (group == solverExecutionGroups.end()) {
    return;
  }
  group->second.outerEquationScalars = outerEquationScalars;
  group->second.outerVariableScalars = outerVariableScalars;
  group->second.localEquationScalars = localEquationScalars;
  group->second.localVariableScalars = localVariableScalars;
}

void IDAInstance::registerSolverExecutionGroupMember(uint64_t groupId,
                                                     uint64_t componentId) {
  auto group = solverExecutionGroups.find(groupId);
  if (group == solverExecutionGroups.end() ||
      !group->second.semanticComponentIds.insert(componentId).second) {
    if (group != solverExecutionGroups.end()) {
      group->second.kind = "invalid_duplicate_member";
    }
    return;
  }
}

void IDAInstance::registerSolverExecutionGroupDependency(
    uint64_t groupId, uint64_t dependencyGroupId) {
  auto group = solverExecutionGroups.find(groupId);
  if (group == solverExecutionGroups.end() ||
      !group->second.dependencies.insert(dependencyGroupId).second ||
      groupId == dependencyGroupId) {
    if (group != solverExecutionGroups.end()) {
      group->second.kind = "invalid_dependency";
    }
    return;
  }
}

void IDAInstance::enableConstraintComponentExecution(
    uint64_t executionGroupId) {
  if (solverExecutionGroups.find(executionGroupId) ==
      solverExecutionGroups.end()) {
    SolverExecutionGroupDescriptor legacy{
        executionGroupId, "constraint", "exact_causalized", 0,
        0, 0, 0, 0, {}, {}};
    legacy.semanticComponentIds.insert(executionGroupId);
    solverExecutionGroups.emplace(executionGroupId, std::move(legacy));
    if (constraintComponents.find(executionGroupId) ==
        constraintComponents.end()) {
      registerConstraintComponent(executionGroupId);
    }
  }
  executableConstraintComponents.insert(executionGroupId);
}

void IDAInstance::registerConstraintVariableExecution(
    uint64_t executionGroupId, Variable variable, const char *owner) {
  enableConstraintComponentExecution(executionGroupId);
  constraintVariableExecutions.push_back(
      {executionGroupId, variable, owner ? owner : "unknown"});
}

void IDAInstance::registerConstraintEquationExecution(
    uint64_t executionGroupId, Equation equation, const char *owner) {
  enableConstraintComponentExecution(executionGroupId);
  constraintEquationExecutions.push_back(
      {executionGroupId, equation, owner ? owner : "unknown"});
}

void IDAInstance::registerConstraintStateSet(uint64_t componentId,
                                             uint64_t stateSetId,
                                             bool active,
                                             const char *canonicalKey) {
  constraintStateSets.push_back(
      {componentId, stateSetId, active,
       canonicalKey ? canonicalKey : ""});
}

void IDAInstance::registerConstraintStateSetVariable(
    uint64_t componentId, uint64_t stateSetId, Variable variable,
    const char *owner, const char *name) {
  constraintStateSetVariables.push_back(
      {componentId, stateSetId, variable, owner ? owner : "unknown",
       name ? name : ""});
}

void IDAInstance::registerConstraintStateSetEquation(
    uint64_t componentId, uint64_t stateSetId, Equation equation,
    const char *owner, const char *role, uint64_t order,
    const char *matchedVariableName) {
  constraintStateSetEquations.push_back(
      {componentId, stateSetId, equation, owner ? owner : "unknown",
       role ? role : "unknown", order,
      matchedVariableName ? matchedVariableName : ""});
}

void IDAInstance::registerConstraintExecutionEpoch(
    uint64_t domainId, uint64_t epochId, bool active,
    const char *canonicalKey, uint64_t preferDummyScalars,
    uint64_t defaultDummyScalars, uint64_t avoidDummyScalars) {
  auto key = std::make_pair(domainId, epochId);
  ConstraintExecutionEpochDescriptor descriptor{
      domainId,
      epochId,
      active,
      canonicalKey ? canonicalKey : "",
      preferDummyScalars,
      defaultDummyScalars,
      avoidDummyScalars,
      {}};
  if (!constraintExecutionEpochs.emplace(key, std::move(descriptor)).second) {
    constraintExecutionEpochs[key].canonicalKey = "invalid_duplicate";
  }
}

void IDAInstance::registerConstraintExecutionEpochTransition(
    uint64_t domainId, uint64_t fromEpochId, uint64_t toEpochId) {
  auto epoch = constraintExecutionEpochs.find({domainId, fromEpochId});
  if (epoch == constraintExecutionEpochs.end() || fromEpochId == toEpochId ||
      !epoch->second.transitions.insert(toEpochId).second) {
    if (epoch != constraintExecutionEpochs.end()) {
      epoch->second.canonicalKey = "invalid_transition";
    }
  }
}

void IDAInstance::registerConstraintExecutionEpochGroup(
    uint64_t domainId, uint64_t epochId, uint64_t executionGroupId,
    const char *kind, const char *mode, uint64_t topologicalOrder,
    uint64_t outerEquationScalars, uint64_t outerVariableScalars,
    uint64_t localEquationScalars, uint64_t localVariableScalars) {
  auto key = std::make_tuple(domainId, epochId, executionGroupId);
  ConstraintExecutionEpochGroupDescriptor descriptor{
      domainId,
      epochId,
      SolverExecutionGroupDescriptor{
          executionGroupId,
          kind ? kind : "unknown",
          mode ? mode : "unknown",
          topologicalOrder,
          outerEquationScalars,
          outerVariableScalars,
          localEquationScalars,
          localVariableScalars,
          {},
          {}}};
  if (!constraintExecutionEpochGroups.emplace(key, std::move(descriptor))
           .second) {
    constraintExecutionEpochGroups[key].group.kind = "invalid_duplicate";
  }
}

void IDAInstance::registerConstraintExecutionEpochGroupCertificate(
    uint64_t domainId, uint64_t epochId, uint64_t executionGroupId,
    uint64_t outerEquationScalars, uint64_t outerVariableScalars,
    uint64_t localEquationScalars, uint64_t localVariableScalars) {
  auto group = constraintExecutionEpochGroups.find(
      {domainId, epochId, executionGroupId});
  if (group == constraintExecutionEpochGroups.end()) {
    return;
  }
  group->second.group.outerEquationScalars = outerEquationScalars;
  group->second.group.outerVariableScalars = outerVariableScalars;
  group->second.group.localEquationScalars = localEquationScalars;
  group->second.group.localVariableScalars = localVariableScalars;
}

void IDAInstance::registerConstraintExecutionEpochGroupMember(
    uint64_t domainId, uint64_t epochId, uint64_t executionGroupId,
    uint64_t componentId) {
  auto group = constraintExecutionEpochGroups.find(
      {domainId, epochId, executionGroupId});
  if (group == constraintExecutionEpochGroups.end() ||
      !group->second.group.semanticComponentIds.insert(componentId).second) {
    if (group != constraintExecutionEpochGroups.end()) {
      group->second.group.kind = "invalid_duplicate_member";
    }
  }
}

void IDAInstance::registerConstraintExecutionEpochGroupDependency(
    uint64_t domainId, uint64_t epochId, uint64_t executionGroupId,
    uint64_t dependencyGroupId) {
  auto group = constraintExecutionEpochGroups.find(
      {domainId, epochId, executionGroupId});
  if (group == constraintExecutionEpochGroups.end() ||
      executionGroupId == dependencyGroupId ||
      !group->second.group.dependencies.insert(dependencyGroupId).second) {
    if (group != constraintExecutionEpochGroups.end()) {
      group->second.group.kind = "invalid_dependency";
    }
  }
}

void IDAInstance::registerConstraintExecutionEpochVariable(
    uint64_t domainId, uint64_t epochId, uint64_t executionGroupId,
    Variable variable, const char *owner, const char *name) {
  constraintExecutionEpochVariables.push_back(
      {domainId, epochId, executionGroupId, variable,
       owner ? owner : "unknown", name ? name : ""});
}

void IDAInstance::registerConstraintExecutionEpochEquation(
    uint64_t domainId, uint64_t epochId, uint64_t executionGroupId,
    Equation equation, const char *owner) {
  constraintExecutionEpochEquations.push_back(
      {domainId, epochId, executionGroupId, equation,
       owner ? owner : "unknown", "unknown", 0, ""});
}

void IDAInstance::registerConstraintExecutionEpochEquationMetadata(
    uint64_t domainId, uint64_t epochId, Equation equation,
    const char *role, uint64_t order, const char *matchedVariableName) {
  auto descriptor = std::find_if(
      constraintExecutionEpochEquations.begin(),
      constraintExecutionEpochEquations.end(),
      [&](const ConstraintExecutionEpochEquationDescriptor &candidate) {
        return candidate.domainId == domainId &&
               candidate.epochId == epochId &&
               candidate.equation == equation;
      });
  if (descriptor == constraintExecutionEpochEquations.end() ||
      descriptor->role != "unknown") {
    return;
  }
  descriptor->role = role ? role : "unknown";
  descriptor->order = order;
  descriptor->matchedVariableName =
      matchedVariableName ? matchedVariableName : "";
}

bool IDAInstance::validateConstraintStateSetRegistrations() {
  // 中文：验证 legacy state sets 或 Stage 7D execution epochs（二者不可混用），
  // 确保每套配置 owner 唯一、维数一致且 transition 引用完整。
  // English: Validate either legacy state sets or Stage 7D execution epochs
  // (never both), ensuring unique owners, equal dimensions, and complete
  // transition references for every configuration.
  constraintStateSetRegistrationsCertified = false;
  activeConstraintStateSets.clear();
  constraintExecutionEpochResidualCertificates.clear();

  // 中文：新 epoch registry 与 legacy 单-component state-set registry 使用
  // 两套互斥验证路径，防止同一 handle 同时被两种切换协议认领。
  // English: The new epoch registry and legacy single-component state-set
  // registry use mutually exclusive validation paths, preventing one handle
  // from being claimed by both switching protocols.
  if (!constraintExecutionEpochs.empty()) {
    if (!constraintStateSets.empty() || !constraintStateSetVariables.empty() ||
        !constraintStateSetEquations.empty()) {
      std::cerr << "stage7d_invalid_execution_epoch_registration "
                   "reason=mixed_legacy_state_set_registry"
                << std::endl;
      return false;
    }

    struct EpochCounts {
      uint64_t outerVariables{0};
      uint64_t localVariables{0};
      uint64_t outerEquations{0};
      uint64_t localEquations{0};
    };
    using EpochKey = std::pair<uint64_t, uint64_t>;
    using GroupKey = std::tuple<uint64_t, uint64_t, uint64_t>;
    std::map<EpochKey, EpochCounts> counts;
    std::map<GroupKey, EpochCounts> groupCounts;
    std::map<uint64_t, uint64_t> outerDimensions;
    std::set<std::tuple<uint64_t, uint64_t, Variable>> variableOwners;
    std::set<std::tuple<uint64_t, uint64_t, Equation>> equationOwners;
    std::set<uint64_t> domains;

    for (const auto &[key, epoch] : constraintExecutionEpochs) {
      if (epoch.domainId != key.first || epoch.epochId != key.second ||
          epoch.canonicalKey == "invalid_duplicate" ||
          epoch.canonicalKey == "invalid_transition") {
        std::cerr << "stage7d_invalid_execution_epoch_registration domain="
                  << key.first << " epoch=" << key.second
                  << " reason=invalid_epoch_descriptor" << std::endl;
        return false;
      }
      counts.emplace(key, EpochCounts{});
      constraintExecutionEpochResidualCertificates.emplace(
          key, ConstraintResidualRoleCounts{});
      domains.insert(epoch.domainId);
      if (epoch.active &&
          !activeConstraintStateSets
               .emplace(epoch.domainId, epoch.epochId)
               .second) {
        std::cerr << "stage7d_invalid_execution_epoch_registration domain="
                  << epoch.domainId << " reason=multiple_active_epochs"
                  << std::endl;
        return false;
      }
      for (uint64_t target : epoch.transitions) {
        if (constraintExecutionEpochs.find({epoch.domainId, target}) ==
            constraintExecutionEpochs.end()) {
          std::cerr << "stage7d_invalid_execution_epoch_registration domain="
                    << epoch.domainId << " epoch=" << epoch.epochId
                    << " reason=transition_target_missing" << std::endl;
          return false;
        }
      }
    }
    if (activeConstraintStateSets.size() != domains.size()) {
      std::cerr << "stage7d_invalid_execution_epoch_registration "
                   "reason=missing_active_epoch"
                << std::endl;
      return false;
    }

    for (const auto &[key, descriptor] : constraintExecutionEpochGroups) {
      const SolverExecutionGroupDescriptor &group = descriptor.group;
      if (constraintExecutionEpochs.find(
              {descriptor.domainId, descriptor.epochId}) ==
              constraintExecutionEpochs.end() ||
          group.groupId != std::get<2>(key) ||
          group.kind != "constraint" ||
          (group.mode != "exact_causalized" &&
           group.mode != "implicit_closure") ||
          group.outerEquationScalars != group.outerVariableScalars ||
          group.localEquationScalars != group.localVariableScalars ||
          group.semanticComponentIds.empty()) {
        std::cerr << "stage7d_invalid_execution_epoch_registration domain="
                  << descriptor.domainId << " epoch=" << descriptor.epochId
                  << " group=" << group.groupId
                  << " reason=invalid_group_certificate" << std::endl;
        return false;
      }
      for (uint64_t dependency : group.dependencies) {
        auto dependencyIt = constraintExecutionEpochGroups.find(
            {descriptor.domainId, descriptor.epochId, dependency});
        if (dependencyIt == constraintExecutionEpochGroups.end() ||
            dependencyIt->second.group.topologicalOrder >=
                group.topologicalOrder) {
          std::cerr
              << "stage7d_invalid_execution_epoch_registration domain="
              << descriptor.domainId << " epoch=" << descriptor.epochId
              << " group=" << group.groupId
              << " reason=invalid_group_dependency" << std::endl;
          return false;
        }
      }
      groupCounts.emplace(key, EpochCounts{});
    }

    for (const ConstraintExecutionEpochVariableDescriptor &descriptor :
         constraintExecutionEpochVariables) {
      EpochKey epochKey{descriptor.domainId, descriptor.epochId};
      GroupKey groupKey{descriptor.domainId, descriptor.epochId,
                        descriptor.executionGroupId};
      if (counts.find(epochKey) == counts.end() ||
          groupCounts.find(groupKey) == groupCounts.end() ||
          descriptor.variable >= getNumOfArrayVariables() ||
          (descriptor.owner != "outer" && descriptor.owner != "local") ||
          !variableOwners
               .emplace(descriptor.domainId, descriptor.epochId,
                        descriptor.variable)
               .second) {
        std::cerr << "stage7d_invalid_execution_epoch_registration domain="
                  << descriptor.domainId << " epoch=" << descriptor.epochId
                  << " reason=invalid_or_duplicate_variable_owner"
                  << std::endl;
        return false;
      }
      uint64_t scalars = getVariableFlatSize(descriptor.variable);
      if (descriptor.owner == "outer") {
        if (getVariableKind(descriptor.variable) != VariableKind::STATE) {
          std::cerr
              << "stage7d_invalid_execution_epoch_registration domain="
              << descriptor.domainId << " epoch=" << descriptor.epochId
              << " reason=outer_variable_without_state_pair" << std::endl;
          return false;
        }
        counts[epochKey].outerVariables += scalars;
        groupCounts[groupKey].outerVariables += scalars;
      } else {
        counts[epochKey].localVariables += scalars;
        groupCounts[groupKey].localVariables += scalars;
      }
    }

    for (const ConstraintExecutionEpochEquationDescriptor &descriptor :
         constraintExecutionEpochEquations) {
      EpochKey epochKey{descriptor.domainId, descriptor.epochId};
      GroupKey groupKey{descriptor.domainId, descriptor.epochId,
                        descriptor.executionGroupId};
      if (counts.find(epochKey) == counts.end() ||
          groupCounts.find(groupKey) == groupCounts.end() ||
          descriptor.equation >= getNumOfVectorizedEquations() ||
          (descriptor.owner != "outer" && descriptor.owner != "local") ||
          !equationOwners
               .emplace(descriptor.domainId, descriptor.epochId,
                        descriptor.equation)
               .second) {
        std::cerr << "stage7d_invalid_execution_epoch_registration domain="
                  << descriptor.domainId << " epoch=" << descriptor.epochId
                  << " reason=invalid_or_duplicate_equation_owner"
                  << std::endl;
        return false;
      }
      if ((descriptor.role != "position" &&
           descriptor.role != "tangent" &&
           descriptor.role != "highest" &&
           descriptor.role != "auxiliary_support") ||
          descriptor.matchedVariableName.empty()) {
        std::cerr << "stage7d_invalid_execution_epoch_registration domain="
                  << descriptor.domainId << " epoch=" << descriptor.epochId
                  << " equation=" << descriptor.equation
                  << " reason=incomplete_equation_metadata" << std::endl;
        return false;
      }
      uint64_t scalars = getEquationFlatSize(descriptor.equation);
      ConstraintResidualRoleCounts &residualCounts =
          constraintExecutionEpochResidualCertificates.at(epochKey);
      if (descriptor.role == "position") {
        residualCounts.position += scalars;
      } else if (descriptor.role == "tangent") {
        residualCounts.tangent += scalars;
      } else if (descriptor.role == "highest") {
        residualCounts.highest += scalars;
      } else {
        assert(descriptor.role == "auxiliary_support");
        residualCounts.support += scalars;
      }
      if (descriptor.owner == "outer") {
        counts[epochKey].outerEquations += scalars;
        groupCounts[groupKey].outerEquations += scalars;
      } else {
        counts[epochKey].localEquations += scalars;
        groupCounts[groupKey].localEquations += scalars;
      }
    }

    for (const auto &[key, groupCount] : groupCounts) {
      const SolverExecutionGroupDescriptor &group =
          constraintExecutionEpochGroups.at(key).group;
      if (groupCount.outerVariables != group.outerVariableScalars ||
          groupCount.outerEquations != group.outerEquationScalars ||
          groupCount.localVariables != group.localVariableScalars ||
          groupCount.localEquations != group.localEquationScalars) {
        std::cerr << "stage7d_invalid_execution_epoch_registration domain="
                  << std::get<0>(key) << " epoch=" << std::get<1>(key)
                  << " group=" << std::get<2>(key)
                  << " reason=group_runtime_certificate_mismatch"
                  << std::endl;
        return false;
      }
    }
    for (const auto &[key, epochCount] : counts) {
      if (epochCount.outerVariables != epochCount.outerEquations ||
          epochCount.localVariables != epochCount.localEquations) {
        std::cerr << "stage7d_invalid_execution_epoch_registration domain="
                  << key.first << " epoch=" << key.second
                  << " reason=epoch_runtime_square_certificate_failed"
                  << std::endl;
        return false;
      }
      auto [it, inserted] =
          outerDimensions.emplace(key.first, epochCount.outerVariables);
      if (!inserted && it->second != epochCount.outerVariables) {
        std::cerr << "stage7d_invalid_execution_epoch_registration domain="
                  << key.first << " epoch=" << key.second
                  << " reason=unequal_outer_dimensions" << std::endl;
        return false;
      }
    }

    constraintStateSetRegistrationsCertified = true;
    if (isStage6GRuntimeProbeEnabled()) {
      std::cerr << "[stage6g-runtime-probe] stage7d_runtime_contract domains="
                << domains.size() << " epochs=" << counts.size()
                << " groups=" << groupCounts.size()
                << " residual_certificates="
                << constraintExecutionEpochResidualCertificates.size()
                << " registration_certified=1" << std::endl;
    }
    return true;
  }

  if (constraintStateSets.empty()) {
    if (!constraintStateSetVariables.empty() ||
        !constraintStateSetEquations.empty()) {
      std::cerr << "stage6gd_invalid_state_set_registration "
                   "reason=descriptor_without_state_set"
                << std::endl;
      return false;
    }
    constraintStateSetRegistrationsCertified = true;
    return true;
  }

  struct StateSetCounts {
    uint64_t outerVariables{0};
    uint64_t localVariables{0};
    uint64_t outerEquations{0};
    uint64_t localEquations{0};
  };

  using StateSetKey = std::pair<uint64_t, uint64_t>;
  std::map<StateSetKey, StateSetCounts> counts;
  std::map<uint64_t, uint64_t> expectedOuterDimensions;
  std::set<std::tuple<uint64_t, uint64_t, Variable>> variableOwners;
  std::set<std::tuple<uint64_t, uint64_t, Equation>> equationOwners;
  std::set<uint64_t> registeredComponents;
  std::map<uint64_t, uint64_t> semanticToExecutionGroup;
  for (const auto &[groupId, group] : solverExecutionGroups) {
    if (group.kind != "constraint") {
      continue;
    }
    for (uint64_t componentId : group.semanticComponentIds) {
      if (!semanticToExecutionGroup.emplace(componentId, groupId).second) {
        std::cerr << "stage6gd_invalid_state_set_registration component="
                  << componentId
                  << " reason=duplicate_semantic_execution_owner"
                  << std::endl;
        return false;
      }
    }
  }

  for (const ConstraintStateSetDescriptor &stateSet : constraintStateSets) {
    StateSetKey key{stateSet.componentId, stateSet.stateSetId};
    if (!counts.emplace(key, StateSetCounts{}).second) {
      std::cerr << "stage6gd_invalid_state_set_registration component="
                << stateSet.componentId << " state_set="
                << stateSet.stateSetId << " reason=duplicate_state_set"
                << std::endl;
      return false;
    }
    auto executionGroup = semanticToExecutionGroup.find(stateSet.componentId);
    if (constraintComponents.find(stateSet.componentId) ==
            constraintComponents.end() ||
        executionGroup == semanticToExecutionGroup.end() ||
        executableConstraintComponents.find(executionGroup->second) ==
            executableConstraintComponents.end()) {
      std::cerr << "stage6gd_invalid_state_set_registration component="
                << stateSet.componentId
                << " reason=unregistered_execution_component" << std::endl;
      return false;
    }
    registeredComponents.insert(stateSet.componentId);
    if (stateSet.active &&
        !activeConstraintStateSets
             .emplace(stateSet.componentId, stateSet.stateSetId)
             .second) {
      std::cerr << "stage6gd_invalid_state_set_registration component="
                << stateSet.componentId
                << " reason=multiple_active_state_sets" << std::endl;
      return false;
    }
  }

  if (activeConstraintStateSets.size() != registeredComponents.size()) {
    std::cerr << "stage6gd_invalid_state_set_registration "
                 "reason=missing_active_state_set"
              << std::endl;
    return false;
  }

  for (const ConstraintStateSetVariableDescriptor &descriptor :
       constraintStateSetVariables) {
    StateSetKey key{descriptor.componentId, descriptor.stateSetId};
    auto stateSet = counts.find(key);
    if (stateSet == counts.end() ||
        descriptor.variable >= getNumOfArrayVariables() ||
        (descriptor.owner != "outer" && descriptor.owner != "local") ||
        !variableOwners
             .emplace(descriptor.componentId, descriptor.stateSetId,
                      descriptor.variable)
             .second) {
      std::cerr << "stage6gd_invalid_state_set_registration component="
                << descriptor.componentId << " state_set="
                << descriptor.stateSetId
                << " reason=invalid_or_duplicate_variable_owner"
                << std::endl;
      return false;
    }
    uint64_t scalars = getVariableFlatSize(descriptor.variable);
    if (descriptor.owner == "outer") {
      if (getVariableKind(descriptor.variable) != VariableKind::STATE) {
        std::cerr << "stage6gd_invalid_state_set_registration component="
                  << descriptor.componentId << " state_set="
                  << descriptor.stateSetId
                  << " reason=outer_variable_without_state_derivative_pair"
                  << std::endl;
        return false;
      }
      stateSet->second.outerVariables += scalars;
    } else {
      stateSet->second.localVariables += scalars;
    }
  }

  for (const ConstraintStateSetEquationDescriptor &descriptor :
       constraintStateSetEquations) {
    StateSetKey key{descriptor.componentId, descriptor.stateSetId};
    auto stateSet = counts.find(key);
    if (stateSet == counts.end() ||
        descriptor.equation >= getNumOfVectorizedEquations() ||
        (descriptor.owner != "outer" && descriptor.owner != "local") ||
        !equationOwners
             .emplace(descriptor.componentId, descriptor.stateSetId,
                      descriptor.equation)
             .second) {
      std::cerr << "stage6gd_invalid_state_set_registration component="
                << descriptor.componentId << " state_set="
                << descriptor.stateSetId
                << " reason=invalid_or_duplicate_equation_owner"
                << std::endl;
      return false;
    }
    uint64_t scalars = getEquationFlatSize(descriptor.equation);
    if (descriptor.owner == "outer") {
      stateSet->second.outerEquations += scalars;
    } else {
      stateSet->second.localEquations += scalars;
    }
  }

  for (const auto &[key, stateSetCounts] : counts) {
    if (stateSetCounts.outerVariables != stateSetCounts.outerEquations ||
        stateSetCounts.localVariables != stateSetCounts.localEquations) {
      std::cerr << "stage6gd_invalid_state_set_registration component="
                << key.first << " state_set=" << key.second
                << " reason=runtime_square_certificate_failed"
                << " outer_variables=" << stateSetCounts.outerVariables
                << " outer_equations=" << stateSetCounts.outerEquations
                << " local_variables=" << stateSetCounts.localVariables
                << " local_equations=" << stateSetCounts.localEquations
                << std::endl;
      return false;
    }
    auto [expected, inserted] = expectedOuterDimensions.emplace(
        key.first, stateSetCounts.outerVariables);
    if (!inserted && expected->second != stateSetCounts.outerVariables) {
      std::cerr << "stage6gd_invalid_state_set_registration component="
                << key.first << " state_set=" << key.second
                << " reason=unequal_outer_dimensions" << std::endl;
      return false;
    }
  }

  constraintStateSetRegistrationsCertified = true;
  if (isStage6GRuntimeProbeEnabled()) {
    std::cerr << "[stage6g-runtime-probe] "
                 "stage6gd_runtime_contract components="
              << registeredComponents.size() << " state_sets=" << counts.size()
              << " active_state_sets=" << activeConstraintStateSets.size()
              << " registration_certified=1" << std::endl;
  }
  return true;
}

bool IDAInstance::isLocalVariable(Variable variable) const {
  return variable < localConstraintVariables.size() &&
         localConstraintVariables[variable];
}

bool IDAInstance::isLocalEquation(Equation equation) const {
  return equation < localConstraintEquations.size() &&
         localConstraintEquations[equation];
}

bool IDAInstance::buildConstraintComponentExecutions() {
  // 中文：每次执行/epoch 重建时只选择一次；普通模型不在 residual/Jacobian/health 回调内反复探测生成核。
  // Select once per execution/epoch rebuild. Ordinary models do not probe for
  // generated kernels inside their residual/Jacobian/health callbacks.
  constraintSolveEntry = c2Kernels.empty()
      ? &IDAInstance::solveConstraintComponentsBody<false>
      : &IDAInstance::solveConstraintComponentsBody<true>;
  // 中文：根据当前 active state set/epoch 重建 outer/local descriptor 布局，按
  // 编译期拓扑序创建每个 local KINSOL；这里不重新 Matching 或猜测 ownership。
  // English: Rebuild outer/local descriptor layouts for the active state
  // set/epoch and create each local KINSOL in compile-time topological order.
  // This stage never reruns Matching or infers ownership.
  localConstraintVariables.assign(getNumOfArrayVariables(), false);
  localConstraintEquations.assign(getNumOfVectorizedEquations(), false);
  // 中文：solver 销毁前保留 retired execution 的统计归属；按 solver_id 保存累计快照，不能把它当作可相加的样本。
  // Preserve attribution for retired executions before their solvers disappear.
  // These are cumulative snapshots keyed by solver_id, not additive samples.
  if (marco::runtime::simulation::getOptions().profiling)
    printConstraintExecutionStatistics("[ida-local-retired-statistics]");
  constraintComponentExecutions.clear();

  for (uint64_t groupId : activeEpochRuntimeExecutionGroupIds) {
    solverExecutionGroups.erase(groupId);
    executableConstraintComponents.erase(groupId);
  }
  activeEpochRuntimeExecutionGroupIds.clear();
  epochRuntimeExecutionGroupIds.clear();

  // 中文：每次 active epoch 改变都用临时 runtime group IDs 重建当前布局；
  // 编译期 domain/epoch/group IDs 本身保持稳定，便于回滚与 probe。
  // English: Each active-epoch change rebuilds the current layout with
  // temporary runtime group IDs. Compile-time domain/epoch/group IDs remain
  // stable for rollback and diagnostics.
  std::vector<ConstraintVariableExecutionDescriptor> epochVariables;
  std::vector<ConstraintEquationExecutionDescriptor> epochEquations;
  if (!constraintExecutionEpochs.empty()) {
    uint64_t nextRuntimeGroupId = 0;
    if (!solverExecutionGroups.empty()) {
      nextRuntimeGroupId = solverExecutionGroups.rbegin()->first + 1;
    }
    for (const auto &[key, descriptor] : constraintExecutionEpochGroups) {
      (void)descriptor;
      epochRuntimeExecutionGroupIds.emplace(key, nextRuntimeGroupId++);
    }
    for (const auto &[domainId, activeEpochId] :
         activeConstraintStateSets) {
      for (const auto &[key, descriptor] : constraintExecutionEpochGroups) {
        if (descriptor.domainId != domainId ||
            descriptor.epochId != activeEpochId) {
          continue;
        }
        uint64_t runtimeGroupId = epochRuntimeExecutionGroupIds.at(key);
        SolverExecutionGroupDescriptor group = descriptor.group;
        group.groupId = runtimeGroupId;
        std::set<uint64_t> remappedDependencies;
        for (uint64_t dependency : group.dependencies) {
          auto remapped = epochRuntimeExecutionGroupIds.find(
              {domainId, activeEpochId, dependency});
          if (remapped == epochRuntimeExecutionGroupIds.end()) {
            std::cerr << "stage7d_invalid_execution_epoch_registration domain="
                      << domainId << " epoch=" << activeEpochId
                      << " reason=active_dependency_mapping_missing"
                      << std::endl;
            return false;
          }
          remappedDependencies.insert(remapped->second);
        }
        group.dependencies = std::move(remappedDependencies);
        solverExecutionGroups.emplace(runtimeGroupId, std::move(group));
        executableConstraintComponents.insert(runtimeGroupId);
        activeEpochRuntimeExecutionGroupIds.insert(runtimeGroupId);
      }
    }
    // A handle may be shared by alternative epochs. Mark the complete inactive
    // registry first, then unmark the active set; registration order must not
    // let a standby entry hide an already selected handle.
    // 中文：候选可以共享handle；先标全部候选，再标活动集合，禁止standby覆盖活动身份。
    for (const auto &descriptor : constraintExecutionEpochVariables)
      localConstraintVariables[descriptor.variable] = true;
    for (const auto &descriptor : constraintExecutionEpochEquations)
      localConstraintEquations[descriptor.equation] = true;
    for (const ConstraintExecutionEpochVariableDescriptor &descriptor :
         constraintExecutionEpochVariables) {
      auto active = activeConstraintStateSets.find(descriptor.domainId);
      auto runtimeGroup = epochRuntimeExecutionGroupIds.find(
          {descriptor.domainId, descriptor.epochId,
           descriptor.executionGroupId});
      if (active != activeConstraintStateSets.end() &&
          active->second == descriptor.epochId &&
          runtimeGroup != epochRuntimeExecutionGroupIds.end()) {
        epochVariables.push_back({runtimeGroup->second, descriptor.variable,
                                  descriptor.owner});
        localConstraintVariables[descriptor.variable] = false;
      }
    }
    for (const ConstraintExecutionEpochEquationDescriptor &descriptor :
         constraintExecutionEpochEquations) {
      auto active = activeConstraintStateSets.find(descriptor.domainId);
      auto runtimeGroup = epochRuntimeExecutionGroupIds.find(
          {descriptor.domainId, descriptor.epochId,
           descriptor.executionGroupId});
      if (active != activeConstraintStateSets.end() &&
          active->second == descriptor.epochId &&
          runtimeGroup != epochRuntimeExecutionGroupIds.end()) {
        epochEquations.push_back({runtimeGroup->second, descriptor.equation,
                                  descriptor.owner});
        localConstraintEquations[descriptor.equation] = false;
      }
    }
  }

  if (executableConstraintComponents.empty()) {
    return true;
  }

  std::map<uint64_t, uint64_t> semanticToExecutionGroup;
  for (const auto &[groupId, group] : solverExecutionGroups) {
    if (group.groupId != groupId || group.kind == "invalid_duplicate" ||
        group.kind == "invalid_duplicate_member" ||
        group.kind == "invalid_dependency" ||
        (group.kind != "constraint" && group.kind != "helper" &&
         group.kind != "ida") ||
        (group.mode != "exact_causalized" &&
         group.mode != "implicit_closure") ||
        group.outerEquationScalars != group.outerVariableScalars ||
        group.localEquationScalars != group.localVariableScalars) {
      std::cerr << "stage7c_invalid_execution_group group=" << groupId
                << " reason=invalid_group_certificate" << std::endl;
      return false;
    }
    for (uint64_t dependency : group.dependencies) {
      auto dependencyIt = solverExecutionGroups.find(dependency);
      if (dependencyIt == solverExecutionGroups.end() ||
          dependencyIt->second.topologicalOrder >= group.topologicalOrder) {
        std::cerr << "stage7c_invalid_execution_group group=" << groupId
                  << " dependency=" << dependency
                  << " reason=invalid_topological_dependency" << std::endl;
        return false;
      }
    }
    for (uint64_t componentId : group.semanticComponentIds) {
      auto [it, inserted] =
          semanticToExecutionGroup.emplace(componentId, groupId);
      if (!inserted && it->second != groupId) {
        std::cerr << "stage7c_invalid_execution_group component="
                  << componentId << " reason=duplicate_semantic_owner"
                  << std::endl;
        return false;
      }
    }
  }
  for (uint64_t groupId : executableConstraintComponents) {
    auto group = solverExecutionGroups.find(groupId);
    if (group == solverExecutionGroups.end() ||
        group->second.kind != "constraint" ||
        group->second.semanticComponentIds.empty()) {
      std::cerr << "stage7c_invalid_execution_group group=" << groupId
                << " reason=enabled_group_not_constraint" << std::endl;
      return false;
    }
  }

  // 中文：将普通 execution descriptors、active legacy state set 和 active
  // epoch descriptors 汇成一个无重叠 active owner 视图。
  // English: Merge ordinary execution descriptors, the active legacy state
  // set, and active epoch descriptors into one non-overlapping active-owner
  // view.
  std::vector<ConstraintVariableExecutionDescriptor> activeVariables;
  std::vector<ConstraintEquationExecutionDescriptor> activeEquations;
  activeVariables.insert(activeVariables.end(), epochVariables.begin(),
                         epochVariables.end());
  activeEquations.insert(activeEquations.end(), epochEquations.begin(),
                         epochEquations.end());
  std::map<uint64_t, uint64_t> activeStateSets;
  std::set<uint64_t> stateSetExecutionGroups;
  if (!constraintStateSets.empty()) {
    if (activeConstraintStateSets.empty()) {
      for (const ConstraintStateSetDescriptor &stateSet : constraintStateSets) {
        if (!stateSet.active) {
          continue;
        }
        if (!activeConstraintStateSets
                 .emplace(stateSet.componentId, stateSet.stateSetId)
                 .second) {
          std::cerr << "stage6gc_invalid_state_set_registry component="
                    << stateSet.componentId
                    << " reason=multiple_active_state_sets" << std::endl;
          return false;
        }
      }
    }
    activeStateSets = activeConstraintStateSets;
    for (const auto &[componentId, stateSetId] : activeStateSets) {
      (void)stateSetId;
      auto group = semanticToExecutionGroup.find(componentId);
      if (group == semanticToExecutionGroup.end() ||
          !stateSetExecutionGroups.insert(group->second).second ||
          solverExecutionGroups[group->second].semanticComponentIds.size() !=
              1) {
        std::cerr << "stage7c_state_set_execution_group_deferred component="
                  << componentId
                  << " reason=state_set_requires_independent_execution_group"
                  << std::endl;
        return false;
      }
    }
  }

  for (const ConstraintVariableExecutionDescriptor &descriptor :
       constraintVariableExecutions) {
    if (stateSetExecutionGroups.find(descriptor.executionGroupId) ==
        stateSetExecutionGroups.end()) {
      activeVariables.push_back(descriptor);
    }
  }
  for (const ConstraintEquationExecutionDescriptor &descriptor :
       constraintEquationExecutions) {
    if (stateSetExecutionGroups.find(descriptor.executionGroupId) ==
        stateSetExecutionGroups.end()) {
      activeEquations.push_back(descriptor);
    }
  }

  if (!constraintStateSets.empty()) {
    for (const ConstraintStateSetVariableDescriptor &descriptor :
         constraintStateSetVariables) {
      if (descriptor.variable >= getNumOfArrayVariables() ||
          (descriptor.owner != "outer" && descriptor.owner != "local")) {
        std::cerr << "stage6gc_invalid_state_set_variable component="
                  << descriptor.componentId << " state_set="
                  << descriptor.stateSetId << std::endl;
        return false;
      }
      // 中文：各状态集的专属句柄只在所属集合激活期间有效。
      // Every state-set-specific handle is excluded until its set is active.
      localConstraintVariables[descriptor.variable] = true;
      auto active = activeStateSets.find(descriptor.componentId);
      if (active != activeStateSets.end() &&
          active->second == descriptor.stateSetId) {
        activeVariables.push_back(
            {semanticToExecutionGroup[descriptor.componentId],
             descriptor.variable, descriptor.owner});
        localConstraintVariables[descriptor.variable] = false;
      }
    }
    for (const ConstraintStateSetEquationDescriptor &descriptor :
         constraintStateSetEquations) {
      if (descriptor.equation >= getNumOfVectorizedEquations() ||
          (descriptor.owner != "outer" && descriptor.owner != "local")) {
        std::cerr << "stage6gc_invalid_state_set_equation component="
                  << descriptor.componentId << " state_set="
                  << descriptor.stateSetId << std::endl;
        return false;
      }
      localConstraintEquations[descriptor.equation] = true;
      auto active = activeStateSets.find(descriptor.componentId);
      if (active != activeStateSets.end() &&
          active->second == descriptor.stateSetId) {
        activeEquations.push_back({semanticToExecutionGroup[descriptor.componentId],
                                   descriptor.equation, descriptor.owner});
        localConstraintEquations[descriptor.equation] = false;
      }
    }
  }

  for (const ConstraintVariableExecutionDescriptor &descriptor :
       activeVariables) {
    if (executableConstraintComponents.find(descriptor.executionGroupId) ==
            executableConstraintComponents.end() ||
        descriptor.variable >= getNumOfArrayVariables() ||
        (descriptor.owner != "outer" && descriptor.owner != "local")) {
      std::cerr << "stage6gb_component_requires_c3 execution_group="
                << descriptor.executionGroupId
                << " reason=invalid_runtime_variable_owner" << std::endl;
      return false;
    }
    if (descriptor.owner == "local") {
      if (localConstraintVariables[descriptor.variable]) {
        std::cerr << "stage6gb_component_requires_c3 execution_group="
                  << descriptor.executionGroupId
                  << " reason=duplicate_runtime_variable_owner"
                  << std::endl;
        return false;
      }
      localConstraintVariables[descriptor.variable] = true;
    }
  }

  for (const ConstraintEquationExecutionDescriptor &descriptor :
       activeEquations) {
    if (executableConstraintComponents.find(descriptor.executionGroupId) ==
            executableConstraintComponents.end() ||
        descriptor.equation >= getNumOfVectorizedEquations() ||
        (descriptor.owner != "outer" && descriptor.owner != "local")) {
      std::cerr << "stage6gb_component_requires_c3 execution_group="
                << descriptor.executionGroupId
                << " reason=invalid_runtime_equation_owner" << std::endl;
      return false;
    }
    if (descriptor.owner == "local") {
      if (localConstraintEquations[descriptor.equation]) {
        std::cerr << "stage6gb_component_requires_c3 execution_group="
                  << descriptor.executionGroupId
                  << " reason=duplicate_runtime_equation_owner"
                  << std::endl;
        return false;
      }
      localConstraintEquations[descriptor.equation] = true;
    }
  }

  // 中文：local solvers 必须按编译期 DAG 拓扑序构造和运行；稳定 group ID 是
  // 同序时的决胜键，保证可重复布局。
  // English: Local solvers are constructed and run in compile-time DAG order;
  // stable group ID breaks ties for reproducible layouts.
  std::vector<uint64_t> orderedExecutionGroups(
      executableConstraintComponents.begin(),
      executableConstraintComponents.end());
  std::sort(orderedExecutionGroups.begin(), orderedExecutionGroups.end(),
            [&](uint64_t left, uint64_t right) {
              const auto &leftGroup = solverExecutionGroups.at(left);
              const auto &rightGroup = solverExecutionGroups.at(right);
              return std::tie(leftGroup.topologicalOrder, left) <
                     std::tie(rightGroup.topologicalOrder, right);
            });

  for (uint64_t executionGroupId : orderedExecutionGroups) {
    const SolverExecutionGroupDescriptor &groupDescriptor =
        solverExecutionGroups.at(executionGroupId);
    auto execution = std::make_unique<ConstraintComponentExecutionRuntime>();
    execution->executionGroupId = executionGroupId;
    execution->createdBasisEpoch = basisEpoch;
    execution->semanticComponentIds =
        groupDescriptor.semanticComponentIds;
    // 中文：持久图还包含 helper schedule 和 promoted-IDA dependencies；这些
    // 灵敏度已由生成的 residual/Jacobian callbacks 传播，runtime C2 DAG 只
    // 保留 constraint-to-constraint 边。
    // English: The persistent graph also carries helper scheduling and
    // promoted-IDA dependencies. Generated residual/Jacobian callbacks already
    // propagate those sensitivities, so only constraint-to-constraint edges
    // belong to the runtime C2 DAG.
    for (uint64_t dependencyId : groupDescriptor.dependencies) {
      auto dependency = solverExecutionGroups.find(dependencyId);
      assert(dependency != solverExecutionGroups.end() &&
             "registration validation missed an execution dependency");
      if (dependency->second.kind == "constraint") {
        execution->dependencies.push_back(dependencyId);
      }
    }
    execution->topologicalOrder = groupDescriptor.topologicalOrder;
    auto epochGroup = std::find_if(
        epochRuntimeExecutionGroupIds.begin(),
        epochRuntimeExecutionGroupIds.end(),
        [&](const auto &entry) { return entry.second == executionGroupId; });
    if (epochGroup != epochRuntimeExecutionGroupIds.end()) {
      execution->switchScope = ConstraintSwitchScope{
          ConstraintSwitchScopeKind::ExecutionDomain,
          std::get<0>(epochGroup->first)};
      execution->stateSetId = std::get<1>(epochGroup->first);
      auto epoch = constraintExecutionEpochs.find(
          {execution->switchScope->id, execution->stateSetId});
      if (epoch == constraintExecutionEpochs.end()) {
        std::cerr << "stage7d_invalid_execution_epoch_binding group="
                  << executionGroupId << std::endl;
        return false;
      }
      execution->hasSwitchCandidate = !epoch->second.transitions.empty();
    } else if (groupDescriptor.semanticComponentIds.size() == 1) {
      uint64_t semanticComponent = *groupDescriptor.semanticComponentIds.begin();
      if (auto active = activeStateSets.find(semanticComponent);
          active != activeStateSets.end()) {
        execution->switchScope = ConstraintSwitchScope{
            ConstraintSwitchScopeKind::SemanticComponent,
            semanticComponent};
        execution->stateSetId = active->second;
        execution->hasSwitchCandidate =
            std::any_of(constraintStateSets.begin(), constraintStateSets.end(),
                        [&](const auto &candidate) {
                          return candidate.componentId == semanticComponent &&
                                 candidate.stateSetId != execution->stateSetId;
                        });
      }
    }
    execution->solver.reset(
        new kinsol::KINSOLInstance(kinsol::KINSOLInstance::Embedded{}));
    execution->solver->setFunctionNormTolerance(
        getOptions().c2FunctionNormTolerance);
    execution->solver->setScaledStepTolerance(
        getOptions().c2ScaledStepTolerance);
    execution->solver->setLineSearchEnabled(true);
    execution->solver->setQuietErrors(true);

    for (const ConstraintVariableExecutionDescriptor &descriptor :
         activeVariables) {
      if (descriptor.executionGroupId == executionGroupId &&
          descriptor.owner == "local") {
        execution->globalVariables.push_back(descriptor.variable);
      }
    }
    for (const ConstraintEquationExecutionDescriptor &descriptor :
         activeEquations) {
      if (descriptor.executionGroupId == executionGroupId &&
          descriptor.owner == "local") {
        execution->globalEquations.push_back(descriptor.equation);
      } else if (descriptor.executionGroupId == executionGroupId &&
                 descriptor.owner == "outer") {
        execution->outerEquations.push_back(descriptor.equation);
      }
    }
    std::sort(execution->globalVariables.begin(),
              execution->globalVariables.end());
    std::sort(execution->globalEquations.begin(),
              execution->globalEquations.end());
    std::sort(execution->outerEquations.begin(),
              execution->outerEquations.end());
    execution->globalVariables.erase(
        std::unique(execution->globalVariables.begin(),
                    execution->globalVariables.end()),
        execution->globalVariables.end());
    execution->globalEquations.erase(
        std::unique(execution->globalEquations.begin(),
                    execution->globalEquations.end()),
        execution->globalEquations.end());
    execution->outerEquations.erase(
        std::unique(execution->outerEquations.begin(),
                    execution->outerEquations.end()),
        execution->outerEquations.end());

    uint64_t outerVariableScalars = 0;
    for (const ConstraintVariableExecutionDescriptor &descriptor :
         activeVariables) {
      if (descriptor.executionGroupId == executionGroupId &&
          descriptor.owner == "outer") {
        outerVariableScalars += getVariableFlatSize(descriptor.variable);
      }
    }
    uint64_t outerEquationScalars = 0;
    for (Equation equation : execution->outerEquations) {
      outerEquationScalars += getEquationFlatSize(equation);
    }
    if (outerVariableScalars != groupDescriptor.outerVariableScalars ||
        outerEquationScalars != groupDescriptor.outerEquationScalars) {
      std::cerr << "stage7c_invalid_execution_group group="
                << executionGroupId
                << " reason=runtime_outer_certificate_mismatch"
                << " expected_variables="
                << groupDescriptor.outerVariableScalars
                << " actual_variables=" << outerVariableScalars
                << " expected_equations="
                << groupDescriptor.outerEquationScalars
                << " actual_equations=" << outerEquationScalars << std::endl;
      return false;
    }

    // 中文：为 group-local unknowns/equations 建立连续局部坐标，并把原数组
    // getter/setter 与 residual/Jacobian callbacks 直接复用到 KINSOL。
    // English: Assign contiguous local coordinates to group-local unknowns and
    // equations, reusing original-array getters/setters and existing
    // residual/Jacobian callbacks in KINSOL.
    uint64_t localVariableScalars = 0;
    for (Variable globalVariable : execution->globalVariables) {
      execution->localVariableOffsets[globalVariable] = localVariableScalars;
      const VariableDimensions &dimensions =
          variablesDimensions[globalVariable];
      std::vector<uint64_t> shape(dimensions.begin(), dimensions.end());
      uint64_t flatSize = 1;
      for (uint64_t dimension : shape) {
        flatSize *= dimension;
      }
      localVariableScalars += flatSize;
      Variable localVariable = BoundRegistration::add(*execution->solver,
          shape.size(), shape.data(),
          algebraicAndStateVariablesGetters[globalVariable],
          algebraicAndStateVariablesSetters[globalVariable]);
      if (globalVariable < variableNominalGetters.size() &&
          variableNominalGetters[globalVariable] != nullptr &&
          !execution->solver->setVariableNominalGetter(
              localVariable, variableNominalGetters[globalVariable])) {
        std::cerr << "stage7e_invalid_nominal_registration execution_group="
                  << executionGroupId << " variable=" << globalVariable
                  << std::endl;
        return false;
      }
      execution->localVariableIds[globalVariable] = localVariable;
      for (auto indices = dimensions.indicesBegin(), end = dimensions.indicesEnd();
           indices != end; ++indices) {
        std::vector<uint64_t> scalarIndices(dimensions.rank());
        for (uint64_t dimension = 0; dimension < dimensions.rank();
             ++dimension) {
          scalarIndices[dimension] = (*indices)[dimension];
        }
        execution->localScalarColumns.emplace_back(globalVariable,
                                                    std::move(scalarIndices));
      }
    }

    uint64_t localEquationScalars = 0;
    for (Equation globalEquation : execution->globalEquations) {
      execution->localEquationOffsets[globalEquation] = localEquationScalars;
      const MultidimensionalRange &range = equationRanges[globalEquation];
      std::vector<int64_t> flattenedRanges;
      for (const Range &dimension : range) {
        flattenedRanges.push_back(dimension.begin);
        flattenedRanges.push_back(dimension.end);
      }
      uint64_t flatSize = 1;
      for (const Range &dimension : range) {
        flatSize *= dimension.end - dimension.begin;
      }
      localEquationScalars += flatSize;
      Equation localEquation = execution->solver->addEquation(
          flattenedRanges.data(), range.size(), nullptr);
      execution->localEquationIds[globalEquation] = localEquation;
      std::vector<int64_t> scalarEquationIndices;
      getEquationBeginIndices(globalEquation, scalarEquationIndices);
      do {
        execution->localScalarRows.emplace_back(globalEquation,
                                                scalarEquationIndices);
      } while (advanceEquationIndices(scalarEquationIndices, range));
      if (globalEquation >= residualFunctions.size() ||
          residualFunctions[globalEquation] == nullptr) {
        std::cerr << "stage6gb_component_requires_c3 component="
                  << executionGroupId
                  << " reason=missing_local_residual_callback"
                  << std::endl;
        return false;
      }
      execution->solver->setTimedResidualFunction(
          localEquation, residualFunctions[globalEquation]);

      if (globalEquation >= variableAccesses.size() &&
          globalEquation >= variableRangeAccesses.size()) {
        std::cerr << "stage6gb_component_requires_c3 component="
                  << executionGroupId << " reason=missing_local_access_map"
                  << std::endl;
        return false;
      }
      std::set<Variable> registeredJacobians;
      auto registerJacobian = [&](Variable globalVariable,
                                  Variable localVariable) {
        if (!registeredJacobians.insert(globalVariable).second)
          return true;
        if (globalEquation >= jacobianFunctions.size() ||
            globalVariable >= jacobianFunctions[globalEquation].size() ||
            jacobianFunctions[globalEquation][globalVariable].first ==
                nullptr) {
          std::cerr << "stage6gb_component_requires_c3 component="
                    << executionGroupId
                    << " reason=missing_local_jacobian_callback equation="
                    << globalEquation << " variable=" << globalVariable
                    << std::endl;
          return false;
        }
        const JacobianFunctionDescriptor &jacobian =
            jacobianFunctions[globalEquation][globalVariable];
        execution->solver->addTimedJacobianFunction(
            localEquation, localVariable, jacobian.first,
            jacobian.second.size(),
            const_cast<uint64_t *>(jacobian.second.data()));
        return true;
      };
      if (globalEquation < variableAccesses.size()) {
        for (const auto &[globalVariable, access] : variableAccesses[globalEquation]) {
          auto local = execution->localVariableIds.find(globalVariable);
          if (local == execution->localVariableIds.end())
            continue;
          execution->solver->addVariableAccess(localEquation, local->second, access);
          if (!registerJacobian(globalVariable, local->second))
            return false;
        }
      }
      // 中文：真实登记包含映射和范围两种访问，局部闭包必须运输两者。
      // 仅改全局变量ID为同epoch局部ID，块内坐标／回调／ownership均保持。
      // Transport both registered access forms into the local closure. Only
      // global-to-local IDs change within the same epoch; block coordinates,
      // callbacks and ownership remain unchanged.
      if (globalEquation < variableRangeAccesses.size()) {
        for (const auto &[globalVariable, range] : variableRangeAccesses[globalEquation]) {
          auto local = execution->localVariableIds.find(globalVariable);
          if (local == execution->localVariableIds.end())
            continue;
          using Status = kinsol::KINSOLInstance::RangeAccessRegistration;
          auto status = execution->solver->addVariableRangeAccess(
              localEquation, local->second, range, scalarPolynomialBudget);
          if (status != Status::Registered) {
            std::cerr << (status == Status::ResourceLimit ? "resource_limit" : "invalid_input")
                      << ": constraint local range registration group=" << executionGroupId
                      << " equation=" << globalEquation
                      << " variable=" << globalVariable << std::endl;
            return false;
          }
          if (!registerJacobian(globalVariable, local->second))
            return false;
        }
      }
    }

    if (localVariableScalars != localEquationScalars) {
      std::cerr << "stage6gb_component_requires_c3 group="
                << executionGroupId
                << " reason=runtime_local_partition_not_square variables="
                << localVariableScalars
                << " equations=" << localEquationScalars << std::endl;
      return false;
    }
    if (localVariableScalars != groupDescriptor.localVariableScalars ||
        localEquationScalars != groupDescriptor.localEquationScalars) {
      std::cerr << "stage7c_invalid_execution_group group="
                << executionGroupId
                << " reason=runtime_local_certificate_mismatch"
                << " expected_variables="
                << groupDescriptor.localVariableScalars
                << " actual_variables=" << localVariableScalars
                << " expected_equations="
                << groupDescriptor.localEquationScalars
                << " actual_equations=" << localEquationScalars << std::endl;
      return false;
    }

    execution->localScalars = localVariableScalars;
    // 中文：访问来自已校验组件/epoch ownership 布局，是固定索引映射；新 epoch 构造新局部 solver。
    //       访问纯度未知的普通 KINSOL 回调不启用这条优化路线。
    // Accesses come from the validated component/epoch ownership layout and
    // are fixed index maps. A new epoch builds a new local solver. Ordinary
    // KINSOL callbacks with unknown access purity do not opt into this path.
    execution->solver->requestImmutableAccessLayout();

    for (uint64_t i = 0; i < execution->localScalarColumns.size(); ++i) {
      execution->localColumnIndices.emplace(
          execution->localScalarColumns[i], i);
    }
    const auto sourceGroup = epochGroup != epochRuntimeExecutionGroupIds.end() ?
        epochGroup->first : std::make_tuple(MARCO_C2_ORDINARY_SCOPE_V2,
            MARCO_C2_ORDINARY_SCOPE_V2,executionGroupId);
    if (!bindC2RowTransports(*execution,sourceGroup)) {
      std::cerr << "[IDA] invalid C2 row transport binding group="
                << executionGroupId << std::endl;
      return false;
    }
    auto executionAccesses = [&](uint64_t row) {
      if (execution->isTransported(row)) {
        const auto &t=execution->rowTransports[row];
        return std::vector<JacobianColumn>{execution->localScalarColumns[t.target],
                                           execution->localScalarColumns[t.representative]};
      }
      const auto &[eq,ix]=execution->localScalarRows[row];
      return computeAccessedJacobianColumns(eq,ix.data(),true);
    };
    std::vector<uint64_t> parents(2 * execution->localScalars);
    for (uint64_t i = 0; i < parents.size(); ++i) {
      parents[i] = i;
    }
    std::function<uint64_t(uint64_t)> findRoot = [&](uint64_t node) {
      if (parents[node] != node) {
        parents[node] = findRoot(parents[node]);
      }
      return parents[node];
    };
    auto unite = [&](uint64_t first, uint64_t second) {
      first = findRoot(first);
      second = findRoot(second);
      if (first != second) {
        parents[second] = first;
      }
    };

    auto &offsets = execution->externalReadOffsets;
    auto &externalReads = execution->externalReads;
    const size_t rowCount = execution->localScalarRows.size();
    uint64_t offsetBytes;
    if (rowCount >= offsets.max_size() ||
        !PreparationAccounting::multiply(rowCount + 1, sizeof(size_t), offsetBytes) ||
        !chargeRequiredPreparation(rowCount + 1, offsetBytes)) {
      std::cerr << "[IDA] required preparation resource_failure: local row read offsets\n";
      return false;
    }
    offsets.resize(rowCount + 1);
    size_t externalCount = 0;
    for (uint64_t row = 0; row < execution->localScalarRows.size(); ++row) {
      bool hasLocalAccess = false;
      for (const JacobianColumn &column : executionAccesses(row)) {
        auto localColumn = execution->localColumnIndices.find(column);
        if (localColumn == execution->localColumnIndices.end()) {
          uint64_t indexBytes;
          if (externalCount == externalReads.max_size() ||
              !PreparationAccounting::multiply(column.second.size(), sizeof(uint64_t), indexBytes) ||
              !chargeRequiredPreparation(1, sizeof(JacobianColumn)) ||
              !chargeRequiredPreparation(column.second.size(), indexBytes)) {
            std::cerr << "[IDA] required preparation resource_failure: local row external reads\n";
            return false;
          }
          ++externalCount;
          continue;
        }
        hasLocalAccess = true;
        unite(row, execution->localScalars + localColumn->second);
      }
      offsets[row + 1] = externalCount;
      if (!hasLocalAccess) {
        std::cerr << "stage6gb_component_requires_c3 component="
                  << executionGroupId
                  << " reason=local_row_without_local_jacobian_access"
                  << std::endl;
        return false;
      }
    }

    std::map<uint64_t, uint64_t> compactComponents;
    auto getCompactComponent = [&](uint64_t node) {
      uint64_t root = findRoot(node);
      auto [it, inserted] = compactComponents.try_emplace(
          root, static_cast<uint64_t>(compactComponents.size()));
      return it->second;
    };
    execution->localRowComponents.resize(execution->localScalars);
    std::map<uint64_t, uint64_t> rowsPerComponent;
    for (uint64_t row = 0; row < execution->localScalars; ++row) {
      execution->localRowComponents[row] = getCompactComponent(row);
      ++rowsPerComponent[execution->localRowComponents[row]];
    }
    std::map<uint64_t, uint64_t> columnsPerComponent;
    for (uint64_t column = 0; column < execution->localScalars; ++column) {
      uint64_t component =
          getCompactComponent(execution->localScalars + column);
      execution->localColumnComponents.emplace(
          execution->localScalarColumns[column], component);
      ++columnsPerComponent[component];
    }
    for (const auto &[localComponent, columns] : columnsPerComponent) {
      auto rows = rowsPerComponent.find(localComponent);
      if (rows == rowsPerComponent.end()) {
        std::cerr << "stage6gb_component_requires_c3 component="
                  << executionGroupId
                  << " reason=local_column_without_local_jacobian_access"
                  << std::endl;
        return false;
      }
      if (rows->second != columns) {
        std::cerr << "stage6gb_component_requires_c3 component="
                  << executionGroupId
                  << " reason=non_square_local_jacobian_component"
                  << " local_component=" << localComponent
                  << " equations=" << rows->second
                  << " variables=" << columns << std::endl;
        return false;
      }
    }

    // 中文：局部二部图连通分量界定 Schur fill；outer coupling 只在同一局部
    // 连通块上传播，避免把整个 component 扩成 dense pattern。
    // English: Local bipartite connected components bound Schur fill. Outer
    // coupling propagates only within the same local component, avoiding a
    // dense whole-component pattern.
    std::set<JacobianColumn> outerCouplingColumns;
    externalReads.reserve(externalCount);
    for (uint64_t row = 0; row < execution->localScalarRows.size(); ++row) {
      uint64_t localComponent = execution->localRowComponents[row];
      std::set<JacobianColumn> componentColumns(
          execution->componentOuterCouplingColumns[localComponent].begin(),
          execution->componentOuterCouplingColumns[localComponent].end());
      for (JacobianColumn &column : executionAccesses(row)) {
        if (execution->localColumnIndices.find(column) !=
            execution->localColumnIndices.end()) {
          continue;
        }
        componentColumns.insert(column);
        outerCouplingColumns.insert(column);
        if (externalReads.size() >= offsets[row + 1]) {
          std::cerr << "[IDA] invalid execution layout: changed local row reads\n";
          return false;
        }
        externalReads.push_back(std::move(column));
      }
      if (externalReads.size() != offsets[row + 1]) {
        std::cerr << "[IDA] invalid execution layout: incomplete local row reads\n";
        return false;
      }
      execution->componentOuterCouplingColumns[localComponent].assign(
          componentColumns.begin(), componentColumns.end());
    }
    execution->outerCouplingColumns.assign(outerCouplingColumns.begin(),
                                           outerCouplingColumns.end());

    for (Equation equation : execution->globalEquations) {
      for (const JacobianColumn &column : execution->outerCouplingColumns) {
        if (attachCouplingSeeds(*execution, equation, column.first) ==
            CouplingSeedStatus::ResourceFailure) {
          std::cerr << "[IDA] required preparation resource_failure: local seeds\n";
          return false;
        }
      }
    }
    struct ConditionEquationDescriptor {
      Equation equation;
      std::string role;
      std::string matchedVariableName;
    };
    std::vector<ConditionEquationDescriptor> conditionEquations;
    if (epochGroup != epochRuntimeExecutionGroupIds.end()) {
      uint64_t domainId = std::get<0>(epochGroup->first);
      uint64_t epochId = std::get<1>(epochGroup->first);
      uint64_t sourceGroupId = std::get<2>(epochGroup->first);
      for (const ConstraintExecutionEpochEquationDescriptor &descriptor :
           constraintExecutionEpochEquations) {
        if (descriptor.domainId == domainId &&
            descriptor.epochId == epochId &&
            descriptor.executionGroupId == sourceGroupId &&
            (descriptor.role == "position" ||
             descriptor.role == "tangent")) {
          conditionEquations.push_back(
              {descriptor.equation, descriptor.role,
               descriptor.matchedVariableName});
        }
      }
    } else if (constraintStateSets.empty()) {
      for (const ConstraintEquationDescriptor &descriptor :
           constraintEquations) {
        if (execution->semanticComponentIds.find(descriptor.componentId) !=
                execution->semanticComponentIds.end() &&
            (descriptor.role == "position" ||
             descriptor.role == "tangent")) {
          conditionEquations.push_back(
              {descriptor.equation, descriptor.role,
               descriptor.matchedVariableName});
        }
      }
    } else {
      for (const ConstraintStateSetEquationDescriptor &descriptor :
           constraintStateSetEquations) {
        auto active = activeStateSets.find(descriptor.componentId);
        if (execution->semanticComponentIds.find(descriptor.componentId) !=
                execution->semanticComponentIds.end() &&
            active != activeStateSets.end() &&
            descriptor.stateSetId == active->second &&
            (descriptor.role == "position" ||
             descriptor.role == "tangent")) {
          conditionEquations.push_back(
              {descriptor.equation, descriptor.role,
               descriptor.matchedVariableName});
        }
      }
    }

    const size_t writeSlots = conditionEquations.empty()
        ? 0 : execution->localScalarColumns.size();
    if (writeSlots && !chargeRequiredPreparation(writeSlots, writeSlots))
      return false;
    SliceWriters viewWriters(writeSlots);
    const auto &[viewDomain, viewEpoch, viewGroup] = sourceGroup;
    for (const ConditionEquationDescriptor &equationDescriptor :
         conditionEquations) {
      if (equationDescriptor.role != "position" &&
          equationDescriptor.role != "tangent") {
        continue;
      }
      auto equationOffsetIt = execution->localEquationOffsets.find(
          equationDescriptor.equation);
      if (equationOffsetIt == execution->localEquationOffsets.end()) {
        std::cerr << "stage6gb_component_requires_c3 group="
                  << executionGroupId
                  << " reason=condition_equation_not_local" << std::endl;
        return false;
      }
      uint64_t equationSize = 1;
      for (const Range &range : equationRanges[equationDescriptor.equation]) {
        equationSize *= range.end - range.begin;
      }

      std::optional<Variable> matchedVariable;
      if (epochGroup != epochRuntimeExecutionGroupIds.end()) {
        uint64_t domainId = std::get<0>(epochGroup->first);
        uint64_t epochId = std::get<1>(epochGroup->first);
        for (const ConstraintExecutionEpochVariableDescriptor
                 &variableDescriptor : constraintExecutionEpochVariables) {
          if (variableDescriptor.domainId == domainId &&
              variableDescriptor.epochId == epochId &&
              variableDescriptor.name ==
                  equationDescriptor.matchedVariableName &&
              execution->localVariableIds.find(variableDescriptor.variable) !=
                  execution->localVariableIds.end()) {
            matchedVariable = variableDescriptor.variable;
            break;
          }
        }
      } else if (constraintStateSets.empty()) {
        for (const ConstraintVariableDescriptor &variableDescriptor :
             constraintVariables) {
          if (execution->semanticComponentIds.find(
                  variableDescriptor.componentId) !=
                  execution->semanticComponentIds.end() &&
              variableDescriptor.name ==
                  equationDescriptor.matchedVariableName &&
              execution->localVariableIds.find(variableDescriptor.variable) !=
                  execution->localVariableIds.end()) {
            matchedVariable = variableDescriptor.variable;
            break;
          }
        }
      } else {
        for (const ConstraintStateSetVariableDescriptor &variableDescriptor :
             constraintStateSetVariables) {
          auto active = activeStateSets.find(variableDescriptor.componentId);
          if (execution->semanticComponentIds.find(
                  variableDescriptor.componentId) !=
                  execution->semanticComponentIds.end() &&
              active != activeStateSets.end() &&
              variableDescriptor.stateSetId == active->second &&
              variableDescriptor.name ==
                  equationDescriptor.matchedVariableName &&
              execution->localVariableIds.find(variableDescriptor.variable) !=
                  execution->localVariableIds.end()) {
            matchedVariable = variableDescriptor.variable;
            break;
          }
        }
      }
      if (!matchedVariable) {
        std::cerr << "stage6gb_component_requires_c3 group="
                  << executionGroupId
                  << " reason=condition_matched_variable_not_local"
                  << std::endl;
        return false;
      }
      const auto &shape = variablesDimensions[*matchedVariable];
      const auto block = execution->localVariableOffsets.find(*matchedVariable);
      if (block == execution->localVariableOffsets.end() ||
          shape.rank() == UINT64_MAX || equationSize > UINT64_MAX / (shape.rank() + 1) ||
          !chargeRequiredPreparation(equationSize * (shape.rank() + 1)))
        return false;
      auto it = c2EquationMatching.find(
          {viewDomain, viewEpoch, viewGroup, equationDescriptor.equation});
      const auto *m = it == c2EquationMatching.end() ? nullptr : &it->second;
      if (!bindSliceRows(viewWriters, *matchedVariable, shape.rank(),
                         shape.rank() ? &shape[0] : nullptr, block->second,
                         equationDescriptor.equation, equationOffsetIt->second,
                         equationSize, execution->localScalarRows,
                         m ? m->variable : *matchedVariable, m ? m->mapping : nullptr,
                         execution->conditionRows, execution->conditionColumns)) {
        std::cerr << "[IDA] invalid condition view group=" << executionGroupId << std::endl;
        return false;
      }
    }
    if (!viewWriters.complete()) {
      std::cerr << "[IDA] incomplete condition views group=" << executionGroupId << std::endl;
      return false;
    }
    if (execution->conditionRows.empty()) {
      // 中文：必要注册判定在扫描前记入原必需账本，不能借可选batch余额。
      // Precharge this required role scan on the existing preparation owner,
      // independently of optional batch optimization funds.
      if (!chargeRequiredPreparation(execution->semanticComponentIds.size()) ||
          !chargeRequiredPreparation(execution->globalVariables.size()))
        return false;
      if (isStaticSupportClosure(groupDescriptor, *execution))
        execution->hasCoordinateChart = false;
    }
    if ((execution->hasCoordinateChart && execution->conditionRows.empty()) ||
        execution->conditionRows.size() != execution->conditionColumns.size()) {
      std::cerr << "stage6gb_component_requires_c3 group="
                << executionGroupId
                << " reason=condition_block_not_square" << std::endl;
      return false;
    }

    if (getStage6GRuntimeProbeMode() != Stage6GRuntimeProbeMode::Off) {
      std::cerr << "[stage6g-runtime-probe] execution_owner=local"
                << " execution_group=" << executionGroupId
                << " local_connected_blocks=" << compactComponents.size()
                << " outer_coupling_columns="
                << execution->outerCouplingColumns.size()
                << " scaling_source=initialization_anchor" << std::endl;
    }

    // 中文：将编译器多项式 support 限制到当前实际活动闭包；原配对由已验证 epoch 描述符独立绑定，候选不能重新匹配局部方程。
    // Restrict compiler polynomial supports to this exact active closure. The
    // original pairing is independently bound through the validated epoch
    // descriptors; a candidate never rematches local equations.
    if (!scalarPolynomials.empty() && execution->localScalars <= 64 &&
        execution->localScalars == execution->globalVariables.size() &&
        execution->localScalars == execution->globalEquations.size()) {
      auto charge = [&](uint64_t work, uint64_t storage = 0) {
        if (work > scalarPolynomialBudget.work ||
            storage > scalarPolynomialBudget.storage) return false;
        scalarPolynomialBudget.work -= work;
        scalarPolynomialBudget.storage -= storage;
        return true;
      };
      bool available = charge(execution->localScalars,
          execution->localScalars * (sizeof(kinsol::ScalarBlockPlan::Row) +
                                     sizeof(ResidualFunction) + 256));
      bool consistent = true;
      std::map<Equation, std::string> matches;
      std::map<Variable, std::string> names;
      auto addEquation = [&](Equation equation, const std::string &name) {
        if (!available || !execution->localEquationIds.count(equation)) return;
        if (!charge(1, name.size() + 1)) { available = false; return; }
        auto [it, inserted] = matches.emplace(equation, name);
        if (!inserted && it->second != name) consistent = false;
      };
      auto addVariable = [&](Variable variable, const std::string &name) {
        if (!available || !execution->localVariableIds.count(variable)) return;
        if (!charge(1, name.size() + 1)) { available = false; return; }
        auto [it, inserted] = names.emplace(variable, name);
        if (!inserted && it->second != name) consistent = false;
      };
      // 中文：根据执行的真实 epoch、普通组件或活动 state-set 收集原配对名称；所有身份来自既有注册，不能用可选多项式计划替代 ownership。
      // English: Collect original pairing names from the actual epoch, ordinary component, or
      //          active state-set execution. Existing registrations remain the ownership authority,
      //          not the optional polynomial plan.
      if (epochGroup != epochRuntimeExecutionGroupIds.end()) {
        auto domain = std::get<0>(epochGroup->first);
        auto epoch = std::get<1>(epochGroup->first);
        available &= charge(constraintExecutionEpochEquations.size() +
                            constraintExecutionEpochVariables.size());
        if (available) {
          for (const auto &entry : constraintExecutionEpochEquations)
            if (entry.domainId == domain && entry.epochId == epoch)
              addEquation(entry.equation, entry.matchedVariableName);
          for (const auto &entry : constraintExecutionEpochVariables)
            if (entry.domainId == domain && entry.epochId == epoch)
              addVariable(entry.variable, entry.name);
        }
      } else if (constraintStateSets.empty()) {
        available &= charge(constraintEquations.size() + constraintVariables.size());
        if (available) {
          for (const auto &entry : constraintEquations)
            if (execution->semanticComponentIds.count(entry.componentId))
              addEquation(entry.equation, entry.matchedVariableName);
          for (const auto &entry : constraintVariables)
            if (execution->semanticComponentIds.count(entry.componentId))
              addVariable(entry.variable, entry.name);
        }
      } else {
        available &= charge(constraintStateSetEquations.size() +
                            constraintStateSetVariables.size());
        auto active = [&](uint64_t component, uint64_t stateSet) {
          auto it = activeStateSets.find(component);
          return execution->semanticComponentIds.count(component) &&
                 it != activeStateSets.end() && it->second == stateSet;
        };
        if (available) {
          for (const auto &entry : constraintStateSetEquations)
            if (active(entry.componentId, entry.stateSetId))
              addEquation(entry.equation, entry.matchedVariableName);
          for (const auto &entry : constraintStateSetVariables)
            if (active(entry.componentId, entry.stateSetId))
              addVariable(entry.variable, entry.name);
        }
      }
      std::vector<kinsol::ScalarBlockPlan::Row> rows;
      std::vector<ResidualFunction> explicitValues;
      if (available) {
        rows.reserve(execution->localScalars);
        explicitValues.reserve(execution->localScalars);
      }
      // 中文：把编译器 support 的变量位编号映射到当前局部列，并独立核对所选配对名称；部分缺失证明只放弃优化，矛盾绑定仍属错误。
      // English: Map compiler support bits into current local columns and independently check
      //          selected-pairing names. Missing proof declines optimization; contradictory
      //          bindings remain errors.
      for (Equation equation : execution->globalEquations) {
        if (!available) break;
        auto found = scalarPolynomials.find(equation);
        if (found == scalarPolynomials.end()) { available = false; break; }
        const auto &proof = found->second;
        auto column = execution->localVariableOffsets.find(proof.matched);
        if (column == execution->localVariableOffsets.end()) {
          consistent = false;
          break;
        }
        // The complete producer binding covers ordinary absorbed support;
        // semantic catalogs deliberately need not name those rows/columns.
        // Missing evidence declines this optional plan. A contradictory real
        // M or an available legacy name pair remains a hard binding error.
        // 中文：复用生产实际M，不能把semantic目录缺项误报为配对矛盾。
        unsigned lookupWork=1;
        for (size_t count=c2EquationMatching.size();count;count>>=1) ++lookupWork;
        if (!charge(lookupWork)) {available=false;break;}
        auto [domain,epoch,group]=epochGroup!=epochRuntimeExecutionGroupIds.end()
            ? epochGroup->first : std::make_tuple(MARCO_C2_ORDINARY_SCOPE_V2,
                MARCO_C2_ORDINARY_SCOPE_V2,execution->executionGroupId);
        auto actual=c2EquationMatching.find({domain,epoch,group,equation});
        const bool named=names.count(proof.matched) && matches.count(equation);
        if ((actual!=c2EquationMatching.end() && actual->second.variable!=proof.matched) ||
            (named && names.at(proof.matched)!=matches.at(equation))) {
          consistent=false;break;
        }
        if (actual==c2EquationMatching.end() && !named) {available=false;break;}
        if (!charge(proof.terms.size() * (proof.variables.size() + 1) +
                        variableAccesses[equation].size(),
                    proof.terms.size() * sizeof(kinsol::ScalarBlockPlan::Term))) {
          available = false;
          break;
        }
        kinsol::ScalarBlockPlan::Row row;
        row.matchedColumn = column->second;
        row.polynomialCertified = true;
        row.explicitValueCertified = proof.explicitValue != nullptr;
        uint64_t polynomialReads = 0;
        row.terms.reserve(proof.terms.size());
        for (auto term : proof.terms) {
          kinsol::ScalarBlockPlan::Term restricted;
          for (size_t i = 0; i < proof.variables.size(); ++i) {
            auto local = execution->localVariableOffsets.find(proof.variables[i]);
            if (local == execution->localVariableOffsets.end()) continue;
            if (term.linear & (uint64_t(1) << i))
              restricted.linear |= uint64_t(1) << local->second;
            if (term.squared & (uint64_t(1) << i))
              restricted.squared |= uint64_t(1) << local->second;
          }
          polynomialReads |= restricted.linear | restricted.squared;
          row.terms.push_back(restricted);
        }
        for (const auto &[variable, access] : variableAccesses[equation]) {
          auto local = execution->localVariableOffsets.find(variable);
          if (local != execution->localVariableOffsets.end())
            row.reads |= uint64_t(1) << local->second;
        }
        // 中文：保守或死访问可能阻止该可选等价证明，此时保留原正确执行路径。
        // Conservative/dead accesses may prevent this optional equivalence
        // proof. They remain on the original correct execution path.
        if (row.reads != polynomialReads) { available = false; break; }
        rows.push_back(std::move(row));
        explicitValues.push_back(proof.explicitValue);
      }
      if (!consistent || (available &&
          !execution->solver->requestScalarBlockPlan(std::move(rows),
                                                     std::move(explicitValues),
                                                     scalarPolynomialBudget))) {
        std::cerr << "[IDA] Scalar polynomial pairing certificate mismatch"
                  << std::endl;
        return false;
      }
    }
    if (epochGroup != epochRuntimeExecutionGroupIds.end()) {
      if (!prepareC2Reconstruction(*execution,epochGroup->first)) return false;
      auto kernel=c2Kernels.find(epochGroup->first);
      if (kernel!=c2Kernels.end()) {
        if (!execution->solver->bindC2KernelV1(kernel->second->descriptor)) {
          std::cerr << "[IDA] c2_kernel_v1_invalid_active_binding" << std::endl;
          return false;
        }
        execution->generatedC2Kernel=execution->solver->hasC2KernelV1();
      }
    } else if (!prepareC2Reconstruction(*execution,
        {MARCO_C2_ORDINARY_SCOPE_V2,MARCO_C2_ORDINARY_SCOPE_V2,execution->executionGroupId})) {
      return false;
    }
    constraintComponentExecutions.push_back(std::move(execution));
  }

  std::map<uint64_t, ConstraintComponentExecutionRuntime *> executionsById;
  std::map<JacobianColumn,
           std::pair<ConstraintComponentExecutionRuntime *, uint64_t>>
      localColumnOwners;
  for (const auto &execution : constraintComponentExecutions) {
    executionsById.emplace(execution->executionGroupId, execution.get());
    for (const auto &[column, localIndex] : execution->localColumnIndices) {
      if (!localColumnOwners
               .emplace(column, std::make_pair(execution.get(), localIndex))
               .second) {
        std::cerr << "stage7c_invalid_execution_group group="
                  << execution->executionGroupId
                  << " reason=duplicate_cross_group_local_variable_owner"
                  << std::endl;
        return false;
      }
    }
  }

  for (const auto &executionPtr : constraintComponentExecutions) {
    ConstraintComponentExecutionRuntime &execution = *executionPtr;
    std::set<JacobianColumn> actualOuterColumns;
    for (const JacobianColumn &column : execution.outerCouplingColumns) {
      auto localOwner = localColumnOwners.find(column);
      if (localOwner == localColumnOwners.end()) {
        actualOuterColumns.insert(column);
        continue;
      }
      uint64_t dependencyId =
          localOwner->second.first->executionGroupId;
      if (std::find(execution.dependencies.begin(),
                    execution.dependencies.end(),
                    dependencyId) == execution.dependencies.end()) {
        std::cerr << "stage7c_invalid_execution_group group="
                  << execution.executionGroupId
                  << " dependency=" << dependencyId
                  << " reason=unregistered_cross_group_local_access"
                  << std::endl;
        return false;
      }
    }
    for (uint64_t dependencyId : execution.dependencies) {
      auto dependency = executionsById.find(dependencyId);
      if (dependency == executionsById.end()) {
        std::cerr << "stage7c_invalid_execution_group group="
                  << execution.executionGroupId
                  << " dependency=" << dependencyId
                  << " reason=dependency_not_executable_constraint_group"
                  << std::endl;
        return false;
      }
      actualOuterColumns.insert(
          dependency->second->outerCouplingColumns.begin(),
          dependency->second->outerCouplingColumns.end());
    }
    execution.outerCouplingColumns.assign(actualOuterColumns.begin(),
                                          actualOuterColumns.end());

    for (auto &[localComponent, columns] :
         execution.componentOuterCouplingColumns) {
      (void)localComponent;
      std::set<JacobianColumn> propagated;
      for (const JacobianColumn &column : columns) {
        auto localOwner = localColumnOwners.find(column);
        if (localOwner == localColumnOwners.end()) {
          propagated.insert(column);
        } else {
          propagated.insert(
              localOwner->second.first->outerCouplingColumns.begin(),
              localOwner->second.first->outerCouplingColumns.end());
        }
      }
      columns.assign(propagated.begin(), propagated.end());
    }
    // The dependency closure above can replace or enlarge the direct outer
    // columns. Bind reconstruction input storage only to this final layout.
    // 中文：跨组依赖传播会替换／增加直接外部列；缓冲区只绑定最终闭合布局。
    if (!execution.indexExterior(localColumnOwners,[&](uint64_t w,uint64_t bytes){
          return chargeRequiredPreparation(w,bytes);
        }) || !finalizeC2ReconstructionInputs(execution)) return false;
  }

  // 中文：先按注册句柄排除不相关族，不能让独立大数组触发局部C2逐行分析。
  // 未提供访问描述符时保持保守；精确列／owner仍由原访问器决定。
  // English: Reject unrelated families by registered handles before row
  // expansion. Missing access metadata remains conservative. The existing
  // evaluator and owner map still decide the exact columns and owners.
  auto mayReadLocal = [&](Equation equation) {
    if (!precomputedAccesses)
      return true;
    if (equation < variableAccesses.size())
      for (const auto &access : variableAccesses[equation])
        if (isLocalVariable(access.first))
          return true;
    if (equation < variableRangeAccesses.size())
      for (const auto &access : variableRangeAccesses[equation])
        if (isLocalVariable(access.first))
          return true;
    return false;
  };
  // 中文：实际相关族的展开费用独立于可选batch账本；按原注册描述符预付。
  // English: Precharge relevant expansion from registered descriptors, owned
  // by required preparation rather than the optional batch budget.
  auto chargeOuterAccesses = [&](Equation equation) {
    const uint64_t rows = getDeclaredEquationFlatSize(equation);
    auto charge = [&](Variable variable, uint64_t columns) {
      const uint64_t rank = getVariableRank(variable);
      const uint64_t bytes = 2 * sizeof(JacobianColumn) +
                             3 * sizeof(void *) +
                             2 * rank * sizeof(uint64_t);
      if (columns > std::numeric_limits<uint64_t>::max() / std::max(rows, uint64_t{1}))
        return false;
      const uint64_t count = columns * rows;
      if (count > std::numeric_limits<uint64_t>::max() /
                      std::max(bytes, rank + 1))
        return false;
      return chargeRequiredPreparation(count * (rank + 1), count * bytes);
    };
    if (!precomputedAccesses) {
      for (Variable variable = 0; variable < getNumOfArrayVariables(); ++variable) {
        uint64_t columns = 1;
        for (uint64_t extent : variablesDimensions[variable]) {
          if (extent && columns > std::numeric_limits<uint64_t>::max() / extent)
            return false;
          columns *= extent;
        }
        if (!charge(variable, columns))
          return false;
      }
    } else {
      if (equation < variableAccesses.size())
        for (const auto &access : variableAccesses[equation])
          if (!charge(access.first, 1)) return false;
      if (equation < variableRangeAccesses.size()) {
        for (const auto &[variable, range] : variableRangeAccesses[equation]) {
          uint64_t columns = 1;
          for (const auto &axis : range) {
            const uint64_t extent = axis.end <= axis.begin ? 0 :
                static_cast<uint64_t>(axis.end) -
                static_cast<uint64_t>(axis.begin);
            if (extent && columns > std::numeric_limits<uint64_t>::max() / extent)
              return false;
            columns *= extent;
          }
          if (!charge(variable, columns)) return false;
        }
      }
    }
    return chargeRequiredPreparation(1, 2 * sizeof(Equation) *
                                      constraintComponentExecutions.size());
  };
  if (!constraintComponentExecutions.empty()) {
    for (Equation equation = 0; equation < getNumOfVectorizedEquations();
         ++equation) {
      if (isLocalEquation(equation) || !getDeclaredEquationFlatSize(equation))
        continue;
      if (!chargeRequiredPreparation(1))
        return false;
      if (!mayReadLocal(equation)) {
        ++preparationSkippedFamilies;
        continue;
      }
      if (!chargeOuterAccesses(equation)) {
        std::cerr << "[IDA] required preparation resource_failure: outer consumers\n";
        return false;
      }
      std::vector<int64_t> equationIndices;
      getEquationBeginIndices(equation, equationIndices);
      do {
        ++preparationVisitedRows;
        for (const JacobianColumn &column :
             computeAccessedJacobianColumns(equation,
                                            equationIndices.data(), true)) {
          auto owner = localColumnOwners.find(column);
          if (owner == localColumnOwners.end())
            continue;
          auto &execution = *owner->second.first;
          auto &consumers = execution.outerResidualConsumers;
          if (consumers.empty() || consumers.back() != equation)
            consumers.push_back(equation);
          // 中文：R_z 只要求当前 residual 实际读取的局部列，不扩大稀疏契约。
          // R_z requires only actually read local columns, not a dense contract.
          const auto seeds = attachCouplingSeeds(execution, equation,
                                                   column.first);
          if (seeds != CouplingSeedStatus::Ready) {
            std::cerr << "stage7c_invalid_execution_group group="
                      << execution.executionGroupId
                      << " reason="
                       << (seeds == CouplingSeedStatus::ResourceFailure
                               ? "outer_jacobian_seed_resource_failure"
                              : "missing_cross_group_outer_jacobian_callback")
                      << " equation=" << equation << " variable=" << column.first
                      << std::endl;
            return false;
          }
        }
      } while (advanceEquationIndices(equationIndices,
                                      equationRanges[equation]));
    }
  }

  // 中文：完成所有 owner 与 dependency 验证后才重建 outer flattening offsets；
  // local handles 的 flat size 为零，不占用 IDA y/y' 或 residual 行。
  // English: Rebuild outer flattening offsets only after all owner/dependency
  // checks pass. Local handles contribute zero size to IDA y/y' and residual
  // rows.
  variableOffsets.clear();
  variableOffsets.push_back(0);
  for (Variable variable = 0; variable < getNumOfArrayVariables(); ++variable) {
    uint64_t flatSize = 1;
    for (uint64_t dimension : variablesDimensions[variable]) {
      flatSize *= dimension;
    }
    variableOffsets.push_back(variableOffsets.back() +
                              (isLocalVariable(variable) ? 0 : flatSize));
  }

  equationOffsets.clear();
  equationOffsets.push_back(0);
  for (Equation equation = 0; equation < getNumOfVectorizedEquations();
       ++equation) {
    uint64_t flatSize = 1;
    for (const Range &range : equationRanges[equation]) {
      flatSize *= range.end - range.begin;
    }
    equationOffsets.push_back(equationOffsets.back() +
                              (isLocalEquation(equation) ? 0 : flatSize));
  }

  return true;
}

bool IDAInstance::evaluateConstraintJacobian(
    ConstraintComponentExecutionRuntime &execution, Equation equation,
    const std::vector<int64_t> &equationIndices,
    const JacobianColumn &column, realtype time, realtype alpha,
    double &result) {
  return evaluateConstraintJacobian(execution, equation, equationIndices,
      column, time, alpha, result, JacobianPurpose::Integration);
}

bool IDAInstance::evaluateConstraintJacobian(
    ConstraintComponentExecutionRuntime &execution, Equation equation,
    const std::vector<int64_t> &equationIndices,
    const JacobianColumn &column, realtype time, realtype alpha,
    double &result, JacobianPurpose purpose) {
  if (equation >= jacobianFunctions.size() ||
      column.first >= jacobianFunctions[equation].size()) {
    return false;
  }
  const JacobianFunctionDescriptor &descriptor =
      jacobianFunctions[equation][column.first];
  if (descriptor.first == nullptr) {
    return false;
  }
  auto seedsIt = execution.couplingSeeds.find(descriptor.first);
  if (seedsIt == execution.couplingSeeds.end()) {
    return false;
  }
  if (marco::runtime::simulation::getOptions().profiling) {
    ++epochSchurJacobianCalls;
    ++execution.schurScalarJacobianCalls;
  }
  if (alpha == 0 && execution.reconstruction) {
    auto &frame = *execution.reconstruction;
    const auto generation = InstalledRowOperands::source(
        &frame, frame.trial.generation, InstalledRowOperands::Use::ExternalResponse);
    if (generation) {
      const auto r = getEquationFlatIndex(equationIndices,equationRanges[equation]);
      const auto c = getVariableFlatIndex(variablesDimensions[column.first],column.second);
      const bool rate = purpose == JacobianPurpose::FixedStatePoint &&
                        stateVariablesMapping.count(column.first);
      const int shared = fixedTimeExecution->publication->readPartial(generation,
          equation,r,column.first,c,rate,result,PublicationAffineExecution::PartialConsumer::LocalResponse);
      if (shared) return shared > 0;
    }
  }
  if (purpose == JacobianPurpose::FixedStatePoint)
    return evaluatePointJacobianEntry(equation, column, equationIndices.data(),
        time, seedsIt->second.data(), seedsIt->second.size(), result) == 0;
  result = descriptor.first(time, equationIndices.data(), column.second.data(),
                            alpha, memoryPoolId, seedsIt->second.data());
  return std::isfinite(result);
}

void IDAInstance::requestConstraintBasisSwitch(
    ConstraintComponentExecutionRuntime &execution,realtype time,
    const char *phase,const ConstraintConditionEstimate &estimate,const char *reason) {
  if (!execution.hasCoordinateChart) {
    expectedConstraintFailure = true;
    std::cerr << "stage6gb_local_algebraic_closure_failed execution_group="
              << execution.executionGroupId << " time=" << time
              << " phase=" << phase << " reason=" << reason << std::endl;
    return;
  }
  if (execution.switchScope && execution.hasSwitchCandidate &&
      !isConstraintBasisSwitchDisabled() && !evaluatingBasisCandidate) {
    pendingBasisSwitch = PendingBasisSwitch{
        *execution.switchScope, execution.stateSetId, time,
        estimate.oneNormCondition, phase};
    if (isStage6GRuntimeProbeEnabled()) {
      std::cerr << std::setprecision(17)
                << "[stage6g-runtime-probe] basis_epoch=" << basisEpoch
                << " event=switch_requested switch_scope="
                << (execution.switchScope->kind == ConstraintSwitchScopeKind::ExecutionDomain
                        ? "execution_domain" : "semantic_component")
                << " switch_id=" << execution.switchScope->id
                << " execution_group=" << execution.executionGroupId
                << " state_set=" << execution.stateSetId
                << " trial_time=" << time
                << " condition=" << estimate.oneNormCondition
                << " phase=" << phase << " reason=" << reason << std::endl;
    }
    return;
  }
  if (!evaluatingBasisCandidate) {
    expectedConstraintFailure = true;
    std::cerr << std::setprecision(17)
              << "dynamic_state_selection_required execution_group="
              << execution.executionGroupId << " time=" << time
              << " rank=" << estimate.rank
              << " minimum_pivot=" << estimate.minimumPivot
              << " maximum_pivot=" << estimate.maximumPivot
              << " condition=" << estimate.oneNormCondition
              << " phase=" << phase << " reason=" << reason << std::endl;
  }
}

int IDAInstance::solveConstraintComponents(realtype time) {
  try {
    return (this->*constraintSolveEntry)(time);
  } catch (...) {
    // 中文：SUNDIALS 桥已退出且全部 worker 已结束。此处只报告致命失败；
    // 由外层原 checkpoint／候选事务恢复，不能把异常当作换基数值证据。
    // SUNDIALS has returned and all workers have joined. Report a fatal
    // failure here; the enclosing checkpoint/candidate transaction owns
    // recovery. An exception is not numerical evidence for a basis change.
    expectedConstraintFailure = true;
    std::cerr << "stage6gb_local_solve_failed time=" << time
              << " kind=callback_exception" << std::endl;
    return -1;
  }
}

template <bool Generated>
int IDAInstance::solveConstraintComponentsBody(realtype time) {
  // 中文：每次 IDA residual/Jacobian 试探先按 group DAG 刷新局部闭包。普通
  // Newton 失败可恢复；condition/rank 触发只登记 pending switch，真正事务在
  // 最近 accepted checkpoint 上执行。
  // English: Every IDA residual/Jacobian trial refreshes local closures in
  // group-DAG order. Ordinary Newton failure may be recoverable; condition/rank
  // triggers only enqueue a switch, whose transaction runs at the latest
  // accepted checkpoint.
  if (pendingBasisSwitch && !evaluatingBasisCandidate) {
    return -1;
  }
  for (const auto &execution : constraintComponentExecutions) {
    if (execution->reconstruction) {
      int result=solveC2Reconstruction(*execution,time);
      if (getStage6GRuntimeProbeMode()==Stage6GRuntimeProbeMode::Trace && result==0) {
        const auto &frame=*execution->reconstruction;
        const auto &health=frame.health;
        std::cerr << std::setprecision(17)
                  << "[stage6g-runtime-probe] representation="
                  << (frame.hierarchical()?"structured_reconstruction_v4":"structured_reconstruction_v2") << " group="
                  << execution->executionGroupId << " time=" << time
                  << " original_chart_condition=" << health.originalChart.oneNormCondition
                  << " composed_chart_condition=" << health.composedChart.oneNormCondition
                  << " conditional_source_starts=" << frame.conditionalStart.attempts
                  << " feedback_condition=" << health.feedback.oneNormCondition
                  << " original_sensitivity_available=" << health.originalSensitivityAvailable
                  << " original_sensitivity=" << health.originalSensitivity.oneNormCondition;
        if (frame.hierarchical()) {
          std::cerr << " condition_layers=" << frame.conditionHealth.size();
          for (uint64_t i=0;i<frame.conditionHealth.size();++i)
            std::cerr << " layer_" << i << "_condition=" << frame.conditionHealth[i].oneNormCondition;
        }
        std::cerr << std::endl;
      }
      if (result) return result;
      continue;
    }
    std::vector<double> warmStart;
    warmStart.reserve(execution->localScalarColumns.size());
    for (const JacobianColumn &column : execution->localScalarColumns) {
      warmStart.push_back(algebraicAndStateVariablesGetters[column.first](
          column.second.data()));
    }

    if (!execution->scalingConfigured) {
      if (!execution->solver->configureInitializationAnchorScaling(time)) {
        std::cerr << (execution->hasCoordinateChart
                          ? "stage6gb_component_requires_c3 execution_group="
                          : "stage6gb_local_algebraic_closure_failed execution_group=")
                  << execution->executionGroupId
                  << " reason=initial_scaling_jacobian_unavailable"
                  << " time=" << time << std::endl;
        return -1;
      }
      execution->scalingConfigured = true;
      execution->generatedC2Kernel = execution->solver->hasC2KernelV1();
      if (marco::runtime::simulation::getOptions().profiling)
        execution->solver->printInitializationScaling();
    }

    auto requestBasisSwitch = [&](const char *phase,
                                  const ConstraintConditionEstimate &estimate,
                                  const char *reason) {
      requestConstraintBasisSwitch(*execution,time,phase,estimate,reason);
    };

    // 中文：pre/post/failed-trial 三个时点共享同一缩放证书检查。先 factorize
    // 当前 sparse J_zz，再分别估计 chart 子块和完整 local closure。
    // English: Pre-solve, post-solve, and failed-trial checks share one scaled
    // certificate path. Factorize the current sparse J_zz first, then estimate
    // both the chart sub-block and complete local closure.
    auto checkConditionCertificate = [&](const char *phase,
                                         bool failedLocalTrial) {
      using FactorizationStatus =
          kinsol::SparseNonlinearSystem::FactorizationStatus;
      kinsol::SparseNonlinearSystem::ConditionEstimate sparseEstimate;
      kinsol::SparseNonlinearSystem::ConditionEstimate localSparseEstimate;
      bool boundedHealthy = false;
      if constexpr (Generated) {
        boundedHealthy = execution->hasCoordinateChart && execution->generatedC2Kernel &&
          !failedLocalTrial && !evaluatingBasisCandidate &&
          !isStage6GRuntimeProbeEnabled() &&
          (!execution->lastHealthCertificate.responseAvailable ||
           execution->lastHealthCertificate.responseAmplification < 1e4) &&
          execution->solver->certifyC2KernelPoint(time, execution->conditionRows,
              execution->conditionColumns, sparseEstimate, localSparseEstimate);
      }
      auto factorization =
          boundedHealthy ? FactorizationStatus::Success :
              execution->solver->factorizeCurrentJacobianWithStatus(time);
      if (boundedHealthy) ++execution->generatedHealthCertificates;
      if (marco::runtime::simulation::getOptions().profiling) {
        auto observation = execution->solver->getLastResidualObservation();
        auto &totals = failedLocalTrial
                           ? execution->failedResidual
                           : (std::string(phase) == "pre_solve"
                                  ? execution->preResidual
                                  : execution->postResidual);
        if (observation.available) {
          ++totals.evaluations;
          totals.nonfinite += !observation.finite;
          totals.maximum = std::max(totals.maximum, observation.maximumNorm);
          totals.scaledMaximum =
              std::max(totals.scaledMaximum, observation.scaledMaximumNorm);
        }
      }
      if (factorization != FactorizationStatus::Success) {
        if (factorization != FactorizationStatus::Singular) {
          std::cerr << "stage6gb_local_solve_failed execution_group="
                    << execution->executionGroupId << " time=" << time
                    << " phase=" << phase << " kind="
                    << (factorization == FactorizationStatus::EvaluationFailure
                            ? "jacobian_evaluation_failed"
                        : factorization == FactorizationStatus::ResourceFailure
                            ? "resource_exhausted"
                            : "jacobian_factorization_failed")
                    << std::endl;
          return false;
        }
        ConstraintConditionEstimate estimate;
        estimate.rankDeficient = true;
        estimate.oneNormCondition = std::numeric_limits<double>::infinity();
        requestBasisSwitch(phase, estimate,
                           "local_jacobian_factorization_failed");
        return false;
      }
      uint64_t conditionSize = execution->conditionRows.size();
      if (execution->hasCoordinateChart && !boundedHealthy && !execution->solver->estimateScaledJacobianCondition(
              execution->conditionRows, execution->conditionColumns,
              sparseEstimate)) {
        std::cerr << "stage6gb_component_requires_c3 execution_group="
                  << execution->executionGroupId
                  << " reason=scaled_condition_estimate_failed" << std::endl;
        return false;
      }
      ConstraintConditionEstimate estimate;
      if (execution->hasCoordinateChart) {
        estimate.rank = sparseEstimate.rank;
        estimate.minimumPivot = sparseEstimate.minimumPivot;
        estimate.maximumPivot = sparseEstimate.maximumPivot;
        estimate.reciprocalCondition = sparseEstimate.reciprocalCondition;
        estimate.oneNormCondition = sparseEstimate.oneNormCondition;
        estimate.rankDeficient = sparseEstimate.rankDeficient;
        estimate.scaled = true;
        estimate.sparseEstimator = sparseEstimate.sparseEstimator;
      }
      std::vector<uint64_t> localIndices(execution->localScalars);
      std::iota(localIndices.begin(), localIndices.end(), 0);
      if (!boundedHealthy && !execution->solver->estimateScaledJacobianCondition(
              localIndices, localIndices, localSparseEstimate)) {
        std::cerr << "stage6gb_component_requires_c3 execution_group="
                  << execution->executionGroupId
                  << " reason=scaled_local_closure_condition_estimate_failed"
                  << std::endl;
        return false;
      }
      ConstraintConditionEstimate localEstimate;
      localEstimate.rank = localSparseEstimate.rank;
      localEstimate.minimumPivot = localSparseEstimate.minimumPivot;
      localEstimate.maximumPivot = localSparseEstimate.maximumPivot;
      localEstimate.reciprocalCondition =
          localSparseEstimate.reciprocalCondition;
      localEstimate.oneNormCondition = localSparseEstimate.oneNormCondition;
      localEstimate.rankDeficient = localSparseEstimate.rankDeficient;
      localEstimate.scaled = true;
      localEstimate.sparseEstimator = localSparseEstimate.sparseEstimator;

      execution->lastHealthCertificate.chart = estimate;
      execution->lastHealthCertificate.localClosure = localEstimate;
      if (execution->hasCoordinateChart)
        execution->maximumChartCondition = std::max(
            execution->maximumChartCondition, estimate.oneNormCondition);
      execution->maximumLocalClosureCondition =
          std::max(execution->maximumLocalClosureCondition,
                   localEstimate.oneNormCondition);
      double maximumCondition =
          execution->hasCoordinateChart
              ? std::max(estimate.oneNormCondition, localEstimate.oneNormCondition)
              : localEstimate.oneNormCondition;
      if (std::isfinite(maximumCondition) &&
          maximumCondition >= execution->maximumCondition) {
        execution->maximumCondition = maximumCondition;
        execution->maximumConditionTime = time;
      }
      if (getStage6GRuntimeProbeMode() == Stage6GRuntimeProbeMode::Trace) {
        std::cerr << std::setprecision(17)
                  << "[stage6g-runtime-probe] sample=condition_" << phase
                  << " execution_group=" << execution->executionGroupId
                  << " time=" << time << " rank=" << estimate.rank
                  << " chart_applicable=" << execution->hasCoordinateChart
                  << " size=" << conditionSize
                  << " minimum_pivot=" << estimate.minimumPivot
                  << " maximum_pivot=" << estimate.maximumPivot
                  << " condition=" << estimate.oneNormCondition
                  << " reciprocal_condition="
                  << estimate.reciprocalCondition
                  << " scaled=1 estimator="
                  << (estimate.sparseEstimator ? "sparse_klu" : "dense_lu")
                  << " local_rank=" << localEstimate.rank
                  << " local_size=" << execution->localScalars
                  << " local_condition="
                  << localEstimate.oneNormCondition
                  << " local_estimator="
                  << (localEstimate.sparseEstimator ? "sparse_klu"
                                                    : "dense_lu")
                  << " response_amplification="
                  << (execution->lastHealthCertificate.responseAvailable
                          ? execution->lastHealthCertificate
                                .responseAmplification
                          : 0)
                  << " response_available="
                  << (execution->lastHealthCertificate.responseAvailable ? 1
                                                                         : 0)
                  << std::endl;
      }
      ConstraintBasisHealthAction healthAction = classifyExecutionHealth(
          execution->lastHealthCertificate, failedLocalTrial, execution->hasCoordinateChart);
      bool proactiveStateSetSwitch =
          healthAction == ConstraintBasisHealthAction::RequestSwitch &&
          execution->hasSwitchCandidate && !evaluatingBasisCandidate;
      if (proactiveStateSetSwitch ||
          healthAction == ConstraintBasisHealthAction::Unsafe) {
        const ConstraintConditionEstimate &worstEstimate =
            !execution->hasCoordinateChart || localEstimate.oneNormCondition > estimate.oneNormCondition
                ? localEstimate
                : estimate;
        requestBasisSwitch(
            phase, worstEstimate,
            healthAction == ConstraintBasisHealthAction::Unsafe
                ? "unsafe_basis_health_certificate"
                : proactiveStateSetSwitch
                      ? "basis_health_hysteresis"
                      : "local_closure_failed_in_unsafe_basis");
        return false;
      }
      return true;
    };

    // 中文：KINSOL Newton 前检查 accepted warm-start chart；失败后在最终
    // trial iterate 仍可见时再检查一次，随后才恢复旧 local solution。
    // English: Check the accepted warm-start chart before KINSOL Newton. A
    // failed trial is checked again while its final iterate remains visible,
    // before restoring the previous local solution.
    if (!checkConditionCertificate("pre_solve", false)) {
      return -1;
    }

    ++execution->localSolveAttempts;
    bool postHealthy = false;
    kinsol::KINSOLInstance::SolveStatus status =
        execution->solver->solveAndCheck(time, [&] {
          postHealthy = checkConditionCertificate("post_solve", false);
        });
    execution->localNonlinearIterations +=
        execution->solver->getLastNonlinearIterations();
    if (status != kinsol::KINSOLInstance::SolveStatus::Success) {
      if (status == kinsol::KINSOLInstance::SolveStatus::RecoverableFailure) {
        ++execution->localSolveRecoverableFailures;
      } else {
        ++execution->localSolveFatalFailures;
      }
      if (!checkConditionCertificate("failed_trial", true)) {
        return -1;
      }
      for (uint64_t i = 0; i < execution->localScalarColumns.size(); ++i) {
        const JacobianColumn &column = execution->localScalarColumns[i];
        algebraicAndStateVariablesSetters[column.first](
            warmStart[i], column.second.data());
      }
      if (status == kinsol::KINSOLInstance::SolveStatus::RecoverableFailure) {
        return 1;
      }
      std::cerr << "stage6gb_local_solve_failed execution_group="
                << execution->executionGroupId << " time=" << time
                << " kind=fatal" << std::endl;
      return -1;
    }
    if (!postHealthy) {
      return -1;
    }
    ++execution->localSolveSuccesses;

    if (isStage6GRuntimeProbeEnabled()) {
      double maximumLocalResidual = 0;
      for (const auto &[equation, equationIndices] :
           execution->localScalarRows) {
        if (marco::runtime::simulation::getOptions().profiling)
          ++epochProbeResidualCalls;
        double value = residualFunctions[equation](time,
                                                    equationIndices.data());
        if (!std::isfinite(value)) {
          std::cerr << "stage6gb_local_solve_failed execution_group="
                    << execution->executionGroupId << " time=" << time
                    << " kind=non_finite_residual" << std::endl;
          return -1;
        }
        maximumLocalResidual =
            std::max(maximumLocalResidual, std::abs(value));
      }
      if (maximumLocalResidual >= execution->maximumLocalResidual) {
        execution->maximumLocalResidual = maximumLocalResidual;
        execution->maximumLocalResidualTime = time;
      }
      if (getStage6GRuntimeProbeMode() == Stage6GRuntimeProbeMode::Trace) {
        std::cerr << std::setprecision(17)
                  << "[stage6g-runtime-probe] sample=local_closure "
                     "execution_group="
                  << execution->executionGroupId << " time=" << time
                  << " raw_max=" << maximumLocalResidual
                  << " solver=kinsol_scaled_klu" << std::endl;
      }
    }
  }
  return 0;
}
bool IDAInstance::refreshConstraintComponents(realtype time) {
  if (!scalarPolynomialRegistrationValid) {
    std::cerr << "[IDA] Invalid or stale V1 scalar polynomial registration\n";
    return false;
  }
  if (getNumOfScalarEquations() != 0)
    return solveConstraintComponents(time) == 0;

  // 中文：完全局部系统没有外层 IDA 向量，必须显式保存已接受模型值，避免后续组失败时发布前面组的 trial 值。
  //       每个局部 solver 在下次调用时重新加载这些值。
  // No outer IDA vector exists in a wholly local system. Keep its accepted
  // model values explicitly so a failure in a later group cannot publish the
  // earlier groups' trial values. Each local solver reloads these values at
  // its next invocation.
  std::vector<std::pair<JacobianColumn, double>> acceptedValues;
  for (const auto &execution : constraintComponentExecutions)
    for (const JacobianColumn &column : execution->localScalarColumns)
      acceptedValues.emplace_back(
          column, algebraicAndStateVariablesGetters[column.first](
                      column.second.data()));
  if (solveConstraintComponents(time) == 0)
    return true;
  for (const auto &[column, value] : acceptedValues)
    algebraicAndStateVariablesSetters[column.first](value, column.second.data());
  return false;
}

void IDAInstance::setModelEventsV1(const ModelEventsV1 *description) {
  if (initialized || !description || !modelEvents.configure(*description)) {
    modelEventsRegistrationValid = false;
    std::cerr << "[IDA] invalid event registration: " << modelEvents.error() << std::endl;
  }
}

bool IDAInstance::modelEventTruthV1(uint64_t family, uint64_t coordinate,
                                   bool initialValue) {
  // 中文：初始方程先于关系缓冲区封存求值，只有这一阶段直接读取源谓词。
  // Initial equation evaluation precedes sealing the relation buffers. Only
  // that lifecycle phase evaluates the source predicate directly.
  CallbackFrames::checkEventOwner(this);
  if (!modelEvents.isInitialized())
    return initialValue;
  bool result = false;
  if (!modelEvents.truth(family, coordinate, result)) {
    if (auto *guard = isolated::Call::current) guard->decline();
    std::cerr << "[IDA] invalid ModelEventsV1 relation coordinate" << std::endl;
    modelEventsFailed = true;
    std::exit(EXIT_FAILURE);
  }
  return result;
}

bool IDAInstance::setModelEventRoots() {
  if (!modelEvents.isConfigured() || !modelEvents.size() || !idaMemory)
    return true;
  if (IDARootInit(idaMemory, static_cast<int>(modelEvents.size()), modelEventRoots) != IDA_SUCCESS)
    return false;
  auto directions = modelEvents.directions();
  return IDASetRootDirection(idaMemory, directions.data()) == IDA_SUCCESS;
}

int IDAInstance::modelEventRoots(realtype time, N_Vector variables,
    N_Vector derivatives, realtype *roots, void *data) {
  auto &instance = *static_cast<IDAInstance *>(data);
  try {
    instance.copyVariablesIntoMARCO(variables, derivatives);
    if (!instance.refreshConstraintComponents(time) || !instance.modelEvents.update(time) ||
        !instance.modelEvents.roots(time, roots))
      return -1;
  } catch (...) {
    return -1;
  }
  return 0;
}

bool IDAInstance::solveAlgebraicAt(realtype time) {
  if (!getAlgebraicExecution())
    return false;
  // 中文：固定时刻试探属于原检查点事务，失败恢复模型数组、时间和关系，
  // 不发布最后一次Newton试探值，也不通过积分首步或重试次数掩盖失败。
  // The fixed-time trial belongs to the existing checkpoint transaction.
  // Failure restores arrays, time and relations instead of publishing Newton
  // scratch values or hiding failure behind integration-step retries.
  bool success = modelEvents.restoreTime(time);
  if (success) {
    copyVariablesFromMARCO(variablesVector, derivativesVector);
    N_VConst(0, derivativesVector);
    success = getAlgebraicExecution()->solve(time, variablesVector);
  }
  if (!success) {
    bool restored = restoreAcceptedConstraintCheckpoint();
    modelEventsFailed = !restored;
    std::cerr << "[algebraic-execution] solve failed time=" << std::setprecision(17)
              << time << " restored=" << restored
              << " detail=" << getAlgebraicExecution()->error() << std::endl;
    return false;
  }
  copyVariablesIntoMARCO(variablesVector, derivativesVector);
  return true;
}

bool IDAInstance::makeModelEventConsistent(realtype time) {
  const auto *side=fixedTimeExecution ? fixedTimeExecution->eventExterior : nullptr;
  // 中文：已绑定的初猜包含本轮模型更新，不能重复应用。
  // A bound initial guess has already run this iteration's model update.
  if (!(side && side->preparePointStart) && !modelEvents.update(time))
    return false;
  if (getAlgebraicExecution())
    return solveAlgebraicAt(time) && modelEvents.update(time);
  if (!getNumOfScalarEquations())
    return refreshConstraintComponents(time) && modelEvents.update(time);
  // 中文：一致化目标仅定义初值缩放时间尺度，即使在终点事件也要保留原配置。
  // IDACalcIC's target is an IC scaling horizon, not the next output/event.
  // Keep the configured initial horizon at a terminal event as well.
  realtype horizon = time + (endTime - startTime) / getOptions().timeScalingFactorInit;
  if (!(horizon > time))
    horizon = std::nextafter(time, std::numeric_limits<realtype>::infinity());
  if (IDACalcIC(idaMemory, IDA_YA_YDP_INIT, horizon) != IDA_SUCCESS ||
      IDAGetConsistentIC(idaMemory, variablesVector, derivativesVector) != IDA_SUCCESS)
    return false;
  copyVariablesIntoMARCO(variablesVector, derivativesVector);
  return refreshConstraintComponents(time) && validateTransportedSourceRows(time) &&
         modelEvents.update(time);
}

bool IDAInstance::installAlgebraicPredictor(realtype time) {
  // 中文：本适配不改变角色／状态维数；零状态、C2、未知时间根和旧无完整
  // 快照程序保持原执行路线。已知时间边界独立于输出网格。
  // Roles and state dimension stay intact. Zero-state, C2, unknown-time
  // roots and legacy incomplete snapshots retain their existing backends.
  if (getAlgebraicExecution() || stateVariablesMapping.empty() ||
      !constraintComponents.empty() || !modelEvents.hasCompleteCheckpoint() ||
      !modelEvents.hasOnlyKnownTimeRoots() || !(endTime > time))
    return true;
  bool hasAlgebraic = false;
  for (Variable variable = 0; variable < getNumOfArrayVariables(); ++variable)
    hasAlgebraic |= getVariableKind(variable) == VariableKind::ALGEBRAIC;
  if (!hasAlgebraic) return true;
  if (preparingInitialAlgebraicPredictor) return false;
  std::vector<uint8_t> snapshot;
  if (!modelEvents.save(snapshot)) return false;
  const auto relations = modelEvents.state();
  bool success = true;
  bool prepared = false;
  N_Vector predicted = N_VClone(derivativesVector);
  if (!predicted) return false;
  struct Scope {
    bool &active;
    N_Vector scratch;
    Scope(bool &active, N_Vector scratch) : active(active), scratch(scratch) { active = true; }
    ~Scope() { active = false; N_VDestroy(scratch); }
  } scope(preparingInitialAlgebraicPredictor, predicted);
  try {
    std::vector<uint8_t> states(scalarVariablesNumber);
    for (uint64_t i = 0; i < scalarVariablesNumber; ++i) {
      double role = NV_Ith_S(idVector, i);
      if (role != 0 && role != 1) { success = false; break; }
      states[i] = uint8_t(role);
    }
    if (success) {
      auto result = InitialAlgebraicPredictor::prepare(
          time, std::min(endTime, modelEvents.nextTime(time, endTime)),
          nonZeroValuesNumber, states,
          variablesVector, derivativesVector, predicted,
          [&](double trialTime, N_Vector values, N_Vector derivatives, N_Vector output) {
            if (!modelEvents.restoreTime(trialTime)) return -1;
            return residualFunction(trialTime, values, derivatives, output, this);
          },
          [&](double trialTime, double alpha, N_Vector values,
              N_Vector derivatives, N_Vector residuals, SUNMatrix output) {
            if (!modelEvents.restoreTime(trialTime)) return -1;
            return jacobianMatrix(trialTime, alpha, values, derivatives, residuals,
                                  output, this, nullptr, nullptr, nullptr);
          });
      success = result.status != InitialAlgebraicPredictor::Status::Failure;
      prepared = result.status == InitialAlgebraicPredictor::Status::Prepared;
      if (!success || simulation::getOptions().profiling)
        std::cerr << "[ida-algebraic-predictor] time=" << std::setprecision(17)
                  << time << " prepared=" << prepared
                  << " detail=" << result.detail << std::endl;
    }
  } catch (...) {
    success = false;
  }
  // 中文：所有试探先恢复原数组／时间／关系，再发布预测；不得用预测试探
  // 覆盖物理事件入口或accepted checkpoint。恢复失败显式fail-stop。
  // Restore trial arrays/time/relations before publishing a predictor. Never
  // overwrite physical event entry or accepted checkpoints with trial values.
  if (!modelEvents.restore(snapshot) || !modelEvents.restoreTime(time) ||
      !modelEvents.publish(relations)) {
    modelEventsFailed = true;
    std::cerr << "[IDA] algebraic predictor rollback failed: " << modelEvents.error() << std::endl;
    return false;
  }
  if (!success) return false;
  if (!prepared) return true;
  N_VScale(1, predicted, derivativesVector);
  // 中文：CalcIC只一致化y及状态导数，不能把事后补齐的代数切向写入IDA内部
  // 历史。使用公开ReInit安装该IVP的初猜；事件调用仅在固定点稳定后由原
  // 协调器发起，且保留同一恢复策略，不创建第二套事件／重启循环。
  // English: CalcIC cannot install a subsequently prepared algebraic tangent
  // into IDA history. ReInit supplies that IVP predictor through the public
  // API. Event installation occurs only at the existing coordinator's stable
  // commit boundary and preserves its recovery policy.
  if (simulation::getOptions().profiling) {
    std::cerr << "[ida-statistics] phase=before_predictor_install time="
              << std::setprecision(17) << time << std::endl;
    printStatistics();
  }
  if (fixedTimeExecution) fixedTimeExecution->dense.reset();
  if (IDAReInit(idaMemory, time, variablesVector, derivativesVector) != IDA_SUCCESS ||
      !setModelEventRoots())
    return false;
  if (restartRecovery.active &&
      (IDASetInitStep(idaMemory, restartRecovery.initialStep) != IDA_SUCCESS ||
       IDASetMaxStep(idaMemory, restartRecovery.currentStepLimit) != IDA_SUCCESS ||
       IDASetMaxOrd(idaMemory, restartRecovery.currentMaximumOrder) != IDA_SUCCESS))
    return false;
  return true;
}

bool IDAInstance::captureModelEventEntry(realtype time) {
  // 中文：根搜索的末次试探可能偏离返回根；保存事件入口前须在实际时刻恢复旧配置，定时事件同理。
  // Root search may leave callback arrays at its last trial rather than at the
  // returned root. Reconstruct the old configuration at the exact physical
  // entry before saving any event/candidate state. This also applies to the
  // known-time queue without an outer integrator.
  if (!modelEvents.restoreTime(time) ||
      (getAlgebraicExecution() && !solveAlgebraicAt(time)) ||
      !refreshConstraintComponents(time) ||
      !modelEvents.update(time) || !saveAcceptedConstraintCheckpoint(time)) {
    const bool restored = restoreAcceptedConstraintCheckpoint();
    modelEventsFailed = !restored;
    std::cerr << "[IDA] physical event entry could not be formed restored="
              << restored << " time=" << time << std::endl;
    return false;
  }
  currentTime = time;
  return true;
}

bool IDAInstance::performModelEvents(realtype time, const std::vector<int> &crossings) {
  if (fixedTimeExecution && fixedTimeExecution->point) fixedTimeExecution->point->certificate.reset();
  if (!modelEvents.isConfigured())
    return true;
  struct EventConsistencyScope {
    bool &active;
    bool previous;
    explicit EventConsistencyScope(bool &active) : active(active), previous(active) {
      active = true;
    }
    ~EventConsistencyScope() { active = previous; }
  } consistencyScope(modelEventConsistencyActive);
  if (!acceptedConstraintCheckpoint.valid)
    return false;
  const auto checkpoint = acceptedConstraintCheckpoint;
  struct PhysicalEntryScope {
    const AcceptedConstraintCheckpoint *&slot;
    const AcceptedConstraintCheckpoint *previous;
    PhysicalEntryScope(const AcceptedConstraintCheckpoint *&slot,
                       const AcceptedConstraintCheckpoint &entry)
        : slot(slot), previous(slot) { slot = &entry; }
    ~PhysicalEntryScope() { slot = previous; }
  } physicalEntryScope(physicalEventEntry, checkpoint);
  const auto configurations = activeConstraintStateSets;
  const auto coordinator = discontinuityCoordinator;
  const uint64_t previousEpoch = basisEpoch;
  auto rollback = [&]() {
    activeConstraintStateSets = configurations;
    bool restored = prepareConstraintComponentExecutions();
    acceptedConstraintCheckpoint = checkpoint;
    restored = restoreAcceptedConstraintCheckpoint() && restored;
    basisEpoch = previousEpoch;
    discontinuityCoordinator = coordinator;
    if (restored && getNumOfScalarEquations())
      restored = rebuildIDAAfterBasisSwitch(checkpoint.time);
    expectedConstraintFailure = true;
    modelEventsFailed = !restored;
    std::cerr << "[IDA] model event transaction failed time=" << std::setprecision(17)
              << time << " restored=" << restored << " detail=" << modelEvents.error() << std::endl;
    return false;
  };
  discontinuityCoordinator.beginPhysicalTime(time, getConstraintConfigurationSignature());
  const bool trace = std::getenv("MARCO_MODEL_EVENTS_TRACE") != nullptr;
  const auto startingIndex = discontinuityCoordinator.getSuperdenseIndex();
  std::vector<double> beforeStates, beforeDerivatives;
  if (trace && scalarVariablesNumber)
    for (uint64_t i = 0; i < scalarVariablesNumber; ++i)
      if (N_VGetArrayPointer(idVector)[i] == 1) {
        beforeStates.push_back(N_VGetArrayPointer(variablesVector)[i]);
        beforeDerivatives.push_back(N_VGetArrayPointer(derivativesVector)[i]);
      }
  bool needsConsistency = false;
  std::vector<int> directions = crossings;
  while (true) {
    ModelEventsRegistryV1::State proposed;
    if (!modelEvents.propose(time, directions, proposed))
      return rollback();
    directions.clear();
    bool changed = proposed != modelEvents.state();
    if (!changed && !needsConsistency) {
      // 中文：所有关系／basis私有试探已经稳定，才为新IVP安装一次预测。
      // 此时仍持有不可变物理入口；准备或安装失败走原事务整体恢复。
      // English: Install once after all relation/basis trials stabilize, while
      // the immutable physical entry still owns whole-transaction rollback.
      if (discontinuityCoordinator.getSuperdenseIndex() != startingIndex &&
          !installAlgebraicPredictor(time))
        return rollback();
      if (trace && discontinuityCoordinator.getSuperdenseIndex() != startingIndex) {
        auto print = [&](const char *name, const std::vector<double> &values) {
          std::cerr << " " << name << "=[";
          for (size_t i = 0; i < values.size(); ++i) {
            if (i) std::cerr << ",";
            std::cerr << std::setprecision(17) << values[i];
          }
          std::cerr << "]";
        };
        std::vector<double> afterStates, afterDerivatives;
        if (scalarVariablesNumber)
          for (uint64_t i = 0; i < scalarVariablesNumber; ++i)
            if (N_VGetArrayPointer(idVector)[i] == 1) {
              afterStates.push_back(N_VGetArrayPointer(variablesVector)[i]);
              afterDerivatives.push_back(N_VGetArrayPointer(derivativesVector)[i]);
            }
        std::cerr << "[model-events-v1-stable] time=" << std::setprecision(17) << time
                  << " superdense=" << discontinuityCoordinator.getSuperdenseIndex();
        print("states_before", beforeStates);
        print("states_after", afterStates);
        print("derivatives_before", beforeDerivatives);
        print("derivatives_after", afterDerivatives);
        std::cerr << std::endl;
      }
      return saveAcceptedConstraintCheckpoint(time);
    }
    if (changed && !modelEvents.publish(proposed))
      return rollback();
    const auto before = discontinuityCoordinator.getCurrentConfiguration();
    const auto proposedConfiguration = getConstraintConfigurationSignature();
    if (changed && discontinuityCoordinator.wouldRepeatConfiguration(proposedConfiguration))
      return rollback();
    // This is an iteration recovery point, not the physical continuity anchor.
    // A nested activation/basis request must project states from the immutable
    // entry above even after several successful private iterations.
    // 中文：此处只更新私有迭代恢复点；任何候选都不能把中间解当物理入口。
    if (!saveAcceptedConstraintCheckpoint(time))
      return rollback();
    const auto iterationBasis=basisEpoch;
    if (pendingBasisSwitch && !performPendingBasisSwitch())
      return rollback();
    bool hasPrivateCompletion = false;
    bool preparePointStart = false;
    if (continuousEventSideEntered && fixedTimeExecution && fixedTimeExecution->publication &&
        !evaluatingBasisCandidate && !pendingBasisSwitch) {
      if (!chargeRequiredPreparation(constraintComponentExecutions.size())) return rollback();
      bool complete=!constraintComponentExecutions.empty();
      for(const auto &group:constraintComponentExecutions) {
        const auto *source=group->reconstruction ? group->reconstruction->fixedExterior.source : nullptr;
        if(source && source!=fixedTimeExecution->publication.get()) return rollback();
        hasPrivateCompletion |= source!=nullptr;
        complete &= source!=nullptr;
      }
      preparePointStart=complete && iterationBasis==basisEpoch && fixedTimeExecution->point &&
          fixedTimeExecution->pointEpoch==basisEpoch;
    }
    bool restartFailed=false;
    auto consistent = [&]() {
      if(preparePointStart) {
        // 中文：先对齐原入口固定值，再更新模型，供唯一一次重启读取完整私有初猜。
        // Match the native entry's fixed values before the model update.
        // The single existing restart then reads the completed private guess.
        copyVariablesFromMARCO(variablesVector,derivativesVector);
        if(!modelEvents.update(time) ||
           !prepareFixedStatePoint(time,FixedPointPurpose::EventInitialGuess)) return false;
        if(trace) std::cerr<<"[model-events-v1-initial-guess] time="<<time
            <<" epoch="<<basisEpoch<<" iteration="<<fixedTimeExecution->eventExteriorGeneration<<'\n';
      }
      if(getNumOfScalarEquations() && !rebuildIDAAfterBasisSwitch(time)) {
        restartFailed=true;
        return false;
      }
      return makeModelEventConsistent(time);
    };
    const bool completed = hasPrivateCompletion ?
        fixedTimeExecution->atEventExterior(proposed,time,basisEpoch,consistent,preparePointStart) : consistent();
    if (!completed) {
      if(restartFailed) return rollback();
      if (pendingBasisSwitch && performPendingBasisSwitch()) {
        needsConsistency = true;
        continue;
      }
      return rollback();
    }
    needsConsistency = false;
    const auto complete = getConstraintConfigurationSignature();
    if (complete != discontinuityCoordinator.getCurrentConfiguration()) {
      SolverDiscontinuityTransaction transaction{
          SolverDiscontinuityKind::ModelEvent, 0,
          discontinuityCoordinator.getSuperdenseIndex(),
          discontinuityCoordinator.getSuperdenseIndex() + 1,
          "typed model relation fixed point"};
      if (discontinuityCoordinator.commit(transaction, complete) !=
          SolverDiscontinuityCoordinator::CommitResult::Committed)
        return rollback();
    }
    if (std::getenv("MARCO_MODEL_EVENTS_TRACE"))
      std::cerr << "[model-events-v1] time=" << std::setprecision(17) << time
                << " superdense=" << discontinuityCoordinator.getSuperdenseIndex()
                << " before=" << before << " after=" << complete << std::endl;
  }
}

bool IDAInstance::saveAcceptedConstraintCheckpoint(realtype time) {
  // 中文：checkpoint 同时保存 outer y/y'、原模型数组和 local warm start，保证
  // trial failure 后可恢复完整求解器可见状态。
  // English: A checkpoint stores outer y/y', original model arrays, and local
  // warm starts so a failed trial can restore the complete solver-visible state.
  if (constraintStateSets.empty() && constraintExecutionEpochs.empty() &&
      !modelEvents.isConfigured()) {
    return true;
  }
  if (!captureConstraintCheckpoint(time, acceptedConstraintCheckpoint)) return false;
  releaseAcceptedPreparation();
  return true;
}

bool IDAInstance::captureConstraintCheckpoint(realtype time,
    AcceptedConstraintCheckpoint &checkpoint) {
  if (scalarVariablesNumber && (!variablesVector || !derivativesVector))
    return false;
  AcceptedConstraintCheckpoint next;
  next.valid = true;
  next.time = time;
  if (scalarVariablesNumber) {
    next.variables.assign(N_VGetArrayPointer(variablesVector),
        N_VGetArrayPointer(variablesVector) + scalarVariablesNumber);
    next.derivatives.assign(N_VGetArrayPointer(derivativesVector),
        N_VGetArrayPointer(derivativesVector) + scalarVariablesNumber);
  }
  if (modelEvents.isConfigured()) {
    next.relations = modelEvents.state();
    if (!modelEvents.save(next.eventModelState)) {
      std::cerr << "[IDA] " << modelEvents.error() << std::endl;
      modelEventsFailed = true;
      return false;
    }
  }
  next.modelVariables.resize(getNumOfArrayVariables());
  for (Variable variable = 0; variable < getNumOfArrayVariables(); ++variable) {
    uint64_t declaredSize = 1;
    for (uint64_t dimension : variablesDimensions[variable])
      if (!PreparationAccounting::multiply(declaredSize, dimension, declaredSize))
        return false;
    if (declaredSize > std::numeric_limits<size_t>::max() / sizeof(realtype))
      return false;
    next.modelVariables[variable].reserve(declaredSize);
    if (!declaredSize)
      continue;
    std::vector<uint64_t> indices;
    getVariableBeginIndices(variable, indices);
    do {
      next.modelVariables[variable].push_back(
          algebraicAndStateVariablesGetters[variable](indices.data()));
    } while (advanceVariableIndices(indices, variablesDimensions[variable]));
  }
  realtype stepSize = 0;
  int order = 1;
  if (idaMemory != nullptr &&
      IDAGetCurrentStep(idaMemory, &stepSize) == IDA_SUCCESS) {
    next.stepSize = stepSize;
  }
  if (idaMemory != nullptr &&
      IDAGetCurrentOrder(idaMemory, &order) == IDA_SUCCESS) {
    next.order = order;
  }
  checkpoint = std::move(next);
  return true;
}

bool IDAInstance::projectPhysicalEventCoordinates(ConstraintSwitchScope scope,
                                                  uint64_t stateSet) {
  if (!physicalEventEntry)
    return true;
  if (!physicalEventEntry->valid ||
      physicalEventEntry->time != acceptedConstraintCheckpoint.time ||
      physicalEventEntry->modelVariables.size() != getNumOfArrayVariables())
    return false;
  std::set<Variable> coordinates;
  if (scope.kind == ConstraintSwitchScopeKind::ExecutionDomain) {
    for (const auto &descriptor : constraintExecutionEpochVariables)
      if (descriptor.domainId == scope.id && descriptor.epochId == stateSet &&
          descriptor.owner == "outer" &&
          stateVariablesMapping.count(descriptor.variable))
        coordinates.insert(descriptor.variable);
  } else {
    for (const auto &descriptor : constraintStateSetVariables)
      if (descriptor.componentId == scope.id && descriptor.stateSetId == stateSet &&
          descriptor.owner == "outer" &&
          stateVariablesMapping.count(descriptor.variable))
        coordinates.insert(descriptor.variable);
  }
  // Only physical state coordinates are anchored. Algebraic values and state
  // derivatives may legitimately change when the event equations change.
  // 中文：按注册变量身份投影新状态坐标；代数变量和导数不被整体冻结。
  for (Variable variable : coordinates) {
    std::vector<uint64_t> indices;
    getVariableBeginIndices(variable, indices);
    const auto &values = physicalEventEntry->modelVariables[variable];
    size_t scalar = 0;
    do {
      if (scalar >= values.size() || !std::isfinite(values[scalar]))
        return false;
      algebraicAndStateVariablesSetters[variable](values[scalar++], indices.data());
    } while (advanceVariableIndices(indices, variablesDimensions[variable]));
    if (scalar != values.size())
      return false;
  }
  if (scalarVariablesNumber)
    copyVariablesFromMARCO(variablesVector, derivativesVector);
  return true;
}

bool IDAInstance::restoreAcceptedConstraintCheckpoint() {
  return restoreConstraintCheckpoint(acceptedConstraintCheckpoint);
}

bool IDAInstance::restoreConstraintCheckpoint(const AcceptedConstraintCheckpoint &checkpoint) {
  if (fixedTimeExecution && fixedTimeExecution->point) fixedTimeExecution->point->certificate.reset();
  if (fixedTimeExecution) fixedTimeExecution->dense.reset();
  return loadConstraintValues(checkpoint);
}

// 中文：观测结束后恢复物理值，但保留步端求解器和事件凭据。
// Returning from an observation restores the same values as rollback,
// without discarding the endpoint's live solver and event certificates.
bool IDAInstance::loadConstraintValues(const AcceptedConstraintCheckpoint &checkpoint) {
  if (!checkpoint.valid ||
      checkpoint.variables.size() != scalarVariablesNumber ||
      checkpoint.derivatives.size() !=
          scalarVariablesNumber ||
      checkpoint.modelVariables.size() !=
          getNumOfArrayVariables()) {
    return false;
  }
  for (Variable variable = 0; variable < getNumOfArrayVariables(); ++variable) {
    // 中文：检查点须包含私有存储和热启动值；活动外层长度为零不能说明局部变量没有物理存储。
    // A checkpoint includes physical model arrays and local warm starts.
    // getVariableFlatSize describes the active OUTER vector and returns zero
    // for local owners; it is not the cardinality of their declared storage.
    size_t declaredSize = 1;
    for (uint64_t dimension : variablesDimensions[variable]) {
      if (dimension && declaredSize > std::numeric_limits<size_t>::max() / dimension)
        return false;
      declaredSize *= dimension;
    }
    if (checkpoint.modelVariables[variable].size() != declaredSize)
      return false;
  }
  if (modelEvents.isConfigured() &&
      (!modelEvents.publish(checkpoint.relations) ||
       !modelEvents.restore(checkpoint.eventModelState))) {
    modelEventsFailed = true;
    std::cerr << "[IDA] event checkpoint restore failed: " << modelEvents.error() << std::endl;
    return false;
  }
  if (modelEvents.isConfigured() && !modelEvents.restoreTime(checkpoint.time))
    return false;
  if (scalarVariablesNumber) {
  std::copy(checkpoint.variables.begin(),
            checkpoint.variables.end(),
            N_VGetArrayPointer(variablesVector));
  std::copy(checkpoint.derivatives.begin(),
            checkpoint.derivatives.end(),
            N_VGetArrayPointer(derivativesVector));
  }
  for (Variable variable = 0; variable < getNumOfArrayVariables(); ++variable) {
    if (checkpoint.modelVariables[variable].empty())
      continue;
    std::vector<uint64_t> indices;
    getVariableBeginIndices(variable, indices);
    uint64_t scalar = 0;
    do {
      if (scalar >=
          checkpoint.modelVariables[variable].size()) {
        return false;
      }
      algebraicAndStateVariablesSetters[variable](
          checkpoint.modelVariables[variable][scalar++],
          indices.data());
    } while (advanceVariableIndices(indices, variablesDimensions[variable]));
  }
  currentTime = checkpoint.time;
  return true;
}

bool IDAInstance::verifyAcceptedConstraintCheckpointRestored(
    ConstraintSwitchScope scope, uint64_t expectedStateSet,
    double &maximumDifference) {
  maximumDifference = 0;
  if (!acceptedConstraintCheckpoint.valid ||
      acceptedConstraintCheckpoint.variables.size() != scalarVariablesNumber ||
      acceptedConstraintCheckpoint.derivatives.size() !=
          scalarVariablesNumber ||
      acceptedConstraintCheckpoint.modelVariables.size() !=
          getNumOfArrayVariables()) {
    return false;
  }

  auto active = activeConstraintStateSets.find(scope.id);
  if (active == activeConstraintStateSets.end() ||
      active->second != expectedStateSet) {
    return false;
  }

  const realtype *variables = N_VGetArrayPointer(variablesVector);
  const realtype *derivatives = N_VGetArrayPointer(derivativesVector);
  for (uint64_t scalar = 0; scalar < scalarVariablesNumber; ++scalar) {
    if (!std::isfinite(variables[scalar]) ||
        !std::isfinite(derivatives[scalar])) {
      return false;
    }
    maximumDifference = std::max(
        maximumDifference,
        std::abs(variables[scalar] -
                 acceptedConstraintCheckpoint.variables[scalar]));
    maximumDifference = std::max(
        maximumDifference,
        std::abs(derivatives[scalar] -
                 acceptedConstraintCheckpoint.derivatives[scalar]));
  }

  for (Variable variable = 0; variable < getNumOfArrayVariables(); ++variable) {
    std::vector<uint64_t> indices;
    getVariableBeginIndices(variable, indices);
    uint64_t scalar = 0;
    do {
      if (scalar >=
          acceptedConstraintCheckpoint.modelVariables[variable].size()) {
        return false;
      }
      double current =
          algebraicAndStateVariablesGetters[variable](indices.data());
      double expected =
          acceptedConstraintCheckpoint.modelVariables[variable][scalar++];
      if (!std::isfinite(current)) {
        return false;
      }
      maximumDifference =
          std::max(maximumDifference, std::abs(current - expected));
    } while (advanceVariableIndices(indices, variablesDimensions[variable]));
    if (scalar != acceptedConstraintCheckpoint.modelVariables[variable].size()) {
      return false;
    }
  }

  uint64_t matchingExecutions = 0;
  for (const auto &execution : constraintComponentExecutions) {
    if (execution->switchScope && *execution->switchScope == scope) {
      ++matchingExecutions;
      if (execution->stateSetId != expectedStateSet) {
        return false;
      }
    }
  }
  uint64_t expectedExecutions = 1;
  if (scope.kind == ConstraintSwitchScopeKind::ExecutionDomain) {
    expectedExecutions = 0;
    for (const auto &[key, descriptor] : constraintExecutionEpochGroups) {
      if (descriptor.domainId == scope.id &&
          descriptor.epochId == expectedStateSet) {
        ++expectedExecutions;
      }
    }
  }
  return matchingExecutions == expectedExecutions &&
         expectedExecutions != 0 && maximumDifference == 0;
}

bool IDAInstance::rollbackConstraintStateSetSwitch(
    ConstraintSwitchScope scope, uint64_t previousStateSet) {
  // 中文：回滚不仅恢复 active ID，还重建 descriptor 布局并逐值证明 checkpoint
  // 差为零；无法证明时 fail-stop，禁止在部分切换状态上继续积分。
  // English: Rollback restores more than the active ID: it rebuilds descriptor
  // layout and proves every checkpoint value has zero difference. Failure is
  // fail-stop; integration never continues from a partially switched state.
  activeConstraintStateSets[scope.id] = previousStateSet;
  bool executionRestored = prepareConstraintComponentExecutions();
  bool checkpointRestored = restoreAcceptedConstraintCheckpoint();
  double maximumDifference = std::numeric_limits<double>::infinity();
  bool rollbackCertified =
      executionRestored && checkpointRestored &&
      verifyAcceptedConstraintCheckpointRestored(
          scope, previousStateSet, maximumDifference);
  // 中文：试探可能为候选基重建 IDA；下一候选开始前须连同模型一起恢复求解器。
  // Event trials may have rebuilt IDA to calculate consistent derivatives for
  // a candidate chart. Restore that same solver state together with its model
  // checkpoint before another candidate is evaluated.
  if (rollbackCertified && modelEventConsistencyActive && getNumOfScalarEquations())
    rollbackCertified = rebuildIDAAfterBasisSwitch(acceptedConstraintCheckpoint.time);
  if (!rollbackCertified) {
    expectedConstraintFailure = true;
    std::cerr << "stage6gd_switch_rollback_failed switch_scope="
              << (scope.kind == ConstraintSwitchScopeKind::ExecutionDomain
                      ? "execution_domain"
                      : "semantic_component")
              << " switch_id=" << scope.id
              << " checkpoint_time=" << acceptedConstraintCheckpoint.time
              << " active_state_set=" << previousStateSet
              << " execution_restored=" << (executionRestored ? 1 : 0)
              << " checkpoint_restored=" << (checkpointRestored ? 1 : 0)
              << " maximum_difference=" << maximumDifference << std::endl;
  }
  return rollbackCertified;
}

std::string IDAInstance::getConstraintConfigurationSignature() const {
  std::ostringstream stream;
  bool first = true;
  for (const auto &[componentId, stateSetId] : activeConstraintStateSets) {
    if (!first) {
      stream << ";";
    }
    first = false;
    stream << componentId << "=" << stateSetId;
  }
  if (modelEvents.isConfigured())
    stream << "|events=" << modelEvents.signature();
  return stream.str();
}

bool IDAInstance::rebuildIDAAfterBasisSwitch(realtype time) {
  // 中文：零状态固定布局只需在相同事件事务中重新求解，无积分历史可重启。
  // A fixed-layout zero-state solve has no integration history to restart.
  if (getAlgebraicExecution())
    return true;
  // 中文：状态基切换后依据新 outer layout 重建 ID vector、稀疏矩阵和线性求解器，
  // 再通过公开 IDAReInit 从 accepted time 以一阶历史重启。
  // English: After a basis switch, rebuild the ID vector, sparse matrix, and
  // linear solver from the new outer layout, then restart at accepted time via
  // public IDAReInit with first-order history.
  uint64_t newVariables = 0;
  for (Variable variable = 0; variable < getNumOfArrayVariables(); ++variable) {
    newVariables += getVariableFlatSize(variable);
  }
  uint64_t newEquations = 0;
  for (Equation equation = 0; equation < getNumOfVectorizedEquations();
       ++equation) {
    newEquations += getEquationFlatSize(equation);
  }
  if (newVariables != scalarVariablesNumber ||
      newEquations != scalarEquationsNumber ||
      newVariables != newEquations) {
    std::cerr << "stage6gc_state_set_dimension_mismatch variables="
              << newVariables << " equations=" << newEquations
              << " expected=" << scalarVariablesNumber << std::endl;
    return false;
  }

  // 中文：IDAReInit 会重置 SUNDIALS 计数；释放线性求解器或重置 IDA 前，将已完成 epoch 保存到可选诊断中。
  // IDAReInit resets the SUNDIALS counters. Preserve the completed epoch in
  // optional diagnostics before freeing its linear solver or resetting IDA.
  if (marco::runtime::simulation::getOptions().profiling && initialized &&
      getNumOfScalarEquations() != 0) {
    std::cerr << "[ida-statistics] phase=before_reinit instance=" << this
              << " epoch=" << statisticsEpoch
              << " time=" << time << std::endl;
    printStatistics();
    printConstraintExecutionStatistics("[ida-local-statistics]");
  }

  N_VConst(0, idVector);
  N_VConst(0, tolerancesVector);
  for (Variable variable = 0; variable < getNumOfArrayVariables(); ++variable) {
    if (isLocalVariable(variable)) {
      continue;
    }
    uint64_t offset = variableOffsets[variable];
    uint64_t flatSize = getVariableFlatSize(variable);
    VariableKind kind = getVariableKind(variable);
    for (uint64_t scalar = 0; scalar < flatSize; ++scalar) {
      N_VGetArrayPointer(idVector)[offset + scalar] =
          kind == VariableKind::STATE ? 1 : 0;
      N_VGetArrayPointer(tolerancesVector)[offset + scalar] =
          kind == VariableKind::STATE
              ? getOptions().absoluteTolerance
              : std::min(getOptions().maxAlgebraicAbsoluteTolerance,
                         getOptions().absoluteTolerance);
    }
  }

  copyVariablesFromMARCO(variablesVector, derivativesVector);
  // A restart with mutable roles may remap a column or a local row.
  // A fixed-role physical event changes values, not the registered CSR.
  // 动态布局重建时撤销旧着色。固定布局事件保留行列身份，不保留值。
  // An execution-domain switch consumes its pending request before restart.
  // Its committed row partition can change even without a state-set registry.
  // 执行域切换在重启前已消费请求，提交后的外层行和种子仍须重建。
  const bool remap = evaluatingBasisCandidate || pendingBasisSwitch ||
                     !constraintStateSets.empty() || !constraintExecutionEpochs.empty();
  if (remap) {
    for (auto &plan : batchJacobianFunctions)
      plan.enabled = false;
    batchPreparedAcrossFamilies = false;
  }
  rebuildJacobianMatrixStorage();
  if ((remap || directFamilies.empty()) && !prepareDirectFamilies())
    return false;

  if (linearSolver) {
    SUNLinSolFree(linearSolver);
    linearSolver = nullptr;
  }
  if (sparseMatrix) {
    SUNMatDestroy(sparseMatrix);
    sparseMatrix = nullptr;
  }
  if (fixedTimeExecution) fixedTimeExecution->dense.reset();
  if (IDAReInit(idaMemory, time, variablesVector, derivativesVector) !=
      IDA_SUCCESS) {
    std::cerr << "stage6gc_ida_reinit_failed time=" << time << std::endl;
    return false;
  }
  ++statisticsEpoch;
  epochSolveCalls = epochResidualCalls = epochJacobianCalls = 0;
  epochScalarResidualCalls = epochScalarJacobianCalls = 0;
  epochBatchResidualCalls = 0;
  epochBatchJacobianCalls = 0;
  epochBatchJacobianBaselines = 0;
  epochPreparedPrimalValues = 0;
  epochSchurJacobianCalls = epochCandidateResidualCalls = epochProbeResidualCalls = 0;

  if (!createIntegrationLinearSolver()) {
    return false;
  }
  if (IDASetErrHandlerFn(idaMemory, IDAInstance::idaErrorHandler, this) !=
      IDA_SUCCESS) {
    return false;
  }
  if (!idaSVTolerances() || !idaSetUserData() || !idaSetLinearSolver() ||
      !idaSetMaxNumSteps() || !idaSetInitialStepSize() ||
      !idaSetMinStepSize() || !idaSetMaxStepSize() ||
      !idaSetMaxErrTestFails() || !idaSetSuppressAlg() || !idaSetId() ||
      !idaSetJacobianFunction() || !idaSetMaxNonlinIters() ||
      !idaSetMaxConvFails() || !idaSetNonlinConvCoef()) {
    return false;
  }
  if (!setModelEventRoots())
    return false;
  restartRecovery = createIDARestartRecoveryState(
      acceptedConstraintCheckpoint.stepSize, timeStep,
      getOptions().initialStepSize, getOptions().minStepSize,
      getOptions().maxStepSize);
  if (!restartRecovery.active ||
      IDASetInitStep(idaMemory, restartRecovery.initialStep) != IDA_SUCCESS ||
      IDASetMaxStep(idaMemory, restartRecovery.currentStepLimit) !=
          IDA_SUCCESS ||
      IDASetMaxOrd(idaMemory, restartRecovery.currentMaximumOrder) !=
          IDA_SUCCESS) {
    std::cerr << "stage7e_ida_restart_recovery_setup_failed time=" << time
              << " accepted_step="
              << acceptedConstraintCheckpoint.stepSize << std::endl;
    return false;
  }
  currentTime = time;
  constraintProbeInternalTime = time;
  ++idaReInitCount;
  verifyFirstOrderAfterReInit = true;
  return true;
}

bool IDAInstance::advanceIDAReInitRecovery(realtype time) {
  // 中文：重启后的 step/order ramp 是显式状态机；每个 accepted step 才推进，
  // 防止一次切换后立刻恢复过大的步长和高阶历史。
  // English: Post-restart step/order ramping is an explicit state machine and
  // advances only on accepted steps, preventing an immediate return to large
  // steps and high order after a switch.
  if (!restartRecovery.active) {
    return true;
  }
  bool complete = advanceIDARestartRecoveryState(restartRecovery);
  double maximumStep = complete ? getOptions().maxStepSize
                                : restartRecovery.currentStepLimit;
  int maximumOrder = complete ? restartRecovery.targetMaximumOrder
                              : restartRecovery.currentMaximumOrder;
  if (IDASetMaxStep(idaMemory, maximumStep) != IDA_SUCCESS ||
      IDASetMaxOrd(idaMemory, maximumOrder) != IDA_SUCCESS) {
    std::cerr << "stage7e_ida_restart_recovery_failed time=" << time
              << " accepted_steps=" << restartRecovery.acceptedSteps
              << std::endl;
    return false;
  }
  if (isStage6GRuntimeProbeEnabled()) {
    std::cerr << std::setprecision(17)
              << "[stage6g-runtime-probe] basis_epoch=" << basisEpoch
              << " event=reinit_recovery time=" << time
              << " accepted_steps=" << restartRecovery.acceptedSteps
              << " maximum_order=" << maximumOrder
              << " maximum_step=" << maximumStep
              << " recovery_complete=" << (complete ? 1 : 0)
              << std::endl;
  }
  return true;
}

bool IDAInstance::performPendingBasisSwitch() {
  // 中文：切换事务固定从 accepted checkpoint 评估所有预认证候选，经 condition、
  // residual 与连续性门选出安全集合；失败候选不会污染 active layout。
  // English: The switch transaction evaluates all pre-certified candidates
  // from the accepted checkpoint and selects a safe set through condition,
  // residual, and continuity gates. Failed candidates cannot pollute the active
  // layout.
  if (!pendingBasisSwitch ||
      (constraintStateSets.empty() && constraintExecutionEpochs.empty()) ||
      isConstraintBasisSwitchDisabled()) {
    return false;
  }
  PendingBasisSwitch request = *pendingBasisSwitch;
  pendingBasisSwitch.reset();
  const bool executionEpoch =
      request.scope.kind == ConstraintSwitchScopeKind::ExecutionDomain;
  const uint64_t switchId = request.scope.id;
  const char *switchScopeName =
      executionEpoch ? "execution_domain" : "semantic_component";
  if (executionEpoch != !constraintExecutionEpochs.empty()) {
    expectedConstraintFailure = true;
    std::cerr << "stage6gd_switch_rollback_failed switch_scope="
              << switchScopeName << " switch_id=" << switchId
              << " reason=switch_scope_registry_mismatch" << std::endl;
    return false;
  }
  if (!acceptedConstraintCheckpoint.valid) {
    std::cerr << "dynamic_state_selection_required switch_scope="
              << switchScopeName << " switch_id=" << switchId
              << " time=" << request.trialTime
              << " condition=" << request.condition
              << " reason=missing_accepted_checkpoint"
              << std::endl;
    return false;
  }
  if (!restoreAcceptedConstraintCheckpoint()) {
    expectedConstraintFailure = true;
    std::cerr << "stage6gd_switch_rollback_failed switch_scope="
              << switchScopeName << " switch_id=" << switchId
              << " checkpoint_time=" << acceptedConstraintCheckpoint.time
              << " reason=initial_checkpoint_restore_failed" << std::endl;
    return false;
  }

  auto active = activeConstraintStateSets.find(switchId);
  if (active == activeConstraintStateSets.end()) {
    expectedConstraintFailure = true;
    std::cerr << "stage6gd_switch_rollback_failed switch_scope="
              << switchScopeName << " switch_id=" << switchId
              << " checkpoint_time=" << acceptedConstraintCheckpoint.time
              << " reason=active_state_set_missing" << std::endl;
    return false;
  }
  uint64_t previousStateSet = active->second;
  const std::string previousConfiguration =
      getConstraintConfigurationSignature();
  discontinuityCoordinator.beginPhysicalTime(
      acceptedConstraintCheckpoint.time, previousConfiguration);
  double checkpointDifference = std::numeric_limits<double>::infinity();
  if (!constraintStateSetRegistrationsCertified ||
      !verifyAcceptedConstraintCheckpointRestored(
          request.scope, previousStateSet, checkpointDifference)) {
    expectedConstraintFailure = true;
    std::cerr << "stage6gd_switch_rollback_failed switch_scope="
              << switchScopeName << " switch_id=" << switchId
              << " checkpoint_time=" << acceptedConstraintCheckpoint.time
              << " reason=checkpoint_verification_failed"
              << " maximum_difference=" << checkpointDifference << std::endl;
    return false;
  }

  auto solveCandidate = [&]() {
    const bool previous = evaluatingBasisCandidate;
    evaluatingBasisCandidate = true;
    int result = solveConstraintComponents(acceptedConstraintCheckpoint.time);
    // 中文：事件中状态连续而导数可变；先在候选布局重算导数，再过原残差、条件数和连续性门。
    // A model event may change physical derivatives at a continuous state.
    // Compute them in the already certified candidate layout BEFORE applying
    // the unchanged full residual/condition/continuity gates. Ordinary basis
    // requests retain their original route and candidate priority.
    if (!result && modelEventConsistencyActive && getNumOfScalarEquations() &&
        (!rebuildIDAAfterBasisSwitch(acceptedConstraintCheckpoint.time) ||
         !makeModelEventConsistent(acceptedConstraintCheckpoint.time)))
      result = -1;
    evaluatingBasisCandidate = previous;
    return result;
  };

  // 中文：候选必须重新评估完整 provenance residual roles；只看 local Newton
  // 成功或 condition 不足以证明新状态基满足原 DAE。
  // English: A candidate must re-evaluate every provenance residual role.
  // Local-Newton success or conditioning alone does not prove that the new
  // basis satisfies the original DAE.
  struct CandidateResidualCertificate {
    double position{0};
    double tangent{0};
    double highest{0};
    double support{0};
    double maximum{0};
    uint64_t positionScalars{0};
    uint64_t tangentScalars{0};
    uint64_t highestScalars{0};
    uint64_t supportScalars{0};
    bool complete{false};
  };

  auto evaluateCandidateResiduals =
      [&](ConstraintSwitchScope scope, uint64_t stateSetId,
          CandidateResidualCertificate &certificate) -> bool {
    certificate = {};
    std::map<Equation, std::string> ownedEquations;
    auto evaluate = [&](Equation equation, const std::string &role) {
      auto inserted = ownedEquations.emplace(equation, role);
      if (!inserted.second) {
        return inserted.first->second == role;
      }
      std::vector<int64_t> indices;
      getEquationBeginIndices(equation, indices);
      do {
        if (marco::runtime::simulation::getOptions().profiling)
          ++epochCandidateResidualCalls;
        double value;
        try {
          value = std::abs(residualFunctions[equation](
              acceptedConstraintCheckpoint.time, indices.data()));
        } catch (...) {
          expectedConstraintFailure = true;
          std::cerr << "stage6gd_candidate_failed equation=" << equation
                    << " kind=callback_exception" << std::endl;
          return false;
        }
        if (!std::isfinite(value)) {
          return false;
        }
        if (role == "position") {
          certificate.position = std::max(certificate.position, value);
          ++certificate.positionScalars;
        } else if (role == "tangent") {
          certificate.tangent = std::max(certificate.tangent, value);
          ++certificate.tangentScalars;
        } else if (role == "highest") {
          certificate.highest = std::max(certificate.highest, value);
          ++certificate.highestScalars;
        } else if (role == "auxiliary_support") {
          certificate.support = std::max(certificate.support, value);
          ++certificate.supportScalars;
        } else {
          return false;
        }
      } while (advanceEquationIndices(indices, equationRanges[equation]));
      return true;
    };

    if (executionEpoch) {
      for (const ConstraintExecutionEpochEquationDescriptor &descriptor :
           constraintExecutionEpochEquations) {
        if (descriptor.domainId == scope.id &&
            descriptor.epochId == stateSetId &&
            !evaluate(descriptor.equation, descriptor.role)) {
          return false;
        }
      }
    } else {
      for (const ConstraintStateSetEquationDescriptor &descriptor :
           constraintStateSetEquations) {
        if (descriptor.componentId == scope.id &&
            descriptor.stateSetId == stateSetId &&
            !evaluate(descriptor.equation, descriptor.role)) {
          return false;
        }
      }
    }

    ConstraintResidualRoleCounts expected;
    if (executionEpoch) {
      auto expectedIt = constraintExecutionEpochResidualCertificates.find(
          {scope.id, stateSetId});
      if (expectedIt == constraintExecutionEpochResidualCertificates.end()) {
        return false;
      }
      expected = expectedIt->second;
    } else {
      auto component = constraintComponents.find(scope.id);
      if (component == constraintComponents.end()) {
        return false;
      }
      expected.position = component->second.residualPositionScalars;
      expected.tangent = component->second.residualTangentScalars;
      expected.highest = component->second.residualHighestScalars;
      expected.support = component->second.residualSupportScalars;
    }
    ConstraintResidualRoleCounts observed{
        certificate.positionScalars, certificate.tangentScalars,
        certificate.highestScalars, certificate.supportScalars};
    certificate.complete =
        hasCompleteConstraintResidualCertificate(expected, observed);
    certificate.maximum =
        std::max({certificate.position, certificate.tangent,
                  certificate.highest, certificate.support});
    return certificate.complete;
  };

  // 中文：execution-domain 路径遍历编译期 transition graph 中的直接邻接
  // epochs，逐个在同一 accepted checkpoint 上评估并在候选间完整回滚。
  // English: The execution-domain path visits direct neighbors in the compiled
  // transition graph, evaluates each at the same accepted checkpoint, and
  // fully rolls back between candidates.
  if (executionEpoch) {
    auto currentEpoch = constraintExecutionEpochs.find(
        {switchId, previousStateSet});
    if (currentEpoch == constraintExecutionEpochs.end()) {
      expectedConstraintFailure = true;
      std::cerr << "stage6gd_switch_rollback_failed switch_scope="
                << switchScopeName << " switch_id=" << switchId
                << " reason=active_execution_epoch_missing" << std::endl;
      return false;
    }

    struct CandidateResult {
      uint64_t epochId{0};
      uint64_t preferDummyScalars{0};
      uint64_t defaultDummyScalars{0};
      uint64_t avoidDummyScalars{0};
      double condition{std::numeric_limits<double>::infinity()};
      double residual{std::numeric_limits<double>::infinity()};
      CandidateResidualCertificate residualCertificate;
      double stateJump{std::numeric_limits<double>::infinity()};
      double modelAdjustment{std::numeric_limits<double>::infinity()};
      Variable modelAdjustmentVariable{0};
      bool safe{false};
    };

    auto scoreEpoch = [&](ConstraintSwitchScope scope, uint64_t epochId,
                          CandidateResult &result) -> bool {
      auto candidate = constraintExecutionEpochs.find(
          {scope.id, epochId});
      if (candidate == constraintExecutionEpochs.end()) {
        return false;
      }
      result.epochId = epochId;
      result.preferDummyScalars = candidate->second.preferDummyScalars;
      result.defaultDummyScalars = candidate->second.defaultDummyScalars;
      result.avoidDummyScalars = candidate->second.avoidDummyScalars;

      std::vector<ConstraintSwitchHealthSample> healthSamples;
      for (const auto &execution : constraintComponentExecutions) {
        if (!execution->switchScope) {
          continue;
        }
        healthSamples.push_back(
            {*execution->switchScope,
             execution->applicableCondition()});
      }
      result.condition = getMaximumConstraintSwitchScopeCondition(
                             healthSamples, scope)
                             .value_or(
                                 std::numeric_limits<double>::infinity());
      if (!evaluateCandidateResiduals(scope, epochId,
                                      result.residualCertificate)) {
        return true;
      }
      result.residual = result.residualCertificate.maximum;

      result.stateJump = 0;
      std::set<Variable> outerVariables;
      for (const ConstraintExecutionEpochVariableDescriptor &descriptor :
           constraintExecutionEpochVariables) {
        if (descriptor.domainId != scope.id ||
            descriptor.epochId != epochId || descriptor.owner != "outer" ||
            (physicalEventEntry && !stateVariablesMapping.count(descriptor.variable)) ||
            !outerVariables.insert(descriptor.variable).second) {
          continue;
        }
        std::vector<uint64_t> indices;
        getVariableBeginIndices(descriptor.variable, indices);
        uint64_t scalar = 0;
        do {
          result.stateJump = std::max(
              result.stateJump,
              std::abs(algebraicAndStateVariablesGetters[descriptor.variable](
                           indices.data()) -
                       (physicalEventEntry ? *physicalEventEntry
                                           : acceptedConstraintCheckpoint)
                           .modelVariables[descriptor.variable][scalar++]));
        } while (advanceVariableIndices(
            indices, variablesDimensions[descriptor.variable]));
      }

      result.modelAdjustment = 0;
      for (Variable variable = 0; variable < getNumOfArrayVariables();
           ++variable) {
        std::vector<uint64_t> indices;
        getVariableBeginIndices(variable, indices);
        uint64_t scalar = 0;
        do {
          double adjustment = std::abs(
              algebraicAndStateVariablesGetters[variable](indices.data()) -
              acceptedConstraintCheckpoint.modelVariables[variable]
                                                       [scalar++]);
          if (adjustment > result.modelAdjustment) {
            result.modelAdjustment = adjustment;
            result.modelAdjustmentVariable = variable;
          }
        } while (advanceVariableIndices(indices,
                                        variablesDimensions[variable]));
      }
      result.safe = isSafeConstraintStateSetCandidate(
          true, result.condition, result.residual, result.stateJump);
      return true;
    };

    auto evaluateEpoch = [&](uint64_t epochId, CandidateResult &result) {
      activeConstraintStateSets[switchId] = epochId;
      if (!prepareConstraintComponentExecutions() ||
          !restoreAcceptedConstraintCheckpoint() ||
          !projectPhysicalEventCoordinates(request.scope, epochId))
        return false;
      if (solveCandidate() != 0)
        return true;
      return scoreEpoch(request.scope, epochId, result);
    };

    std::vector<CandidateResult> evaluatedCandidates;
    for (uint64_t candidateEpoch : currentEpoch->second.transitions) {
      SolverDiscontinuityTransaction transaction{
          SolverDiscontinuityKind::ConstraintBasisSwitch,
          switchId, previousStateSet, candidateEpoch,
          request.phase};
      if (discontinuityCoordinator.isRejected(transaction)) {
        continue;
      }
      CandidateResult candidate;
      bool evaluated = evaluateEpoch(candidateEpoch, candidate);
      if (isStage6GRuntimeProbeEnabled()) {
        std::cerr << std::setprecision(17)
                  << "[stage6g-runtime-probe] basis_epoch=" << basisEpoch
                  << " event=epoch_evaluated domain=" << switchId
                  << " checkpoint_time="
                  << acceptedConstraintCheckpoint.time
                  << " candidate_epoch=" << candidateEpoch
                  << " evaluated=" << (evaluated ? 1 : 0)
                  << " safe=" << (candidate.safe ? 1 : 0)
                  << " condition=" << candidate.condition
                  << " residual=" << candidate.residual
                  << " position_residual="
                  << candidate.residualCertificate.position
                  << " tangent_residual="
                  << candidate.residualCertificate.tangent
                  << " highest_residual="
                  << candidate.residualCertificate.highest
                  << " support_residual="
                  << candidate.residualCertificate.support
                  << " residual_certificate_complete="
                  << (candidate.residualCertificate.complete ? 1 : 0)
                  << " state_jump_max=" << candidate.stateJump
                  << " prefer_dummy=" << candidate.preferDummyScalars
                  << " default_dummy=" << candidate.defaultDummyScalars
                  << " avoid_dummy=" << candidate.avoidDummyScalars
                  << std::endl;
      }
      if (!evaluated || !candidate.safe) {
        discontinuityCoordinator.reject(transaction);
        if (!rollbackConstraintStateSetSwitch(request.scope,
                                              previousStateSet)) {
          return false;
        }
        if (expectedConstraintFailure)
          return false;
        continue;
      }
      evaluatedCandidates.push_back(candidate);
      if (!rollbackConstraintStateSetSwitch(request.scope,
                                            previousStateSet)) {
        return false;
      }
    }
    std::vector<ConstraintExecutionEpochCandidate> candidateScores;
    candidateScores.reserve(evaluatedCandidates.size());
    for (const CandidateResult &candidate : evaluatedCandidates) {
      candidateScores.push_back(
          {candidate.epochId, candidate.preferDummyScalars,
           candidate.defaultDummyScalars, candidate.avoidDummyScalars,
           candidate.condition, candidate.safe});
    }
    std::optional<uint64_t> selectedEpoch =
        selectConstraintExecutionEpoch(candidateScores);
    // 中文：同刻多个域可能一起失效。单域候选的全局失败只属于当时的完整
    // 配置；不能把另一域旧 chart 的失败永久归罪于这个候选。
    // English: Simultaneously invalid domains require a complete private
    // configuration trial. Preserve the original single-domain route first.
    if (!selectedEpoch && modelEventConsistencyActive &&
        activeConstraintStateSets.size() > 1) {
      const uint64_t domainsCount = activeConstraintStateSets.size();
      if (!chargeRequiredControl(domainsCount,
              domainsCount * (4 * sizeof(uint64_t) + 2 * sizeof(CandidateResult)))) {
        std::cerr << "[IDA] unsupported event configuration analysis: budget exhausted\n";
        return false;
      }
      const auto baseConfiguration = activeConstraintStateSets;
      std::vector<uint64_t> domains{switchId};
      for (const auto &[domain, epoch] : baseConfiguration)
        if (domain != switchId)
          domains.push_back(domain);
      std::vector<std::vector<uint64_t>> options;
      uint64_t configurationsCount = 1;
      for (uint64_t domain : domains) {
        auto current = constraintExecutionEpochs.find(
            {domain, baseConfiguration.at(domain)});
        if (current == constraintExecutionEpochs.end())
          return false;
        const uint64_t count = current->second.transitions.size() +
                               (domain != switchId);
        if (!count || configurationsCount >
                          std::numeric_limits<uint64_t>::max() / count ||
            !chargeRequiredControl(count, count * sizeof(uint64_t))) {
          std::cerr << "[IDA] unsupported event configuration analysis: budget exhausted\n";
          return false;
        }
        configurationsCount *= count;
        options.emplace_back();
        if (domain != switchId)
          options.back().push_back(baseConfiguration.at(domain));
        options.back().insert(options.back().end(),
                              current->second.transitions.begin(),
                              current->second.transitions.end());
      }
      if (!chargeRequiredControl(configurationsCount)) {
        std::cerr << "[IDA] unsupported event configuration analysis: budget exhausted\n";
        return false;
      }
      auto restoreConfiguration = [&]() {
        activeConstraintStateSets = baseConfiguration;
        bool restored = prepareConstraintComponentExecutions() &&
                        restoreAcceptedConstraintCheckpoint();
        for (const auto &[domain, epoch] : baseConfiguration) {
          double difference;
          restored = restored && verifyAcceptedConstraintCheckpointRestored(
              {ConstraintSwitchScopeKind::ExecutionDomain, domain}, epoch,
              difference);
        }
        if (restored && getNumOfScalarEquations())
          restored = rebuildIDAAfterBasisSwitch(acceptedConstraintCheckpoint.time);
        if (!restored)
          expectedConstraintFailure = true;
        return restored;
      };
      uint64_t checkpointScalars = 0;
      for (const auto &values : acceptedConstraintCheckpoint.modelVariables)
        checkpointScalars += values.size();
      auto trialConfiguration = [&](const std::vector<uint64_t> &epochs,
                                    std::vector<CandidateResult> &scores) {
        const uint64_t work = checkpointScalars +
            constraintExecutionEpochGroups.size() +
            constraintExecutionEpochVariables.size() +
            constraintExecutionEpochEquations.size() + domains.size();
        if (!chargeRequiredControl(work, domains.size() * sizeof(CandidateResult))) {
          std::cerr << "[IDA] unsupported event configuration analysis: budget exhausted\n";
          return false;
        }
        scores.assign(domains.size(), {});
        for (size_t i = 0; i < domains.size(); ++i)
          activeConstraintStateSets[domains[i]] = epochs[i];
        if (!prepareConstraintComponentExecutions() ||
            !restoreAcceptedConstraintCheckpoint())
          return false;
        for (size_t i = 0; i < domains.size(); ++i)
          if (!projectPhysicalEventCoordinates(
                  {ConstraintSwitchScopeKind::ExecutionDomain, domains[i]},
                  epochs[i]))
            return false;
        if (solveCandidate() != 0)
          return true; // Evaluated but unsafe, never partially published.
        for (size_t i = 0; i < domains.size(); ++i)
          if (!scoreEpoch({ConstraintSwitchScopeKind::ExecutionDomain, domains[i]},
                          epochs[i], scores[i]))
            return false;
        return true;
      };
      auto safe = [](const auto &scores) {
        return std::all_of(scores.begin(), scores.end(),
                           [](const auto &score) { return score.safe; });
      };
      auto changedOthers = [&](const auto &epochs) {
        uint64_t count = 0;
        for (size_t i = 1; i < domains.size(); ++i)
          count += epochs[i] != baseConfiguration.at(domains[i]);
        return count;
      };
      auto order = [](const CandidateResult &score) {
        return constraintExecutionEpochOrdering(
            {score.epochId, score.preferDummyScalars, score.defaultDummyScalars,
             score.avoidDummyScalars, score.condition, score.safe});
      };
      std::vector<uint64_t> bestEpochs, epochs(domains.size()), indices(domains.size());
      std::vector<CandidateResult> bestScores, scores;
      for (uint64_t candidate = 0; candidate < configurationsCount; ++candidate) {
        for (size_t i = 0; i < domains.size(); ++i)
          epochs[i] = options[i][indices[i]];
        bool evaluated = trialConfiguration(epochs, scores);
        if (!restoreConfiguration())
          return false;
        if (!evaluated || expectedConstraintFailure)
          return false;
        if (safe(scores)) {
          bool better = bestEpochs.empty() ||
                        changedOthers(epochs) < changedOthers(bestEpochs);
          if (!better && changedOthers(epochs) == changedOthers(bestEpochs))
            better = std::lexicographical_compare(scores.begin(), scores.end(),
                bestScores.begin(), bestScores.end(),
                [&](const auto &a, const auto &b) { return order(a) < order(b); });
          if (better) {
            bestEpochs = epochs;
            bestScores = scores;
          }
        }
        for (size_t i = indices.size(); i-- > 0;)
          if (++indices[i] < options[i].size())
            break;
          else
            indices[i] = 0;
      }
      if (bestEpochs.empty()) {
        std::cerr << "dynamic_state_selection_required reason=no_safe_event_configuration\n";
        return false;
      }
      if (!trialConfiguration(bestEpochs, scores) || expectedConstraintFailure ||
          !safe(scores) ||
          discontinuityCoordinator.wouldRepeatConfiguration(
              getConstraintConfigurationSignature()) ||
          (getNumOfScalarEquations() &&
           !rebuildIDAAfterBasisSwitch(acceptedConstraintCheckpoint.time))) {
        restoreConfiguration();
        return false;
      }
      SolverDiscontinuityTransaction transaction{
          SolverDiscontinuityKind::ModelEvent, 0,
          discontinuityCoordinator.getSuperdenseIndex(),
          discontinuityCoordinator.getSuperdenseIndex() + 1,
          "certified complete event/basis configuration"};
      if (discontinuityCoordinator.commit(transaction,
              getConstraintConfigurationSignature()) !=
          SolverDiscontinuityCoordinator::CommitResult::Committed) {
        restoreConfiguration();
        return false;
      }
      for (size_t i = 0; i < domains.size(); ++i)
        basisSwitchCount += bestEpochs[i] != baseConfiguration.at(domains[i]);
      ++basisEpoch; // One atomic cache/layout publication, not one per trial.
      std::cerr << "[IDA] event configuration committed domains=" << domains.size()
                << " basis_epoch=" << basisEpoch << " time="
                << std::setprecision(17) << acceptedConstraintCheckpoint.time << '\n';
      return saveAcceptedConstraintCheckpoint(acceptedConstraintCheckpoint.time);
    }
    if (!selectedEpoch) {
      std::cerr << "dynamic_state_selection_required switch_scope="
                << switchScopeName << " switch_id=" << switchId
                << " time=" << request.trialTime
                << " condition=" << request.condition
                << " reason=no_safe_execution_epoch"
                 " (no certified joint basis passes the original equations, "
                 "closure and condition checks; further joint state search is unsupported)"
              << std::endl;
      return false;
    }

    CandidateResult selected;
    if (!evaluateEpoch(*selectedEpoch, selected) || !selected.safe) {
      rollbackConstraintStateSetSwitch(request.scope,
                                       previousStateSet);
      std::cerr << "dynamic_state_selection_required switch_scope="
                << switchScopeName << " switch_id=" << switchId
                << " time=" << request.trialTime
                << " reason=selected_epoch_not_reproducible" << std::endl;
      return false;
    }
    SolverDiscontinuityTransaction selectedTransaction{
        SolverDiscontinuityKind::ConstraintBasisSwitch,
        switchId, previousStateSet, selected.epochId,
        request.phase};
    const std::string selectedConfiguration =
        getConstraintConfigurationSignature();
    if (discontinuityCoordinator.wouldRepeatConfiguration(
            selectedConfiguration)) {
      discontinuityCoordinator.reject(selectedTransaction);
      rollbackConstraintStateSetSwitch(request.scope,
                                       previousStateSet);
      std::cerr << "dynamic_state_selection_required switch_scope="
                << switchScopeName << " switch_id=" << switchId
                << " time=" << request.trialTime
                << " reason=discontinuity_configuration_cycle"
                << " superdense_index="
                << discontinuityCoordinator.getSuperdenseIndex()
                << std::endl;
      return false;
    }
    if (!rebuildIDAAfterBasisSwitch(acceptedConstraintCheckpoint.time)) {
      rollbackConstraintStateSetSwitch(request.scope,
                                       previousStateSet);
      return false;
    }
    if (discontinuityCoordinator.commit(selectedTransaction,
                                        selectedConfiguration) !=
        SolverDiscontinuityCoordinator::CommitResult::Committed) {
      rollbackConstraintStateSetSwitch(request.scope,
                                       previousStateSet);
      std::cerr << "stage7e_discontinuity_commit_failed switch_scope="
                << switchScopeName << " switch_id=" << switchId
                << " reason=configuration_cycle_after_reinit" << std::endl;
      return false;
    }
    ++basisSwitchCount;
    ++basisEpoch;
    if (!saveAcceptedConstraintCheckpoint(acceptedConstraintCheckpoint.time))
      return false;
    std::cerr << std::setprecision(17)
              << "[stage6g-runtime-probe] basis_epoch=" << basisEpoch
              << " event=execution_epoch_switched domain="
              << switchId
              << " checkpoint_time=" << currentTime
              << " from_epoch=" << previousStateSet
              << " to_epoch=" << selected.epochId
              << " condition=" << selected.condition
              << " state_jump_max=" << selected.stateJump
              << " model_adjustment_max=" << selected.modelAdjustment
              << " model_adjustment_variable="
              << selected.modelAdjustmentVariable
              << " ida_reinit_count=" << idaReInitCount
              << " superdense_index="
              << discontinuityCoordinator.getSuperdenseIndex()
              << " checkpoint_restored=1 registration_certified=1"
              << " switch_epoch_certified=1" << std::endl;
    return true;
  }

  // 中文：没有 epoch map 的旧单-component 路径仍只在已注册 standby set 中
  // 切换，并使用相同 residual/continuity/rollback 门。
  // English: Without an epoch map, the legacy single-component path still
  // switches only to a registered standby set and uses the same residual,
  // continuity, and rollback gates.
  const ConstraintStateSetDescriptor *standby = nullptr;
  for (const ConstraintStateSetDescriptor &candidate : constraintStateSets) {
    SolverDiscontinuityTransaction transaction{
        SolverDiscontinuityKind::ConstraintBasisSwitch,
        switchId, previousStateSet, candidate.stateSetId,
        request.phase};
    if (candidate.componentId != switchId ||
        candidate.stateSetId == previousStateSet ||
        discontinuityCoordinator.isRejected(transaction)) {
      continue;
    }
    standby = &candidate;
    break;
  }
  if (!standby) {
    std::cerr << "dynamic_state_selection_required switch_scope="
              << switchScopeName << " switch_id=" << switchId
              << " time=" << request.trialTime
              << " condition=" << request.condition
              << " reason=no_safe_standby" << std::endl;
    return false;
  }

  active->second = standby->stateSetId;
  if (!prepareConstraintComponentExecutions() ||
      !restoreAcceptedConstraintCheckpoint() ||
      !projectPhysicalEventCoordinates(request.scope, standby->stateSetId)) {
    rollbackConstraintStateSetSwitch(request.scope, previousStateSet);
    return false;
  }

  struct OuterStateValue {
    Variable variable;
    std::vector<uint64_t> indices;
    double value;
    std::optional<double> derivative;
    std::string name;
  };
  std::vector<OuterStateValue> standbyOuterValues;
  std::set<Variable> capturedOuterVariables;
  for (const ConstraintStateSetVariableDescriptor &descriptor :
       constraintStateSetVariables) {
    if (descriptor.componentId != switchId ||
        descriptor.stateSetId != standby->stateSetId ||
        descriptor.owner != "outer" ||
        (physicalEventEntry && !stateVariablesMapping.count(descriptor.variable)) ||
        !capturedOuterVariables.insert(descriptor.variable).second) {
      continue;
    }
    const VariableDimensions &dimensions =
        variablesDimensions[descriptor.variable];
    std::vector<uint64_t> indices;
    getVariableBeginIndices(descriptor.variable, indices);
    do {
      OuterStateValue value{descriptor.variable, indices,
                            algebraicAndStateVariablesGetters
                                [descriptor.variable](indices.data()),
                            std::nullopt, descriptor.name};
      auto state = stateVariablesMapping.find(descriptor.variable);
      if (!physicalEventEntry && state != stateVariablesMapping.end()) {
        value.derivative = derivativeVariablesGetters[state->second](
            indices.data());
      }
      standbyOuterValues.push_back(std::move(value));
    } while (advanceVariableIndices(indices, dimensions));
  }

  int localResult = solveCandidate();
  double condition = std::numeric_limits<double>::infinity();
  double residual = std::numeric_limits<double>::infinity();
  CandidateResidualCertificate residualCertificate;
  if (localResult == 0) {
    std::vector<ConstraintSwitchHealthSample> healthSamples;
    for (const auto &execution : constraintComponentExecutions) {
      if (!execution->switchScope) {
        continue;
      }
      healthSamples.push_back(
          {*execution->switchScope,
           execution->applicableCondition()});
    }
    condition = getMaximumConstraintSwitchScopeCondition(healthSamples,
                                                         request.scope)
                    .value_or(std::numeric_limits<double>::infinity());
    if (std::isfinite(condition) &&
        evaluateCandidateResiduals(request.scope, standby->stateSetId,
                                   residualCertificate)) {
      residual = residualCertificate.maximum;
    }
  }

  double maximumStateJump = 0;
  std::string maximumStateJumpVariable = "none";
  for (const OuterStateValue &value : standbyOuterValues) {
    double stateJump = std::abs(
        algebraicAndStateVariablesGetters[value.variable](value.indices.data()) -
        value.value);
    if (stateJump > maximumStateJump) {
      maximumStateJump = stateJump;
      maximumStateJumpVariable = value.name;
    }
    if (value.derivative) {
      auto state = stateVariablesMapping.find(value.variable);
      if (state == stateVariablesMapping.end()) {
        maximumStateJump = std::numeric_limits<double>::infinity();
        maximumStateJumpVariable = value.name + ".derivative";
        break;
      }
      double derivativeJump = std::abs(
          derivativeVariablesGetters[state->second](value.indices.data()) -
          *value.derivative);
      if (derivativeJump > maximumStateJump) {
        maximumStateJump = derivativeJump;
        maximumStateJumpVariable = value.name + ".derivative";
      }
    }
  }

  double maximumModelAdjustment = 0;
  Variable maximumModelAdjustmentVariable = 0;
  for (Variable variable = 0; variable < getNumOfArrayVariables(); ++variable) {
    std::vector<uint64_t> indices;
    getVariableBeginIndices(variable, indices);
    uint64_t scalar = 0;
    do {
      double adjustment = std::abs(
          algebraicAndStateVariablesGetters[variable](indices.data()) -
          acceptedConstraintCheckpoint.modelVariables[variable][scalar++]);
      if (adjustment > maximumModelAdjustment) {
        maximumModelAdjustment = adjustment;
        maximumModelAdjustmentVariable = variable;
      }
    } while (advanceVariableIndices(indices, variablesDimensions[variable]));
  }

  if (isStage6GRuntimeProbeEnabled()) {
    std::cerr << std::setprecision(17)
              << "[stage6g-runtime-probe] basis_epoch=" << basisEpoch
              << " event=standby_evaluated component=" << switchId
              << " checkpoint_time=" << acceptedConstraintCheckpoint.time
              << " candidate_state_set=" << standby->stateSetId
              << " condition=" << condition << " residual=" << residual
              << " position_residual=" << residualCertificate.position
              << " tangent_residual=" << residualCertificate.tangent
              << " highest_residual=" << residualCertificate.highest
              << " support_residual=" << residualCertificate.support
              << " residual_certificate_complete="
              << (residualCertificate.complete ? 1 : 0)
              << " state_jump_max=" << maximumStateJump
              << " state_jump_variable=" << maximumStateJumpVariable
              << " model_adjustment_max=" << maximumModelAdjustment
              << " model_adjustment_variable="
              << maximumModelAdjustmentVariable
              << std::endl;
  }
  if (!isSafeConstraintStateSetCandidate(localResult == 0, condition,
                                         residual, maximumStateJump)) {
    SolverDiscontinuityTransaction transaction{
        SolverDiscontinuityKind::ConstraintBasisSwitch,
        switchId, previousStateSet, standby->stateSetId,
        request.phase};
    discontinuityCoordinator.reject(transaction);
    bool rollbackCertified =
        rollbackConstraintStateSetSwitch(request.scope,
                                         previousStateSet);
    std::cerr << "dynamic_state_selection_required switch_scope="
              << switchScopeName << " switch_id=" << switchId
              << " time=" << request.trialTime
              << " condition=" << request.condition
              << " standby_condition=" << condition
              << " standby_residual=" << residual
              << " standby_state_jump=" << maximumStateJump
              << " checkpoint_restored=" << (rollbackCertified ? 1 : 0)
              << " reason=no_safe_standby" << std::endl;
    return false;
  }

  SolverDiscontinuityTransaction selectedTransaction{
      SolverDiscontinuityKind::ConstraintBasisSwitch,
      switchId, previousStateSet, standby->stateSetId,
      request.phase};
  const std::string selectedConfiguration =
      getConstraintConfigurationSignature();
  if (discontinuityCoordinator.wouldRepeatConfiguration(
          selectedConfiguration)) {
    discontinuityCoordinator.reject(selectedTransaction);
    bool rollbackCertified = rollbackConstraintStateSetSwitch(
        request.scope, previousStateSet);
    std::cerr << "dynamic_state_selection_required switch_scope="
              << switchScopeName << " switch_id=" << switchId
              << " time=" << request.trialTime
              << " reason=discontinuity_configuration_cycle"
              << " superdense_index="
              << discontinuityCoordinator.getSuperdenseIndex()
              << " checkpoint_restored="
              << (rollbackCertified ? 1 : 0) << std::endl;
    return false;
  }

  if (!rebuildIDAAfterBasisSwitch(acceptedConstraintCheckpoint.time)) {
    return false;
  }
  if (discontinuityCoordinator.commit(selectedTransaction,
                                      selectedConfiguration) !=
      SolverDiscontinuityCoordinator::CommitResult::Committed) {
    rollbackConstraintStateSetSwitch(request.scope, previousStateSet);
    std::cerr << "stage7e_discontinuity_commit_failed switch_scope="
              << switchScopeName << " switch_id=" << switchId
              << " reason=configuration_cycle_after_reinit" << std::endl;
    return false;
  }
  ++basisSwitchCount;
  ++basisEpoch;
  if (!saveAcceptedConstraintCheckpoint(acceptedConstraintCheckpoint.time))
    return false;
  std::cerr << std::setprecision(17)
            << "[stage6g-runtime-probe] basis_epoch=" << basisEpoch
            << " event=basis_switched component=" << switchId
            << " checkpoint_time=" << currentTime
            << " from_state_set=" << previousStateSet
            << " to_state_set=" << standby->stateSetId
            << " condition=" << condition
            << " state_jump_max=" << maximumStateJump
            << " state_jump_variable=" << maximumStateJumpVariable
            << " model_adjustment_max=" << maximumModelAdjustment
            << " model_adjustment_variable="
            << maximumModelAdjustmentVariable
            << " ida_reinit_count=" << idaReInitCount
            << " superdense_index="
            << discontinuityCoordinator.getSuperdenseIndex()
            << " checkpoint_restored=1"
            << " registration_certified="
            << (constraintStateSetRegistrationsCertified ? 1 : 0)
            << " switch_epoch_certified=1" << std::endl;
  return true;
}

void IDAInstance::idaErrorHandler(int errorCode, const char *module,
                                  const char *function, char *message,
                                  void *userData) {
  auto *instance = static_cast<IDAInstance *>(userData);
  if (instance &&
      shouldSuppressIDAError(errorCode, instance->pendingBasisSwitch.has_value(),
                             instance->expectedConstraintFailure)) {
    return;
  }
  std::cerr << "[IDA ERROR] " << (module ? module : "IDA") << "::"
            << (function ? function : "unknown") << " code=" << errorCode
            << " " << (message ? message : "") << std::endl;
}

Variable IDAInstance::addAlgebraicVariable(uint64_t rank,
                                           const uint64_t *dimensions,
                                           VariableGetter getterFunction,
                                           VariableSetter setterFunction,
                                           const char *name) {
  if (marco::runtime::simulation::getOptions().debug) {
    std::cerr << "[IDA] Adding algebraic variable";

    if (name != nullptr) {
      std::cerr << " \"" << name << "\"";
    }

    std::cerr << std::endl;
  }

  // 中文：登记偏移与形状，使生成代码和求解器按相同坐标定位变量。
  // Add variable offset and dimensions.
  assert(variableOffsets.size() == variablesDimensions.size() + 1);

  VariableDimensions varDimension(rank);
  uint64_t flatSize = 1;

  for (uint64_t i = 0; i < rank; ++i) {
    flatSize *= dimensions[i];
    varDimension[i] = dimensions[i];
  }

  variablesDimensions.push_back(std::move(varDimension));

  size_t offset = variableOffsets.back();
  variableOffsets.push_back(offset + flatSize);

  // 中文：两个方向的访问器必须对应同一物理存储。
  // Store the getter and setter functions.
  algebraicAndStateVariablesGetters.push_back(getterFunction);
  algebraicAndStateVariablesSetters.push_back(setterFunction);
  variableNominalGetters.push_back(nullptr);

  // Return the index of the variable.
  Variable id = getNumOfArrayVariables() - 1;

  if (marco::runtime::simulation::getOptions().debug) {
    std::cerr << "  - ID: " << id << std::endl;
    std::cerr << "  - Rank: " << rank << std::endl;
    std::cerr << "  - Dimensions: [";

    for (uint64_t i = 0; i < rank; ++i) {
      if (i != 0) {
        std::cerr << ",";
      }

      std::cerr << dimensions[i];
    }

    std::cerr << "]" << std::endl;
    std::cerr << "  - Getter function address: "
              << reinterpret_cast<void *>(getterFunction) << std::endl;
    std::cerr << "  - Setter function address: "
              << reinterpret_cast<void *>(setterFunction) << std::endl;
  }

  return id;
}

bool IDAInstance::setVariableNominal(
    Variable variable, VariableGetter nominalGetterFunction) {
  if (nominalGetterFunction == nullptr ||
      variable >= variableNominalGetters.size()) {
    return false;
  }
  variableNominalGetters[variable] = nominalGetterFunction;
  return true;
}

Variable IDAInstance::addStateVariable(uint64_t rank,
                                       const uint64_t *dimensions,
                                       VariableGetter stateGetterFunction,
                                       VariableSetter stateSetterFunction,
                                       VariableGetter derivativeGetterFunction,
                                       VariableSetter derivativeSetterFunction,
                                       const char *name) {
  if (marco::runtime::simulation::getOptions().debug) {
    std::cerr << "[IDA] Adding state variable";

    if (name != nullptr) {
      std::cerr << " \"" << name << "\"";
    }

    std::cerr << std::endl;
  }

  assert(variableOffsets.size() == getNumOfArrayVariables() + 1);

  // 中文：状态量与代数量共享扁平坐标空间，登记时保留原数组形状。
  // Add variable offset and dimensions.
  VariableDimensions variableDimensions(rank);
  uint64_t flatSize = 1;

  for (uint64_t i = 0; i < rank; ++i) {
    flatSize *= dimensions[i];
    variableDimensions[i] = dimensions[i];
  }

  variablesDimensions.push_back(variableDimensions);

  // 中文：每个状态数组在扁平布局中只有一个起点。
  // Store the position of the start of the flattened array.
  uint64_t offset = variableOffsets.back();
  variableOffsets.push_back(offset + flatSize);

  // 中文：状态访问器与下方的导数访问器按相同坐标配对。
  // Store the getter and setter functions for the state variable.
  algebraicAndStateVariablesGetters.push_back(stateGetterFunction);
  algebraicAndStateVariablesSetters.push_back(stateSetterFunction);
  variableNominalGetters.push_back(nullptr);

  // 中文：状态导数有独立存储，不能复用值访问器。
  // Store the getter and setter functions for the derivative variable.
  derivativeVariablesGetters.push_back(derivativeGetterFunction);
  derivativeVariablesSetters.push_back(derivativeSetterFunction);

  // Return the index of the variable.
  Variable id = getNumOfArrayVariables() - 1;
  stateVariablesMapping[id] = derivativeVariablesGetters.size() - 1;

  if (marco::runtime::simulation::getOptions().debug) {
    std::cerr << "  - ID: " << id << std::endl;
    std::cerr << "  - Rank: " << rank << std::endl;
    std::cerr << "  - Dimensions: [";

    for (uint64_t i = 0; i < rank; ++i) {
      if (i != 0) {
        std::cerr << ",";
      }

      std::cerr << dimensions[i];
    }

    std::cerr << "]" << std::endl;
    std::cerr << "  - State variable getter function address: "
              << reinterpret_cast<void *>(stateGetterFunction) << std::endl;
    std::cerr << "  - State variable setter function address: "
              << reinterpret_cast<void *>(stateSetterFunction) << std::endl;
    std::cerr << "  - Derivative variable getter function address: "
              << reinterpret_cast<void *>(derivativeGetterFunction)
              << std::endl;
    std::cerr << "  - Derivative variable setter function address: "
              << reinterpret_cast<void *>(derivativeSetterFunction)
              << std::endl;
  }

  return id;
}

Equation IDAInstance::addEquation(const int64_t *ranges, uint64_t equationRank,
                                  const char *stringRepresentation) {
  if (marco::runtime::simulation::getOptions().debug) {
    std::cerr << "[IDA] Adding equation";

    if (stringRepresentation != nullptr) {
      std::cerr << " \"" << stringRepresentation << "\"";
    }

    std::cerr << std::endl;
  }

  // 中文：每个索引轴的起止位置共同定义方程的实际行域。
  // Add the start and end dimensions of the current equation.
  MultidimensionalRange eqRanges = {};
  uint64_t flatSize = 1;

  for (size_t i = 0, e = equationRank * 2; i < e; i += 2) {
    int64_t begin = ranges[i];
    int64_t end = ranges[i + 1];
    eqRanges.push_back({begin, end});
    flatSize *= end - begin;
  }

  equationRanges.push_back(eqRanges);
  size_t offset = equationOffsets.back();
  equationOffsets.push_back(offset + flatSize);

  // Return the index of the equation.
  Equation id = getNumOfVectorizedEquations() - 1;

  if (marco::runtime::simulation::getOptions().debug) {
    std::cerr << "  - ID: " << id << std::endl;
    std::cerr << "  - Rank: " << equationRank << std::endl;
    std::cerr << "  - Ranges: [";

    for (uint64_t i = 0; i < equationRank; ++i) {
      if (i != 0) {
        std::cerr << ",";
      }

      std::cerr << "[" << ranges[i * 2] << "," << (ranges[i * 2 + 1] - 1)
                << "]";
    }

    std::cerr << "]" << std::endl;
  }

  return id;
}

void IDAInstance::addVariableAccess(Equation equation, Variable variable,
                                    AccessFunction accessFunction) {
  invalidateScalarPolynomial(equation);
  invalidateBatchJacobian(equation);
  if (marco::runtime::simulation::getOptions().debug) {
    std::cerr << "[IDA] Adding access information" << std::endl;
    std::cerr << "  - Equation: " << equation << std::endl;
    std::cerr << "  - Variable: " << variable << std::endl;
    std::cerr << "  - Access function address: "
              << reinterpret_cast<void *>(accessFunction) << std::endl;
  }

  assert(equation < getNumOfVectorizedEquations());
  assert(variable < getNumOfArrayVariables());

  precomputedAccesses = true;

  if (variableAccesses.size() <= (size_t)equation) {
    variableAccesses.resize(equation + 1);
  }

  auto &varAccessList = variableAccesses[equation];
  varAccessList.emplace_back(variable, accessFunction);
}

void IDAInstance::addVariableRangeAccess(Equation equation, Variable variable,
                                         const int64_t *ranges,
                                         uint64_t rank) {
  invalidateScalarPolynomial(equation);
  invalidateBatchJacobian(equation);
  assert(equation < getNumOfVectorizedEquations());
  assert(variable < getNumOfArrayVariables());

  MultidimensionalRange accessRange;
  accessRange.reserve(rank);
  for (uint64_t dimension = 0; dimension < rank; ++dimension) {
    accessRange.push_back(
        Range{ranges[dimension * 2], ranges[dimension * 2 + 1]});
  }

  precomputedAccesses = true;
  if (variableRangeAccesses.size() <= static_cast<size_t>(equation)) {
    variableRangeAccesses.resize(equation + 1);
  }
  variableRangeAccesses[equation].emplace_back(variable,
                                               std::move(accessRange));
}

void IDAInstance::setResidualFunction(Equation equation,
                                      ResidualFunction residualFunction) {
  invalidateScalarPolynomial(equation);
  invalidateBatchJacobian(equation);
  if (marco::runtime::simulation::getOptions().debug) {
    std::cerr << "[IDA] Setting residual function for equation " << equation
              << ". Address: " << reinterpret_cast<void *>(residualFunction)
              << std::endl;
  }

  if (residualFunctions.size() <= equation) {
    residualFunctions.resize(equation + 1, nullptr);
  }

  residualFunctions[equation] = residualFunction;
  // 中文：标量定义替换后，其可选编译批量定义立即失效。
  // Replacing the scalar definition invalidates its optional compiled batch.
  if (equation < batchResidualFunctions.size()) {
    if (initialized && batchResidualFunctions[equation].function)
      batchResidualRegistrationValid = false;
    batchResidualFunctions[equation] = {};
  }
}

void IDAInstance::invalidateScalarPolynomial(Equation equation) {
  if (scalarPolynomials.erase(equation) && initialized) {
    // 中文：活动组件 solver 保留注册时的回调绑定，定义改变后不能继承旧执行的多项式证明。
    //       初始化前丢弃可选证明即可；初始化后必须在执行失效绑定回调之前停止。
    // Active component solvers retain callback bindings from registration.
    // A changed definition cannot inherit that execution's polynomial proof.
    // Before initialization, discarding this optional proof is sufficient;
    // after initialization, stop before executing the stale bound callbacks.
    scalarPolynomialRegistrationValid = false;
  }
}

bool IDAInstance::setScalarPolynomialV1(
    Equation equation, Variable matched, uint64_t numVariables,
    const uint64_t *variables, uint64_t numTerms,
    const uint64_t *linear, const uint64_t *squared) {
  auto invalid = [&] { scalarPolynomialRegistrationValid = false; return false; };
  if (initialized || equation >= getNumOfVectorizedEquations() ||
      getDeclaredEquationFlatSize(equation) != 1 || !numVariables ||
      numVariables > 64 || !variables || !numTerms || numTerms > 256 ||
      !linear || !squared || scalarPolynomials.count(equation)) return invalid();
  bool hasMatched = false;
  for (uint64_t i = 0; i < numVariables; ++i) {
    if (variables[i] >= getNumOfArrayVariables() ||
        getVariableFlatSize(variables[i]) != 1) return invalid();
    hasMatched |= variables[i] == matched;
    for (uint64_t j = 0; j < i; ++j)
      if (variables[j] == variables[i]) return invalid();
  }
  if (!hasMatched) return invalid();
  const uint64_t whole = numVariables == 64 ? ~uint64_t(0)
                                           : (uint64_t(1) << numVariables) - 1;
  for (uint64_t i = 0; i < numTerms; ++i)
    if ((linear[i] & squared[i]) || ((linear[i] | squared[i]) & ~whole))
      return invalid();
  if (!scalarPolynomialLimitRead) {
    scalarPolynomialLimitRead = true;
    if (const char *text = std::getenv("MARCO_C2_BLOCK_WORK_LIMIT")) {
      char *end = nullptr;
      auto limit = std::strtoull(text, &end, 10);
      if (end == text || *end || *text == '-') limit = 0;
      scalarPolynomialBudget.work =
          std::min<uint64_t>(scalarPolynomialBudget.work, limit);
    }
  }
  const uint64_t work = numVariables * numVariables + 2 * numTerms + 1;
  const uint64_t bytes = sizeof(ScalarPolynomialDescriptorV1) + 128 +
      numVariables * sizeof(Variable) + numTerms * sizeof(kinsol::ScalarBlockPlan::Term);
  if (work > scalarPolynomialBudget.work || bytes > scalarPolynomialBudget.storage)
    return true;
  scalarPolynomialBudget.work -= work;
  scalarPolynomialBudget.storage -= bytes;
  ScalarPolynomialDescriptorV1 descriptor;
  descriptor.matched = matched;
  descriptor.variables.assign(variables, variables + numVariables);
  descriptor.terms.reserve(numTerms);
  for (uint64_t i = 0; i < numTerms; ++i)
    descriptor.terms.push_back({linear[i], squared[i]});
  scalarPolynomials.emplace(equation, std::move(descriptor));
  return true;
}

bool IDAInstance::setScalarExplicitV1(Equation equation, Variable matched,
                                    ResidualFunction function) {
  auto invalid = [&] { scalarPolynomialRegistrationValid = false; return false; };
  if (initialized || !function || equation >= getNumOfVectorizedEquations() ||
      getDeclaredEquationFlatSize(equation) != 1 ||
      matched >= getNumOfArrayVariables() || getVariableFlatSize(matched) != 1)
    return invalid();
  auto found = scalarPolynomials.find(equation);
  // 中文：可选证明构造可能耗尽预算；没有证明就不能显式执行，应保留完整原 solver。
  // Optional proof construction can exhaust its budget. No proof means no
  // explicit execution; retain the complete original solver in that case.
  if (found == scalarPolynomials.end()) return true;
  auto &proof = found->second;
  if (proof.matched != matched || proof.explicitValue) return invalid();
  auto position = std::find(proof.variables.begin(), proof.variables.end(), matched);
  if (position == proof.variables.end()) return invalid();
  auto mask = uint64_t(1) << std::distance(proof.variables.begin(), position);
  for (const auto &term : proof.terms)
    if (term.squared & mask) return invalid();
  if (proof.terms.size() + 1 > scalarPolynomialBudget.work) return true;
  scalarPolynomialBudget.work -= proof.terms.size() + 1;
  proof.explicitValue = function;
  return true;
}

void IDAInstance::addJacobianFunction(Equation equation, Variable variable,
                                      JacobianFunction jacobianFunction,
                                      uint64_t numOfSeeds,
                                      uint64_t *seedSizes) {
  if (equation < jacobianFunctions.size() &&
      jacobianFunctions[equation].independentSeeds.count(variable))
    jacobianRegistrationValid = false;
  invalidateScalarPolynomial(equation);
  invalidateBatchJacobian(equation);
  if (marco::runtime::simulation::getOptions().debug) {
    std::cerr << "[IDA] Setting jacobian function for equation " << equation
              << " and variable " << variable << "\n"
              << "  - Address: " << reinterpret_cast<void *>(jacobianFunction)
              << "\n"
              << "  - Number of seeds : " << numOfSeeds;

    if (numOfSeeds != 0) {
      std::cerr << "\n" << "  - Seed sizes: ";

      for (uint64_t i = 0; i < numOfSeeds; ++i) {
        if (i != 0) {
          std::cerr << ", ";
        }

        std::cerr << seedSizes[i];
      }
    }

    std::cerr << std::endl;
  }

  if (jacobianFunctions.size() <= equation) {
    uint64_t count = equation + 1, capacity = 0, bytes = 0;
    // Precharge a conservative bound on the actual vector growth and moves.
    // The per-family seed map is stored inline in that existing directory.
    // 中文：扩展目录先收费，计入真实行载体／增长搬移，不借可选batch额度。
    if (!count ||
        (count > jacobianFunctions.capacity() &&
         (!PreparationAccounting::multiply(jacobianFunctions.capacity(), 2, capacity) ||
          !PreparationAccounting::multiply(std::max(count, capacity),
                                           sizeof(JacobianEquationCallbacks), bytes))) ||
        !chargeRequiredPreparation(count + jacobianFunctions.size(), bytes)) {
      jacobianRegistrationValid = false;
      std::cerr << "resource_limit: Jacobian equation directory preparation\n";
      return;
    }
    try {
      jacobianFunctions.resize(count, {});
    } catch (const std::exception &) {
      jacobianRegistrationValid = false;
      std::cerr << "resource_limit: Jacobian equation directory allocation\n";
      return;
    }
  }

  if (jacobianFunctions[equation].size() <= variable) {
    jacobianFunctions[equation].resize(
        variable + 1, std::make_pair(nullptr, std::vector<uint64_t>{}));
  }

  jacobianFunctions[equation][variable].first = jacobianFunction;
  jacobianFunctions[equation][variable].second.resize(numOfSeeds);

  for (uint64_t i = 0; i < numOfSeeds; ++i) {
    assert(seedSizes[i] != 0);
    jacobianFunctions[equation][variable].second[i] = seedSizes[i];
  }
}

bool IDAInstance::initialize() {
  if (outputMode() == OutputMode::Interpolated && forceFullPublication()) {
    std::cerr << "[IDA] interpolated output conflicts with MARCO_IDA_FULL_PUBLICATION\n";
    return false;
  }
  // 中文：初始化顺序是 registration contract、execution layout、IDA vectors/
  // callbacks；任何证书失败都发生在可执行 solver 状态被部分创建之前。
  // English: Initialization orders registration contract, execution layout,
  // and IDA vectors/callbacks so certificate failures occur before a partially
  // executable solver state is exposed.
  assert(!initialized && "The IDA instance has already been initialized");
  if (!validateJacobianSeedRegistrations())
    return false;
  if (!modelEventsRegistrationValid || modelEventsFailed)
    return false;

  if (!scalarPolynomialRegistrationValid) {
    std::cerr << "[IDA] Invalid V1 scalar polynomial registration" << std::endl;
    return false;
  }
  if (!batchResidualRegistrationValid || !jacobianRegistrationValid) {
    std::cerr << "[IDA] Invalid V1 batch callback registration" << std::endl;
    return false;
  }
  for (size_t equation = 0; equation < batchResidualFunctions.size(); ++equation)
    if (batchResidualFunctions[equation].function &&
        (equation >= residualFunctions.size() || !residualFunctions[equation])) {
      std::cerr << "[IDA] V1 batch residual requires its scalar callback"
                << std::endl;
      return false;
    }

  if (!std::isfinite(startTime) || !std::isfinite(endTime) ||
      endTime < startTime ||
      (getOptions().equidistantTimeGrid &&
       (!std::isfinite(timeStep) || timeStep <= 0))) {
    std::cerr << "[IDA] Invalid simulation interval or output time step"
              << std::endl;
    return false;
  }

  if (getStage6GRuntimeProbeMode() == Stage6GRuntimeProbeMode::Invalid) {
    std::cerr << "[stage6g-runtime-probe] error=invalid_probe_mode expected="
                 "summary|trace"
              << std::endl;
    return false;
  }

  for (const ConstraintEquationDescriptor &descriptor : constraintEquations) {
    if (constraintComponents.find(descriptor.componentId) ==
            constraintComponents.end() ||
        descriptor.equation >= getNumOfVectorizedEquations()) {
      std::cerr << "[stage6g-runtime-probe] error=invalid_equation_descriptor"
                << std::endl;
      return false;
    }
  }
  for (const ConstraintVariableDescriptor &descriptor : constraintVariables) {
    if (constraintComponents.find(descriptor.componentId) ==
            constraintComponents.end() ||
        descriptor.variable >= getNumOfArrayVariables()) {
      std::cerr << "[stage6g-runtime-probe] error=invalid_variable_descriptor"
                << std::endl;
      return false;
    }
  }
  if (!validateConstraintStateSetRegistrations()) {
    return false;
  }

  const bool runtimeProbe = isRuntimeIDAProbeEnabled();
  auto initializationStart = std::chrono::steady_clock::now();

  if (marco::runtime::simulation::getOptions().debug) {
    std::cerr << "[IDA] Performing initialization" << std::endl;
  }

  // 中文：只有 registration contract 成功后才创建 memory pool、active
  // execution runtimes 和 SUNDIALS objects，避免错误模型留下半初始化资源。
  // English: Create the memory pool, active execution runtimes, and SUNDIALS
  // objects only after the registration contract succeeds, avoiding partially
  // initialized resources for malformed models.
  memoryPoolId = MemoryPoolManager::getInstance().create();
  currentTime = startTime;
  constraintProbeInternalTime = startTime;

  if (!prepareConstraintComponentExecutions()) {
    return false;
  }

  // 中文：求解向量的长度按活动标量坐标计量。
  // Compute the number of scalar variables.
  scalarVariablesNumber = 0;

  for (Variable var = 0, e = getNumOfArrayVariables(); var < e; ++var) {
    scalarVariablesNumber += getVariableFlatSize(var);
  }

  // 中文：展开方程后才可核对标量系统是否为方阵。
  // Compute the number of scalar equations.
  scalarEquationsNumber = 0;

  for (Equation eq = 0, e = getNumOfVectorizedEquations(); eq < e; ++eq) {
    scalarEquationsNumber += getEquationFlatSize(eq);
  }

  assert(getNumOfScalarVariables() == getNumOfScalarEquations() &&
         "Unbalanced system");

  if (runtimeProbe) {
    std::cerr << "[ida-runtime-probe] initialize begin scalar_equations="
              << scalarEquationsNumber
              << " scalar_variables=" << scalarVariablesNumber
              << " vectorized_equations=" << getNumOfVectorizedEquations()
              << std::endl;
  }

  if (scalarEquationsNumber == 0) {
    // 中文：外层积分器可能为空，但认证局部约束仍依赖时间；通过既有局部 solver 完成初始化。
    // The outer integrator may be empty while certified local constraints
    // still depend on time. Initialize them with the existing local solver.
    if (!refreshConstraintComponents(startTime))
      return false;
    if (modelEvents.isConfigured() &&
        (!modelEvents.update(startTime) || !modelEvents.initialize(startTime)))
      return false;
    initialized = true;
    return saveAcceptedConstraintCheckpoint(startTime);
  }

  // 中文：由实例持有后续向量和求解器共享的上下文。
  // Create the SUNDIALS context.
#if SUNDIALS_VERSION_MAJOR >= 7
  if (SUNContext_Create(comm, &ctx) != 0) {
    return false;
  }
#elif SUNDIALS_VERSION_MAJOR >= 6
  if (SUNContext_Create(nullptr, &ctx) != 0) {
    return false;
  }
#endif

  // 中文：变量向量使用已核实的标量布局。
  // Create and initialize the variables vector.
#if SUNDIALS_VERSION_MAJOR >= 6
  variablesVector =
      N_VNew_Serial(static_cast<sunindextype>(scalarVariablesNumber), ctx);
#else
  variablesVector =
      N_VNew_Serial(static_cast<sunindextype>(scalarVariablesNumber));
#endif

  assert(
      checkAllocation(static_cast<void *>(variablesVector), "N_VNew_Serial"));

  for (uint64_t i = 0; i < scalarVariablesNumber; ++i) {
    N_VGetArrayPointer(variablesVector)[i] = 0;
  }

  // 中文：导数向量与变量向量按同一标量位置对应。
  // Create and initialize the derivatives vector.
#if SUNDIALS_VERSION_MAJOR >= 6
  derivativesVector =
      N_VNew_Serial(static_cast<sunindextype>(scalarVariablesNumber), ctx);
#else
  derivativesVector =
      N_VNew_Serial(static_cast<sunindextype>(scalarVariablesNumber));
#endif

  assert(
      checkAllocation(static_cast<void *>(derivativesVector), "N_VNew_Serial"));

  for (uint64_t i = 0; i < scalarVariablesNumber; ++i) {
    N_VGetArrayPointer(derivativesVector)[i] = 0;
  }

  // 中文：角色向量决定初值一致化时各坐标可修正的分量。
  // Create and initialize the IDs vector.
#if SUNDIALS_VERSION_MAJOR >= 6
  idVector =
      N_VNew_Serial(static_cast<sunindextype>(scalarVariablesNumber), ctx);
#else
  idVector = N_VNew_Serial(static_cast<sunindextype>(scalarVariablesNumber));
#endif

  assert(checkAllocation(static_cast<void *>(idVector), "N_VNew_Serial"));

  for (Variable var = 0; var < getNumOfArrayVariables(); ++var) {
    if (isLocalVariable(var)) {
      continue;
    }
    VariableKind variableKind = getVariableKind(var);
    uint64_t arrayOffset = variableOffsets[var];
    uint64_t flatSize = getVariableFlatSize(var);

    for (uint64_t scalarOffset = 0; scalarOffset < flatSize; ++scalarOffset) {
      uint64_t offset = arrayOffset + scalarOffset;

      if (variableKind == VariableKind::ALGEBRAIC) {
        N_VGetArrayPointer(idVector)[offset] = 0;
      } else if (variableKind == VariableKind::STATE) {
        N_VGetArrayPointer(idVector)[offset] = 1;
      }
    }
  }

  // 中文：按坐标保留绝对容差，供后续名义量缩放使用。
  // Create and initialize the tolerances vector.
#if SUNDIALS_VERSION_MAJOR >= 6
  tolerancesVector =
      N_VNew_Serial(static_cast<sunindextype>(scalarVariablesNumber), ctx);
#else
  tolerancesVector =
      N_VNew_Serial(static_cast<sunindextype>(scalarVariablesNumber));
#endif

  assert(
      checkAllocation(static_cast<void *>(tolerancesVector), "N_VNew_Serial"));

  for (Variable var = 0; var < getNumOfArrayVariables(); ++var) {
    VariableKind variableKind = getVariableKind(var);
    uint64_t arrayOffset = variableOffsets[var];
    uint64_t flatSize = getVariableFlatSize(var);

    for (uint64_t scalarOffset = 0; scalarOffset < flatSize; ++scalarOffset) {
      uint64_t offset = arrayOffset + scalarOffset;

      if (variableKind == VariableKind::ALGEBRAIC) {
        N_VGetArrayPointer(tolerancesVector)[offset] =
            std::min(getOptions().maxAlgebraicAbsoluteTolerance,
                     getOptions().absoluteTolerance);
      } else if (variableKind == VariableKind::STATE) {
        N_VGetArrayPointer(tolerancesVector)[offset] =
            getOptions().absoluteTolerance;
      }
    }
  }

  // 中文：每个登记方程都必须有残差入口。
  // Check that all the residual functions have been set.
  assert(residualFunctions.size() == getNumOfVectorizedEquations());

  assert(std::all_of(
      residualFunctions.begin(), residualFunctions.end(),
      [](const ResidualFunction &function) { return function != nullptr; }));

  // 中文：缺少访问关系时不能推定结构零，须核验完整的偏导入口。
  // Check if the IDA instance is not informed about the accesses that all
  // the jacobian functions have been set.
  assert(precomputedAccesses ||
         jacobianFunctions.size() == getNumOfVectorizedEquations());

  assert(precomputedAccesses ||
         std::all_of(jacobianFunctions.begin(), jacobianFunctions.end(),
                     [&](std::vector<JacobianFunctionDescriptor> functions) {
                       if (functions.size() !=
                           algebraicAndStateVariablesGetters.size()) {
                         return false;
                       }

                       return std::all_of(
                           functions.begin(), functions.end(),
                           [](const JacobianFunctionDescriptor &function) {
                             return function.first != nullptr;
                           });
                     }));

  // 中文：物理值读取与写回缺一不可。
  // Check that all the getters and setters have been set.
  assert(
      std::none_of(algebraicAndStateVariablesGetters.begin(),
                   algebraicAndStateVariablesGetters.end(),
                   [](const BoundRead &getter) { return !getter; }) &&
      "Not all the variable getters have been set");

  assert(
      std::none_of(algebraicAndStateVariablesSetters.begin(),
                   algebraicAndStateVariablesSetters.end(),
                   [](const BoundWrite &setter) { return !setter; }) &&
      "Not all the variable setters have been set");

  assert(
      std::none_of(derivativeVariablesGetters.begin(),
                   derivativeVariablesGetters.end(),
                   [](const BoundRead &getter) { return !getter; }) &&
      "Not all the derivative getters have been set");

  assert(
      std::none_of(derivativeVariablesSetters.begin(),
                   derivativeVariablesSetters.end(),
                   [](const BoundWrite &setter) { return !setter; }) &&
      "Not all the derivative setters have been set");

  // 中文：雅可比工作区按标量方程行分配。
  // Reserve the space for data of the jacobian matrix.
  if (marco::runtime::simulation::getOptions().debug) {
    std::cerr << "[IDA] Reserving space for the data of the Jacobian matrix"
              << std::endl;
  }

  jacobianMatrixData.resize(scalarEquationsNumber);

  uint64_t numOfVectorizedEquations = getNumOfVectorizedEquations();
  uint64_t reservedScalarEquations = 0;
  uint64_t reservedJacobianColumns = 0;
  auto reservationStart = std::chrono::steady_clock::now();
  if (!prepareStreamedColors()) return false;
  auto *stream = structuredFrame && structuredFrame->stream.ready()
                   ? &structuredFrame->stream : nullptr;

  for (Equation eq = 0; eq < numOfVectorizedEquations; ++eq) {
    if (isLocalEquation(eq)) {
      continue;
    }

    std::vector<int64_t> equationIndices;
    getEquationBeginIndices(eq, equationIndices);
    uint64_t equationScalarEquations = 0;
    uint64_t equationJacobianColumns = 0;

    do {
      uint64_t equationArrayOffset = equationOffsets[eq];

      uint64_t equationScalarOffset =
          getEquationFlatIndex(equationIndices, equationRanges[eq]);

      uint64_t scalarEquationIndex = equationArrayOffset + equationScalarOffset;

      // 中文：此时只确定潜在非零列，数值零不能用于裁剪结构。
      // Compute the column indexes that may be non-zeros.
      std::vector<JacobianColumn> jacobianColumns =
          computeJacobianColumns(eq, equationIndices.data());

      jacobianMatrixData[scalarEquationIndex].resize(jacobianColumns.size());
      uint32_t word = 0;
      if (stream && (jacobianColumns.empty() ||
                     jacobianColumns.size() > structured::Coloring::span))
        stream->reject();
      // 中文：列结构属于当前基；重启后必须在任一数值消费者运行前重建。
      // Structure belongs to this basis layout. RebuildJacobianMatrixStorage
      // does the same on a restart, before either numerical consumer runs.
      for (size_t i = 0; i < jacobianColumns.size(); ++i) {
        const auto &[variable, indices] = jacobianColumns[i];
        jacobianMatrixData[scalarEquationIndex][i].first = variableOffsets[variable] +
            getVariableFlatIndex(variablesDimensions[variable], indices);
        if (stream && stream->ready() &&
            !stream->insert(jacobianMatrixData[scalarEquationIndex][i].first, word))
          return false;
      }

      ++reservedScalarEquations;
      ++equationScalarEquations;
      reservedJacobianColumns += jacobianColumns.size();
      equationJacobianColumns += jacobianColumns.size();

      // English: Runtime probes report graph construction and solver callback times only when explicitly enabled.
      // 运行时探针只在显式启用时打印，用于区分初始化建图和求解回调耗时。
      if (runtimeProbe && reservedScalarEquations % 1024 == 0) {
        std::cerr << "[ida-runtime-probe] reserve progress scalar_equations="
                  << reservedScalarEquations
                  << " jacobian_columns=" << reservedJacobianColumns
                  << " elapsed_ms="
                  << elapsedMillisecondsSince(reservationStart) << std::endl;
      }

      if (marco::runtime::simulation::getOptions().debug) {
        std::cerr << "  - Equation " << eq << std::endl;
        std::cerr << "    Equation indices: ";
        printIndices(equationIndices);
        std::cerr << std::endl;

        std::cerr << "    Scalar equation index: " << scalarEquationIndex
                  << std::endl;

        std::cerr << "    Number of possibly non-zero columns: "
                  << jacobianColumns.size() << std::endl;
      }
    } while (advanceEquationIndices(equationIndices, equationRanges[eq]));

    if (runtimeProbe) {
      std::cerr << "[ida-runtime-probe] reserve equation_done equation=" << eq
                << " scalar_equations=" << equationScalarEquations
                << " jacobian_columns=" << equationJacobianColumns
                << " total_elapsed_ms="
                << elapsedMillisecondsSince(reservationStart) << std::endl;
    }
  }

  if (runtimeProbe) {
    std::cerr << "[ida-runtime-probe] reserve done scalar_equations="
              << reservedScalarEquations
              << " jacobian_columns=" << reservedJacobianColumns
              << " elapsed_ms=" << elapsedMillisecondsSince(reservationStart)
              << std::endl;
  }

  if (reservedScalarEquations != scalarEquationsNumber) return false;
  nonZeroValuesNumber = reservedJacobianColumns;
  if (!prepareBatchJacobianPlans()) {
    std::cerr << "[IDA] Invalid V1 batch Jacobian structure or coloring"
              << std::endl;
    return false;
  }

  if (runtimeProbe) {
    std::cerr << "[ida-runtime-probe] computeNNZ done non_zero_values="
              << nonZeroValuesNumber
              << " elapsed_ms=" << elapsedMillisecondsSince(initializationStart)
              << std::endl;
  }

  if (!prepareDirectFamilies())
    return false;

  if (runtimeProbe) {
    std::cerr << "[ida-runtime-probe] direct families="
              << directFamilies.size()
              << " elapsed_ms=" << elapsedMillisecondsSince(initializationStart)
              << std::endl;
  }

  // 中文：首次积分前将模型当前物理值同步到求解向量。
  // Initialize the values of the variables living inside IDA.
  copyVariablesFromMARCO(variablesVector, derivativesVector);

  if (runtimeProbe) {
    std::cerr << "[ida-runtime-probe] copyVariablesFromMARCO done elapsed_ms="
              << elapsedMillisecondsSince(initializationStart) << std::endl;
  }

  // Create and initialize the memory for IDA.
  // 中文：角色来自完整注册，非“当前导数恰为零”。无C2、无状态、只有
  // 已知时间事件且有全模型快照时，直接复用稀疏非线性内核。旧程序缺少
  // 快照、混合DAE、C2及需要数值根定位的系统保持既有后端。
  // Eligibility comes from complete roles, not a numerically zero derivative.
  // Existing backends retain mixed DAEs, C2, numerical-root localization and
  // legacy programs without a complete-model checkpoint descriptor.
  if (stateVariablesMapping.empty() && constraintComponents.empty() &&
      modelEvents.hasOnlyKnownTimeRoots() && modelEvents.hasCompleteCheckpoint()) {
    std::vector<double> nominals(scalarVariablesNumber);
    std::vector<double> absoluteTolerances(scalarVariablesNumber);
    for (Variable variable = 0; variable < getNumOfArrayVariables(); ++variable) {
      const auto &dimensions = variablesDimensions[variable];
      const uint64_t size = getVariableFlatSize(variable);
      uint64_t flat = 0;
      for (auto index = dimensions.indicesBegin(), end = dimensions.indicesEnd();
           flat < size && index != end; ++index, ++flat) {
        uint64_t offset = variableOffsets[variable] + flat;
        auto getter = variable < variableNominalGetters.size()
                          ? variableNominalGetters[variable] : nullptr;
        nominals[offset] = getter ? getter(*index)
            : std::max(1.0, std::abs(N_VGetArrayPointer(variablesVector)[offset]));
        absoluteTolerances[offset] = N_VGetArrayPointer(tolerancesVector)[offset];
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
    auto algebraic = std::make_unique<AlgebraicExecution>(configuration,
        [this](double time, N_Vector values, N_Vector residuals) {
          return residualFunction(time, values, derivativesVector, residuals, this);
        },
        [this](double time, N_Vector values, N_Vector residuals, SUNMatrix matrix) {
          return jacobianMatrix(time, 0, values, derivativesVector, residuals,
                                matrix, this, nullptr, nullptr, nullptr);
        }, std::move(nominals), std::move(absoluteTolerances),
        getOptions().relativeTolerance);
    fixedTimeExecution = std::make_unique<FixedTimeExecution>();
    fixedTimeExecution->algebraic = std::move(algebraic);
    if (!modelEvents.update(startTime) || !modelEvents.initialize(startTime))
      return false;
    initialized = true;
    // Initial trial entry, not a claim of consistent initial values.
    // 中文：该快照仅为初始化试探回滚点；calcIC成功后才发布一致初值。
    return saveAcceptedConstraintCheckpoint(startTime);
  }
#if SUNDIALS_VERSION_MAJOR >= 6
  idaMemory = IDACreate(ctx);
#else
  idaMemory = IDACreate();
#endif

  if (!checkAllocation(idaMemory, "IDACreate")) {
    return false;
  }

  if (IDASetErrHandlerFn(idaMemory, IDAInstance::idaErrorHandler, this) !=
      IDA_SUCCESS) {
    return false;
  }

  const bool staged = IntegrationKrylov::stageVectors(*this);
  if ((staged && !createIntegrationLinearSolver()) || !idaInit()) {
    return false;
  }

  if (hasFixedStatePointContract()) {
    uint64_t vectorBytes;
    if (!PreparationAccounting::multiply(scalarVariablesNumber, sizeof(realtype), vectorBytes) ||
        !chargeRequiredPreparation(scalarVariablesNumber, vectorBytes) ||
        !chargeRequiredPreparation(1, sizeof(CoupledNewtonConvergence) +
                                   sizeof(_SUNNonlinearSolverContent_Newton) +
                                   (fixedTimeExecution ? 0 : sizeof(FixedTimeExecution)))) {
      std::cerr << "[IDA] Required coupled corrector workspace unavailable\n";
      return false;
    }
    if (!fixedTimeExecution)
      fixedTimeExecution = std::make_unique<FixedTimeExecution>();
    fixedTimeExecution->integrationCorrector = std::make_unique<CoupledNewtonConvergence>();
    if (!fixedTimeExecution->integrationCorrector->attach(idaMemory, variablesVector)) {
      std::cerr << "[IDA] Could not attach coupled Newton convergence test\n";
      return false;
    }
  }

  if (!idaSVTolerances()) {
    return false;
  }

  if (!staged && !createIntegrationLinearSolver()) {
    return false;
  }

  // The iterative preconditioner borrows user_data at solver attachment.
  // SUNDIALS 的预条件在挂接时绑定实例，顺序与重建时一致。
  if (!idaSetUserData() || !idaSetLinearSolver()) {
    return false;
  }

  if (!idaSetMaxNumSteps() || !idaSetInitialStepSize() ||
      !idaSetMinStepSize() || !idaSetMaxStepSize() ||
      !idaSetMaxErrTestFails() || !idaSetSuppressAlg() || !idaSetId() ||
      !idaSetJacobianFunction() || !idaSetMaxNonlinIters() ||
      !idaSetMaxConvFails() || !idaSetNonlinConvCoef() ||
      !idaSetNonlinConvCoefIC() || !idaSetMaxNumStepsIC() ||
      !idaSetMaxNumJacsIC() || !idaSetMaxNumItersIC() ||
      !idaSetLineSearchOffIC()) {
    return false;
  }

  if (modelEvents.isConfigured() &&
      (!modelEvents.update(startTime) || !modelEvents.initialize(startTime)))
    return false;
  if (!setModelEventRoots())
    return false;
  initialized = true;

  if (marco::runtime::simulation::getOptions().debug) {
    std::cerr << "[IDA] Initialization completed" << std::endl;
  }

  if (runtimeProbe) {
    std::cerr << "[ida-runtime-probe] initialize done elapsed_ms="
              << elapsedMillisecondsSince(initializationStart) << std::endl;
  }

  return true;
}

bool IDAInstance::calcIC() {
  if (modelEventsFailed || !modelEventsRegistrationValid)
    return false;
  if (!validateBatchRegistration()) return false;
  if (!scalarPolynomialRegistrationValid) {
    std::cerr << "[IDA] Invalid or stale V1 scalar polynomial registration\n";
    return false;
  }
  if (!initialized) {
    if (!initialize()) {
      return false;
    }
  }

  if (!DeviceExecutionBackend::admit(*this)) return false;
  if (getNumOfScalarEquations() == 0) {
    // 中文：外层系统为空时无需调用 IDA。
    // IDA has nothing to solve
    return !modelEvents.isConfigured() || performModelEvents(startTime, {});
  }
  if (getAlgebraicExecution()) {
    if (!solveAlgebraicAt(startTime) || !saveAcceptedConstraintCheckpoint(startTime))
      return false;
    return performModelEvents(startTime, {});
  }

  // 中文：IDACalcIC的tout1仅给一致化的时间尺度，不推进物理时间。
  // 零时域仍须求出初始代数值和导数，不能把零尺度交给线搜索。
  // IDACalcIC's tout1 supplies a consistency time scale, not a physical
  // advance. An empty output interval still needs consistent algebraics and
  // derivatives; do not give the line search a zero scale. Nonempty runs
  // retain their existing scale and all state/ownership contracts.
  double initializationInterval = endTime - startTime;
  if (initializationInterval == 0)
    initializationInterval = std::max(1.0, std::abs(startTime));
  realtype firstOutTime = startTime +
      initializationInterval / getOptions().timeScalingFactorInit;
  if (firstOutTime == startTime)
    firstOutTime = std::nextafter(startTime,
                                 std::numeric_limits<double>::infinity());
  if (!std::isfinite(firstOutTime) || firstOutTime <= startTime) {
    std::cerr << "[IDA] unsupported: no representable positive initialization "
                 "time scale at the requested start time\n";
    return false;
  }

  const bool runtimeProbe = isRuntimeIDAProbeEnabled();
  auto calcICStart = std::chrono::steady_clock::now();

  if (runtimeProbe) {
    std::cerr << "[ida-runtime-probe] calcIC begin first_out_time="
              << firstOutTime << std::endl;
  }

  IDA_PROFILER_IC_START
  const auto calcICRetVal = AugmentedLinearSolver::initial(
      *this, firstOutTime, !runtimeProbe && !isStage6GRuntimeProbeEnabled());
  IDA_PROFILER_IC_STOP

  if (runtimeProbe) {
    std::cerr << "[ida-runtime-probe] calcIC done ret=" << calcICRetVal
              << " elapsed_ms=" << elapsedMillisecondsSince(calcICStart)
              << std::endl;
  }

  if (calcICRetVal != IDA_SUCCESS) {
    if (pendingBasisSwitch && !acceptedConstraintCheckpoint.valid)
      std::cerr << "[IDA] unsupported initial chart transition: the current local "
                   "Jacobian failed its health check before the first accepted "
                   "checkpoint. No validated starting basis is available for switch "
                << pendingBasisSwitch->scope.id << ".\n";
    if (calcICRetVal == IDALS_MEM_NULL) {
      std::cerr << "IDACalcIC - The ida_mem pointer is NULL" << std::endl;
    } else if (calcICRetVal == IDA_NO_MALLOC) {
      std::cerr
          << "IDACalcIC - The allocation function IDAInit has not been called"
          << std::endl;
    } else if (calcICRetVal == IDA_ILL_INPUT) {
      std::cerr << "IDACalcIC - One of the input arguments was illegal"
                << std::endl;
    } else if (calcICRetVal == IDA_LSETUP_FAIL) {
      std::cerr << "IDACalcIC - The linear solver’s setup function failed in "
                   "an unrecoverable manner"
                << std::endl;
    } else if (calcICRetVal == IDA_LINIT_FAIL) {
      std::cerr
          << "IDACalcIC - The linear solver’s initialization function failed"
          << std::endl;
    } else if (calcICRetVal == IDA_LSOLVE_FAIL) {
      std::cerr << "IDACalcIC - The linear solver’s solve function failed in "
                   "an unrecoverable manner"
                << std::endl;
    } else if (calcICRetVal == IDA_BAD_EWT) {
      std::cerr
          << "IDACalcIC - Some component of the error weight vector is zero "
             "(illegal), either for the input value of y0 or a corrected value"
          << std::endl;
    } else if (calcICRetVal == IDA_FIRST_RES_FAIL) {
      std::cerr
          << "IDACalcIC - The user’s residual function returned a recoverable "
             "error flag on the first call, but IDACalcIC was unable to recover"
          << std::endl;
    } else if (calcICRetVal == IDA_RES_FAIL) {
      std::cerr << "IDACalcIC - The user’s residual function returned a "
                   "nonrecoverable error flag"
                << std::endl;
    } else if (calcICRetVal == IDA_NO_RECOVERY) {
      std::cerr << "IDACalcIC - The user’s residual function, or the linear "
                   "solver’s setup or solve function had a recoverable error, "
                   "but IDACalcIC was unable to recover"
                << std::endl;
    } else if (calcICRetVal == IDA_CONSTR_FAIL) {
      std::cerr << "IDACalcIC - IDACalcIC was unable to find a solution "
                   "satisfying the inequality constraints"
                << std::endl;
    } else if (calcICRetVal == IDA_LINESEARCH_FAIL) {
      std::cerr << "IDACalcIC - The linesearch algorithm failed to find a "
                   "solution with a step larger than steptol in weighted RMS "
                   "norm, and within the allowed number of backtracks"
                << std::endl;
    } else if (calcICRetVal == IDA_CONV_FAIL) {
      std::cerr << "IDACalcIC - IDACalcIC failed to get convergence of the "
                   "Newton iterations"
                << std::endl;
    }

    return false;
  }

  // 中文：IDA 的 consistent outer y/y' 写回模型后必须再次求解 local closure；
  // 初始 accepted checkpoint 因此包含完整 C2 state，而非仅 outer vector。
  // English: After IDA's consistent outer y/y' is copied to the model, solve
  // local closure once more. The initial accepted checkpoint therefore stores
  // the complete C2 state rather than only the outer vector.
  auto getConsistentIcRetVal =
      IDAGetConsistentIC(idaMemory, variablesVector, derivativesVector);

  if (getConsistentIcRetVal != IDA_SUCCESS) {
    if (getConsistentIcRetVal == IDA_ILL_INPUT) {
      std::cerr << "IDAGetConsistentIC - Called before the first IDASolve"
                << std::endl;
    } else if (getConsistentIcRetVal == IDA_MEM_NULL) {
      std::cerr << "IDAGetConsistentIC - The ida_mem pointer is NULL"
                << std::endl;
    }

    return false;
  }

  copyVariablesIntoMARCO(variablesVector, derivativesVector);
  if (!refreshConstraintComponents(startTime)) {
    return false;
  }
  if (!installAlgebraicPredictor(startTime))
    return false;
  if (!saveAcceptedConstraintCheckpoint(startTime))
    return false;
  if (modelEvents.isConfigured() && !performModelEvents(startTime, {})) return false;
  return makePublishedPointConsistent(startTime) &&
         DeviceExecutionBackend::prepare(*this);
}

bool IDAInstance::recordConstraintProbeSample(const char *sampleKind,
                                              realtype time,
                                              N_Vector variables,
                                              N_Vector derivatives) {
  if (constraintComponents.empty()) {
    return true;
  }

  // 中文：probe 用当前状态重新计算 fresh residual，并与 IDA 最近 nonlinear
  // residual、error weights 和 estimated local errors 并列报告；不复用陈旧值。
  // English: The probe recomputes fresh residuals at the current state and
  // reports them alongside IDA's latest nonlinear residual, error weights, and
  // estimated local errors; stale values are never reused as evidence.
  N_Vector freshResiduals = N_VClone(variablesVector);
  N_Vector errorWeights = N_VClone(variablesVector);
  N_Vector estimatedErrors = N_VClone(variablesVector);
  if (!freshResiduals || !errorWeights || !estimatedErrors) {
    std::cerr << "[stage6g-runtime-probe] error=vector_allocation_failed"
              << std::endl;
    if (freshResiduals) {
      N_VDestroy(freshResiduals);
    }
    if (errorWeights) {
      N_VDestroy(errorWeights);
    }
    if (estimatedErrors) {
      N_VDestroy(estimatedErrors);
    }
    return false;
  }

  N_VConst(0, freshResiduals);
  if (residualFunction(time, variables, derivatives, freshResiduals, this) !=
      IDA_SUCCESS) {
    N_VDestroy(freshResiduals);
    N_VDestroy(errorWeights);
    N_VDestroy(estimatedErrors);
    return false;
  }

  realtype nonlinearTime = 0;
  realtype cj = 0;
  N_Vector predictedVariables = nullptr;
  N_Vector predictedDerivatives = nullptr;
  N_Vector nonlinearVariables = nullptr;
  N_Vector nonlinearDerivatives = nullptr;
  N_Vector nonlinearResiduals = nullptr;
  void *userData = nullptr;
  int nonlinearDataResult = IDAGetNonlinearSystemData(
      idaMemory, &nonlinearTime, &predictedVariables, &predictedDerivatives,
      &nonlinearVariables, &nonlinearDerivatives, &nonlinearResiduals, &cj,
      &userData);

  int order = 0;
  realtype stepSize = 0;
  if (nonlinearDataResult != IDA_SUCCESS ||
      IDAGetCurrentOrder(idaMemory, &order) != IDA_SUCCESS ||
      IDAGetCurrentStep(idaMemory, &stepSize) != IDA_SUCCESS ||
      IDAGetCurrentCj(idaMemory, &cj) != IDA_SUCCESS ||
      IDAGetErrWeights(idaMemory, errorWeights) != IDA_SUCCESS ||
      IDAGetEstLocalErrors(idaMemory, estimatedErrors) != IDA_SUCCESS) {
    std::cerr << "[stage6g-runtime-probe] error=sundials_probe_query_failed"
              << std::endl;
    N_VDestroy(freshResiduals);
    N_VDestroy(errorWeights);
    N_VDestroy(estimatedErrors);
    return false;
  }

  long int nonlinearIterations = 0;
  long int convergenceFailures = 0;
  long int errorTestFailures = 0;
  if (IDAGetNonlinSolvStats(idaMemory, &nonlinearIterations,
                            &convergenceFailures) != IDA_SUCCESS ||
      IDAGetNumErrTestFails(idaMemory, &errorTestFailures) != IDA_SUCCESS) {
    std::cerr << "[stage6g-runtime-probe] error=sundials_stats_query_failed"
              << std::endl;
    N_VDestroy(freshResiduals);
    N_VDestroy(errorWeights);
    N_VDestroy(estimatedErrors);
    return false;
  }

  long int nonlinearDelta =
      nonlinearIterations - constraintProbePreviousNonlinearIterations;
  long int errorTestDelta =
      errorTestFailures - constraintProbePreviousErrorTestFailures;
  long int convergenceDelta =
      convergenceFailures - constraintProbePreviousConvergenceFailures;
  constraintProbePreviousNonlinearIterations = nonlinearIterations;
  constraintProbePreviousErrorTestFailures = errorTestFailures;
  constraintProbePreviousConvergenceFailures = convergenceFailures;

  if (jacobianMatrix(time, cj, variables, derivatives, freshResiduals,
                     sparseMatrix, this, nullptr, nullptr, nullptr) !=
      IDA_SUCCESS) {
    N_VDestroy(freshResiduals);
    N_VDestroy(errorWeights);
    N_VDestroy(estimatedErrors);
    return false;
  }

  const realtype *freshData = N_VGetArrayPointer(freshResiduals);
  const realtype *nonlinearData = N_VGetArrayPointer(nonlinearResiduals);
  const realtype *weightData = N_VGetArrayPointer(errorWeights);
  const realtype *errorData = N_VGetArrayPointer(estimatedErrors);
  const realtype *idData = N_VGetArrayPointer(idVector);

  double stateErrorSum = 0;
  double algebraicErrorSum = 0;
  uint64_t stateErrorCount = 0;
  uint64_t algebraicErrorCount = 0;
  double stateErrorMax = 0;
  double algebraicErrorMax = 0;
  for (uint64_t i = 0; i < getNumOfScalarVariables(); ++i) {
    double scaledError = std::abs(errorData[i] * weightData[i]);
    if (idData[i] == 1) {
      stateErrorSum += scaledError * scaledError;
      stateErrorMax = std::max(stateErrorMax, scaledError);
      ++stateErrorCount;
    } else {
      algebraicErrorSum += scaledError * scaledError;
      algebraicErrorMax = std::max(algebraicErrorMax, scaledError);
      ++algebraicErrorCount;
    }
  }
  double stateErrorWrms =
      stateErrorCount ? std::sqrt(stateErrorSum / stateErrorCount) : 0;
  double algebraicErrorWrms = algebraicErrorCount
                                  ? std::sqrt(algebraicErrorSum /
                                              algebraicErrorCount)
                                  : 0;

  auto isFinite = [](double value) { return std::isfinite(value); };
  bool trace = getStage6GRuntimeProbeMode() ==
               Stage6GRuntimeProbeMode::Trace;

  for (const auto &[componentId, componentDescriptor] :
       constraintComponents) {
    double positionRaw = 0;
    double tangentRaw = 0;
    double highestRaw = 0;
    double supportRaw = 0;
    double positionNonlinear = 0;
    double tangentNonlinear = 0;
    double highestNonlinear = 0;
    double supportNonlinear = 0;
    std::vector<uint64_t> conditionRows;
    std::vector<std::pair<uint64_t, uint64_t>> conditionRowColumns;

    for (const ConstraintEquationDescriptor &descriptor :
         constraintEquations) {
      if (descriptor.componentId != componentId ||
          descriptor.equation >= equationOffsets.size() - 1) {
        continue;
      }
      uint64_t begin = equationOffsets[descriptor.equation];
      uint64_t end = equationOffsets[descriptor.equation + 1];
      bool conditionEquation = descriptor.role == "position" ||
                               descriptor.role == "tangent";
      uint64_t matchedColumnBegin = 0;
      uint64_t matchedColumnEnd = 0;
      bool matchedVariableFound = false;
      if (conditionEquation) {
        for (const ConstraintVariableDescriptor &variableDescriptor :
             constraintVariables) {
          if (variableDescriptor.componentId != componentId ||
              variableDescriptor.role != "dependent" ||
              variableDescriptor.name != descriptor.matchedVariableName ||
              variableDescriptor.variable >= variableOffsets.size() - 1) {
            continue;
          }
          matchedColumnBegin = variableOffsets[variableDescriptor.variable];
          matchedColumnEnd =
              variableOffsets[variableDescriptor.variable + 1];
          matchedVariableFound = true;
          break;
        }
        if (!matchedVariableFound ||
            end - begin != matchedColumnEnd - matchedColumnBegin) {
          std::cerr
              << "[stage6g-runtime-probe] error=matched_variable_ownership_"
                 "mismatch component="
              << componentId << " equation=" << descriptor.equation
              << " matched_variable=" << descriptor.matchedVariableName
              << std::endl;
          N_VDestroy(freshResiduals);
          N_VDestroy(errorWeights);
          N_VDestroy(estimatedErrors);
          return false;
        }
      }
      for (uint64_t row = begin; row < end; ++row) {
        double raw = std::abs(freshData[row]);
        double nonlinear = std::abs(nonlinearData[row]);
        if (descriptor.role == "position") {
          positionRaw = std::max(positionRaw, raw);
          positionNonlinear = std::max(positionNonlinear, nonlinear);
          conditionRows.push_back(row);
          conditionRowColumns.emplace_back(
              row, matchedColumnBegin + (row - begin));
        } else if (descriptor.role == "tangent") {
          tangentRaw = std::max(tangentRaw, raw);
          tangentNonlinear = std::max(tangentNonlinear, nonlinear);
          conditionRows.push_back(row);
          conditionRowColumns.emplace_back(
              row, matchedColumnBegin + (row - begin));
        } else if (descriptor.role == "highest") {
          highestRaw = std::max(highestRaw, raw);
          highestNonlinear = std::max(highestNonlinear, nonlinear);
        } else {
          supportRaw = std::max(supportRaw, raw);
          supportNonlinear = std::max(supportNonlinear, nonlinear);
        }
      }
    }

    std::set<uint64_t> dependentColumns;
    for (const ConstraintVariableDescriptor &descriptor :
         constraintVariables) {
      if (descriptor.componentId != componentId ||
          descriptor.role != "dependent" ||
          descriptor.variable >= variableOffsets.size() - 1) {
        continue;
      }
      uint64_t begin = variableOffsets[descriptor.variable];
      uint64_t end = variableOffsets[descriptor.variable + 1];
      for (uint64_t column = begin; column < end; ++column) {
        bool structurallyOwned = false;
        for (uint64_t row : conditionRows) {
          for (const auto &[candidate, value] : jacobianMatrixData[row]) {
            (void)value;
            structurallyOwned |=
                static_cast<uint64_t>(candidate) == column;
          }
        }
        if (structurallyOwned) {
          dependentColumns.insert(column);
        }
      }
    }

    double scaledResidualSum = 0;
    uint64_t scaledResidualCount = 0;
    for (const auto &[row, column] : conditionRowColumns) {
      double scaled = freshData[row] * weightData[column];
      scaledResidualSum += scaled * scaled;
      ++scaledResidualCount;
    }
    double scaledResidualWrms =
        scaledResidualCount
            ? std::sqrt(scaledResidualSum / scaledResidualCount)
            : 0;

    ConstraintConditionEstimate condition;
    bool conditionFromExecutionCertificate = false;
    bool chartApplicable = true;
    double localClosureCondition = 0;
    double responseAmplification = 0;
    for (const auto &execution : constraintComponentExecutions) {
      if (execution->semanticComponentIds.count(componentId) == 0) {
        continue;
      }
      condition = execution->lastHealthCertificate.chart;
      chartApplicable = execution->hasCoordinateChart;
      localClosureCondition =
          execution->lastHealthCertificate.localClosure.oneNormCondition;
      responseAmplification =
          execution->lastHealthCertificate.responseAmplification;
      if (execution->reconstruction) {
        const auto &health=execution->reconstruction->health;
        condition=health.originalChart;
        localClosureCondition=health.originalSensitivityAvailable?
            health.originalSensitivity.oneNormCondition:std::numeric_limits<double>::infinity();
        responseAmplification=health.originalResponseAmplification;
      }
      conditionFromExecutionCertificate = true;
      break;
    }
    if (!conditionFromExecutionCertificate &&
        conditionRows.size() <= 64 &&
        conditionRows.size() == dependentColumns.size()) {
      std::vector<double> matrix(conditionRows.size() *
                                 dependentColumns.size());
      for (uint64_t rowIndex = 0; rowIndex < conditionRows.size();
           ++rowIndex) {
        uint64_t columnIndex = 0;
        for (uint64_t column : dependentColumns) {
          for (const auto &[candidate, value] :
               jacobianMatrixData[conditionRows[rowIndex]]) {
            if (static_cast<uint64_t>(candidate) == column) {
              matrix[rowIndex * dependentColumns.size() + columnIndex] =
                  value;
              break;
            }
          }
          ++columnIndex;
        }
      }
      condition = estimateConstraintCondition(matrix, conditionRows.size());
    } else {
      if (!conditionFromExecutionCertificate) {
        condition.rank = 0;
        condition.rankDeficient = true;
        condition.oneNormCondition =
            std::numeric_limits<double>::infinity();
      }
    }

    if (!isFinite(time) || !isFinite(positionRaw) ||
        !isFinite(tangentRaw) || !isFinite(highestRaw) ||
        !isFinite(supportRaw) || !isFinite(scaledResidualWrms) ||
        !isFinite(stateErrorWrms) || !isFinite(algebraicErrorWrms)) {
      std::cerr << "[stage6g-runtime-probe] error=non_finite_sample"
                << " component=" << componentId << " time=" << time
                << std::endl;
      N_VDestroy(freshResiduals);
      N_VDestroy(errorWeights);
      N_VDestroy(estimatedErrors);
      return false;
    }

    ConstraintProbeSummary &summary = constraintProbeSummaries[componentId];
    if (std::string(sampleKind) == "accepted") {
      ++summary.acceptedSamples;
    } else {
      ++summary.outputSamples;
    }
    if (positionRaw > summary.maximumPositionResidual) {
      summary.maximumPositionResidual = positionRaw;
      summary.maximumPositionTime = time;
    }
    if (tangentRaw > summary.maximumTangentResidual) {
      summary.maximumTangentResidual = tangentRaw;
      summary.maximumTangentTime = time;
    }
    summary.maximumHighestResidual =
        std::max(summary.maximumHighestResidual, highestRaw);
    summary.maximumSupportResidual =
        std::max(summary.maximumSupportResidual, supportRaw);
    if (std::isfinite(condition.oneNormCondition) &&
        condition.oneNormCondition > summary.maximumCondition) {
      summary.maximumCondition = condition.oneNormCondition;
      summary.maximumConditionTime = time;
    }

    if (trace) {
      std::cerr << std::setprecision(17)
                << "[stage6g-runtime-probe] sample=" << sampleKind
                << " component=" << componentId << " time=" << time
                << " nonlinear_time=" << nonlinearTime
                << " step_size=" << stepSize << " order=" << order
                << " cj=" << cj
                << " position_owned_scalars="
                << componentDescriptor.positionScalars
                << " position_residual_scalars="
                << componentDescriptor.residualPositionScalars
                << " position_raw_max=" << positionRaw
                << " position_last_nonlinear_max=" << positionNonlinear
                << " tangent_owned_scalars="
                << componentDescriptor.tangentScalars
                << " tangent_residual_scalars="
                << componentDescriptor.residualTangentScalars
                << " tangent_raw_max=" << tangentRaw
                << " tangent_last_nonlinear_max=" << tangentNonlinear
                << " highest_owned_scalars="
                << componentDescriptor.highestScalars
                << " highest_residual_scalars="
                << componentDescriptor.residualHighestScalars
                << " highest_raw_max=" << highestRaw
                << " highest_last_nonlinear_max=" << highestNonlinear
                << " support_owned_scalars="
                << componentDescriptor.supportScalars
                << " support_residual_scalars="
                << componentDescriptor.residualSupportScalars
                << " support_raw_max=" << supportRaw
                << " support_last_nonlinear_max=" << supportNonlinear
                << " matched_weighted_wrms=" << scaledResidualWrms
                << " state_local_error_wrms=" << stateErrorWrms
                << " state_local_error_max=" << stateErrorMax
                << " algebraic_local_error_wrms=" << algebraicErrorWrms
                << " algebraic_local_error_max=" << algebraicErrorMax
                << " nonlinear_iterations_delta=" << nonlinearDelta
                << " error_test_failures_delta=" << errorTestDelta
                << " convergence_failures_delta=" << convergenceDelta
                << " suppress_algebraic="
                << (effectiveSuppressAlgebraicErrorTest == SUNTRUE ? 1 : 0)
                << " suppress_source="
                << effectiveSuppressAlgebraicErrorTestSource
                << " condition_rows=" << conditionRows.size()
                << " chart_applicable=" << chartApplicable
                << " condition_columns=" << dependentColumns.size()
                << " condition_rank=" << condition.rank
                << " condition_min_pivot=" << condition.minimumPivot
                << " condition_max_pivot=" << condition.maximumPivot
                << " condition_estimate=" << condition.oneNormCondition
                << " condition_scaled=" << (condition.scaled ? 1 : 0)
                << " condition_estimator="
                << (condition.sparseEstimator ? "sparse_klu" : "dense_lu")
                << " local_closure_condition=" << localClosureCondition
                << " response_amplification=" << responseAmplification
                << " condition_warning="
                << (condition.oneNormCondition >= 1e8 ? 1 : 0)
                << " rank_deficient=" << (condition.rankDeficient ? 1 : 0)
                << std::endl;
    }
  }

  N_VDestroy(freshResiduals);
  N_VDestroy(errorWeights);
  N_VDestroy(estimatedErrors);
  return true;
}

void IDAInstance::printConstraintProbeSummary() const {
  for (const auto &[componentId, summary] : constraintProbeSummaries) {
    auto componentIt = constraintComponents.find(componentId);
    if (componentIt == constraintComponents.end()) {
      continue;
    }
    const ConstraintComponentDescriptor &component = componentIt->second;
    std::cerr << std::setprecision(17)
              << "[stage6g-runtime-probe] summary component=" << componentId
              << " accepted_samples=" << summary.acceptedSamples
              << " output_samples=" << summary.outputSamples
              << " position_owned_scalars=" << component.positionScalars
              << " position_residual_scalars="
              << component.residualPositionScalars
              << " position_raw_peak=" << summary.maximumPositionResidual
              << " position_peak_time=" << summary.maximumPositionTime
              << " tangent_owned_scalars=" << component.tangentScalars
              << " tangent_residual_scalars="
              << component.residualTangentScalars
              << " tangent_raw_peak=" << summary.maximumTangentResidual
              << " tangent_peak_time=" << summary.maximumTangentTime
              << " highest_owned_scalars=" << component.highestScalars
              << " highest_residual_scalars="
              << component.residualHighestScalars
              << " highest_raw_peak=" << summary.maximumHighestResidual
              << " support_owned_scalars=" << component.supportScalars
              << " support_residual_scalars="
              << component.residualSupportScalars
              << " support_raw_peak=" << summary.maximumSupportResidual
              << " condition_peak=" << summary.maximumCondition
              << " condition_peak_time=" << summary.maximumConditionTime
              << " suppress_algebraic="
              << (effectiveSuppressAlgebraicErrorTest == SUNTRUE ? 1 : 0)
              << " suppress_source="
              << effectiveSuppressAlgebraicErrorTestSource << std::endl;
  }

  printConstraintExecutionStatistics("[stage6g-runtime-probe]");
}

void IDAInstance::printConstraintExecutionStatistics(const char *prefix) const {
  for (const auto &execution : constraintComponentExecutions) {
    std::cerr << std::setprecision(17)
              << prefix << " summary execution_group="
              << execution->executionGroupId
              << " instance=" << this << " basis_epoch=" << basisEpoch
              << " created_basis_epoch=" << execution->createdBasisEpoch
              << " state_set=" << execution->stateSetId
              << " statistics_epoch=" << statisticsEpoch
              << " solver_id=" << execution->solver->getStatisticsId()
              << " scope=execution_lifetime_cumulative"
              << " semantic_components=";
    bool firstSemanticComponent = true;
    for (uint64_t semanticComponent : execution->semanticComponentIds) {
      if (!firstSemanticComponent) {
        std::cerr << ",";
      }
      firstSemanticComponent = false;
      std::cerr << semanticComponent;
    }
    std::cerr
              << " local_scalars=" << execution->localScalars
              << " chart_applicable=" << execution->hasCoordinateChart
              << " local_solve_attempts=" << execution->localSolveAttempts
              << " local_solve_successes=" << execution->localSolveSuccesses
              << " local_solve_recoverable_failures="
              << execution->localSolveRecoverableFailures
              << " local_solve_fatal_failures="
              << execution->localSolveFatalFailures
              << " local_newton_iterations="
              << execution->localNonlinearIterations;
    if (marco::runtime::simulation::getOptions().profiling) {
      std::cerr << " c2_function_norm_tolerance="
                << getOptions().c2FunctionNormTolerance
                << " c2_scaled_step_tolerance="
                << getOptions().c2ScaledStepTolerance;
      auto printResidual = [&](const char *phase, const auto &totals) {
        std::cerr << " " << phase << "_residual_evaluations="
                  << totals.evaluations << " " << phase
                  << "_residual_nonfinite=" << totals.nonfinite
                  << " " << phase << "_residual_max=" << totals.maximum
                  << " " << phase << "_residual_scaled_max="
                  << totals.scaledMaximum;
      };
      printResidual("pre", execution->preResidual);
      printResidual("post", execution->postResidual);
      printResidual("failed", execution->failedResidual);
    }
    // 中文：legacy constraint probe 会增加残差求值；普通 profile 不能把未被观察的默认零显示为实测残差范数。
    // The legacy constraint probe evaluates extra residuals. Ordinary profile
    // must not present its untouched default zero as an observed residual norm.
    if (isStage6GRuntimeProbeEnabled()) {
      std::cerr << " local_residual_peak=" << execution->maximumLocalResidual
                << " local_residual_peak_time="
                << execution->maximumLocalResidualTime;
    } else {
      std::cerr << " local_residual_peak=unavailable"
                   " local_residual_peak_time=unavailable";
    }
    std::cerr << " local_residual_peak_source=extra_callback_constraint_probe"
              << " condition_peak=" << execution->maximumCondition
              << " condition_peak_time="
              << execution->maximumConditionTime
              << " chart_condition_peak="
              << execution->maximumChartCondition
              << " local_closure_condition_peak="
              << execution->maximumLocalClosureCondition
              << " response_amplification_peak="
              << execution->maximumResponseAmplification
              << " response_amplification_peak_time="
              << execution->maximumResponseAmplificationTime
              << " explicit_nominal_scalars="
              << execution->solver->getExplicitNominalScalars()
              << " anchor_nominal_scalars="
              << execution->solver->getAnchorNominalScalars()
              << " jzz_rows=" << execution->localScalars
              << " gs_columns=" << execution->outerCouplingColumns.size()
              << " rz_equation_blocks=" << execution->outerResidualConsumers.size();
    execution->reportSchur(std::cerr);
    std::cerr << std::endl;
  }
}

bool IDAInstance::step() {
  if (!jacobianRegistrationValid)
    return false;
  if (modelEventsFailed || !modelEventsRegistrationValid)
    return false;
  if (!validateBatchRegistration()) return false;
  if (!scalarPolynomialRegistrationValid) {
    std::cerr << "[IDA] Invalid or stale V1 scalar polynomial registration\n";
    return false;
  }
  // 中文：无可切换 component 时保留 IDA_NORMAL 快路径；需要 probe 或状态切换时
  // 使用 IDA_ONE_STEP 保存 accepted checkpoints，并用 IDAGetDky 恢复原输出网格。
  // English: Models without switchable components retain the IDA_NORMAL fast
  // path. Probe/switch runs use IDA_ONE_STEP for accepted checkpoints and
  // IDAGetDky to preserve the original output grid.
  if (!initialized) {
    if (!initialize()) {
      return false;
    }
  }

  if (currentTime >= endTime)
    return true;

  if (!continuousEventSideEntered && modelEvents.isConfigured()) {
    // 中文：初始化按字面相等处理；进入连续区间前须在精确边界消费时间根，非零起点也一样。
    // Initialization uses literal equality. Entering the continuous interval
    // consumes an affine time root at its exact boundary, including nonzero
    // start times, before any integration or algebraic output evaluation.
    auto directions = modelEvents.timeDirections(currentTime);
    if (std::any_of(directions.begin(), directions.end(),
                    [](int direction) { return direction != 0; }) &&
        (!captureModelEventEntry(currentTime) || !performModelEvents(currentTime, directions)))
      return false;
    continuousEventSideEntered = true;
  }

  // 中文：输出网格始终锚定原始起始时间，跨 IDAReInit 也不重设；只截断最后一次输出请求。
  //       内部自适应步进及既有 accepted-checkpoint/插值协议保持不变。
  // The output grid is anchored at the original start time, including across
  // IDAReInit. Only the last output request is clipped; internal adaptive steps
  // and the existing accepted-checkpoint/interpolation protocol are unchanged.
  const realtype tout = getOptions().equidistantTimeGrid
      ? std::min(endTime, startTime + (stepsNumber + 1) * timeStep)
      : endTime;
  if (!std::isfinite(tout) || tout <= currentTime) {
    std::cerr << "[IDA] Output time step cannot advance time" << std::endl;
    return false;
  }

  if (fixedTimeExecution && fixedTimeExecution->device)
    return DeviceExecutionBackend::advance(*this, tout);

  if (getNumOfScalarEquations() == 0 || getAlgebraicExecution()) {
    // 中文：虽没有外层积分步，接受每个输出时间前仍必须重新计算局部代数约束。
    // There is no outer integration step, but local algebraic constraints
    // must be reevaluated at each output time before that time is accepted.
    if (modelEvents.isConfigured()) {
      for (double event = modelEvents.nextTime(currentTime, tout); std::isfinite(event);
           event = modelEvents.nextTime(currentTime, tout)) {
        if (!captureModelEventEntry(event))
          return false;
        if (!performModelEvents(event, modelEvents.timeDirections(event)))
          return false;
      }
    }
    if ((getAlgebraicExecution() && !solveAlgebraicAt(tout)) ||
        !refreshConstraintComponents(tout))
      return false;
    if (modelEvents.isConfigured() && !modelEvents.update(tout))
      return false;
    currentTime = tout;
    ++stepsNumber;
    return saveAcceptedConstraintCheckpoint(tout);
  }

  // Execute one step.
  expectedConstraintFailure = false;
  IDA_PROFILER_STEPS_COUNTER_INCREMENT
  IDA_PROFILER_STEP_START

  ++stepsNumber;

  int solveRetVal = IDA_SUCCESS;
  // 中文：该资格只属于当前调用的控制流事实，不是按时间或模型地址缓存；每个新 step/trial/epoch 都从未认证状态开始。
  // Local to this call: this is a control-flow fact, not a cache keyed by
  // time or model address. Every new step/trial/epoch starts unqualified.
  bool outputClosureCurrent = false;
  bool deferLocal = false;
  bool constraintProbe = isStage6GRuntimeProbeEnabled() &&
                         !constraintComponents.empty();
  bool stateSetStepping =
      !constraintStateSets.empty() || !constraintExecutionEpochs.empty();
  if (!constraintProbe && !stateSetStepping && !modelEvents.isConfigured()) {
    if (marco::runtime::simulation::getOptions().profiling)
      ++epochSolveCalls;
    solveRetVal = IDASolve(idaMemory, tout, &currentTime, variablesVector,
                           derivativesVector, IDA_NORMAL);
  } else {
    realtype internalTime =
        constraintProbeInternalTime.value_or(currentTime);
    // 中文：同一布局按列序复用热启动值；跨事件迁移到新布局时才需要坐标键。
    // Stable steps reuse the ordered column layout. Only an event can
    // transport these warm values to a different layout and needs keys.
    std::vector<double> outputLocalWarmStart;
    std::vector<std::pair<JacobianColumn, double>> eventWarmStart;
    if (pendingModelEvent) {
      eventWarmStart = pendingModelEvent->outputWarmStart;
      if (pendingModelEvent->time <= tout) {
        if (!restoreAcceptedConstraintCheckpoint())
          return false;
        internalTime = pendingModelEvent->time;
        if (!performModelEvents(internalTime, pendingModelEvent->crossings))
          return false;
        pendingModelEvent.reset();
      }
    }
    if (!pendingModelEvent && internalTime <= tout && fixedTimeExecution &&
        fixedTimeExecution->dense.observed) {
      if (internalTime != acceptedConstraintCheckpoint.time ||
          !loadConstraintValues(acceptedConstraintCheckpoint))
        return false;
      fixedTimeExecution->dense.observed = false;
    }
    while (internalTime < tout) {
      const realtype previousTime = internalTime;
      const bool chartStart = fixedTimeExecution && !constraintProbe &&
          !constraintExecutionEpochs.empty() && modelEvents.size()==0 &&
          outputMode()==OutputMode::Interpolated && !forceFullPublication() &&
          acceptedConstraintCheckpoint.valid && acceptedConstraintCheckpoint.time==previousTime;
      const auto startingBasis=basisEpoch;
      if (fixedTimeExecution) fixedTimeExecution->dense.advance(previousTime, basisEpoch);
      eventWarmStart.clear();
      outputLocalWarmStart.clear();
      for (const auto &execution : constraintComponentExecutions)
        for (const JacobianColumn &column : execution->localScalarColumns)
          outputLocalWarmStart.push_back(
              algebraicAndStateVariablesGetters[column.first](column.second.data()));
      if (marco::runtime::simulation::getOptions().profiling)
        ++epochSolveCalls;
      if (modelEvents.isConfigured()) {
        // 中文：输出点只观测轨迹。允许向更远目标积分，可避免重启后为邻近输出点请求不可表示的极短步。
        // Output is an observation, not a physical stop. Advancing toward a
        // distant integration goal permits dense output immediately after a
        // restart without requesting an unrepresentably short IDA step.
        double stop = std::min(endTime, modelEvents.nextTime(internalTime, endTime));
        if (IDASetStopTime(idaMemory, stop) != IDA_SUCCESS)
          return false;
      }
      const realtype integrationGoal = modelEvents.isConfigured() ? endTime : tout;
      long acceptedStepsBefore = 0;
      if (IDAGetNumSteps(idaMemory, &acceptedStepsBefore) != IDA_SUCCESS)
        return false;
      if (fixedTimeExecution) {
        fixedTimeExecution->inLinearStep = !constraintProbe && !isRuntimeIDAProbeEnabled();
        fixedTimeExecution->linearStepStart = previousTime;
      }
      solveRetVal = IDASolve(idaMemory, integrationGoal, &internalTime, variablesVector,
                             derivativesVector, IDA_ONE_STEP);
      if (fixedTimeExecution) fixedTimeExecution->inLinearStep = false;
      if (solveRetVal != IDA_SUCCESS && solveRetVal != IDA_TSTOP_RETURN &&
          solveRetVal != IDA_ROOT_RETURN) {
        if (pendingBasisSwitch && performPendingBasisSwitch()) {
          internalTime = currentTime;
          solveRetVal = IDA_SUCCESS;
          continue;
        }
        break;
      }
      if (verifyFirstOrderAfterReInit) {
        int currentOrder = 0;
        if (IDAGetCurrentOrder(idaMemory, &currentOrder) != IDA_SUCCESS ||
            currentOrder != 1) {
          std::cerr << "stage6gc_ida_reinit_order_mismatch expected=1 actual="
                    << currentOrder << std::endl;
          return false;
        }
        if (isStage6GRuntimeProbeEnabled()) {
          std::cerr << "[stage6g-runtime-probe] basis_epoch=" << basisEpoch
                    << " event=first_step_after_reinit order=" << currentOrder
                    << " time=" << internalTime << std::endl;
        }
        verifyFirstOrderAfterReInit = false;
      }
      if (!advanceIDAReInitRecovery(internalTime)) {
        return false;
      }
      copyVariablesIntoMARCO(variablesVector, derivativesVector);
      if (modelEvents.isConfigured() &&
          (solveRetVal == IDA_ROOT_RETURN || solveRetVal == IDA_TSTOP_RETURN)) {
        std::vector<int> crossings(modelEvents.size());
        if (solveRetVal == IDA_ROOT_RETURN &&
            IDAGetRootInfo(idaMemory, crossings.data()) != IDA_SUCCESS)
          return false;
        auto timed = modelEvents.timeDirections(internalTime);
        for (size_t i = 0; i < crossings.size(); ++i)
          if (timed[i])
            crossings[i] = timed[i];
        size_t pos = 0;
        for (const auto &execution : constraintComponentExecutions)
          for (const auto &column : execution->localScalarColumns)
            eventWarmStart.emplace_back(column, outputLocalWarmStart.at(pos++));
        outputLocalWarmStart.clear();
        if (!captureModelEventEntry(internalTime))
          return false;
        if (internalTime > tout) {
          // 中文：在原输出网格到达根之前保留旧关系侧与旧基，不能合并浮点相邻的时刻。
          // Retain the old relation/basis configuration until the original
          // output grid reaches the actual root. Never merge adjacent times.
          if (!constraintProbe && !bindOutputStep(previousTime, internalTime)) return false;
          pendingModelEvent = PendingModelEvent{
              internalTime, std::move(crossings), std::move(eventWarmStart)};
          solveRetVal = IDA_SUCCESS;
          break;
        }
        currentTime = internalTime;
        if (!performModelEvents(internalTime, crossings))
          return false;
        solveRetVal = IDA_SUCCESS;
        if (internalTime >= tout)
          break;
        continue;
      }
      auto refreshReturned=[&]() {return refreshConstraintComponents(internalTime);};
      if (!(fixedTimeExecution ? fixedTimeExecution->atReturnedExterior(refreshReturned)
                               : refreshReturned())) {
        if (pendingBasisSwitch && performPendingBasisSwitch()) {
          internalTime = currentTime;
          solveRetVal = IDA_SUCCESS;
          continue;
        }
        return false;
      }
      if (modelEvents.isConfigured() && !modelEvents.update(internalTime))
        return false;
      if (!saveAcceptedConstraintCheckpoint(internalTime))
        return false;
      if (!constraintProbe && !bindOutputStep(previousTime, internalTime)) return false;
      if (chartStart && startingBasis==basisEpoch && fixedTimeExecution->dense.localChart)
        fixedTimeExecution->dense.prior=outputLocalWarmStart;
      if (constraintProbe &&
          !recordConstraintProbeSample("accepted", internalTime,
                                       variablesVector,
                                       derivativesVector)) {
        return false;
      }
      if (internalTime <= previousTime) {
        // 中文：相差一个浮点间距的重启后，首步可能舍入至原时刻；保持输出请求，并检查步数确实增长。
        // An accepted first step after a one-ULP-separated restart can round
        // to the same returned double. It is internal progress, not an output
        // point. Keep the original request and require public IDA step progress.
        long acceptedStepsAfter = 0;
        if (internalTime < previousTime ||
            IDAGetNumSteps(idaMemory, &acceptedStepsAfter) != IDA_SUCCESS ||
            acceptedStepsAfter <= acceptedStepsBefore || !chargeRequiredControl(1)) {
          std::cerr << "[IDA] no representable time/accepted-step progress toward output="
                    << std::setprecision(17) << tout << '\n';
          return false;
        }
        continue;
      }
      if (solveRetVal == IDA_TSTOP_RETURN || solveRetVal == IDA_ROOT_RETURN) {
        break;
      }
    }

    constraintProbeInternalTime = internalTime;
    if (solveRetVal == IDA_SUCCESS && internalTime >= tout) {
      long acceptedSteps = 0;
      if (IDAGetNumSteps(idaMemory, &acceptedSteps) != IDA_SUCCESS)
        return false;
      // 中文：即使内部时刻等于输出时刻，公开向量仍可能是前次插值；仅刚重启且无历史时可直接使用事件向量。
      // The public vectors may still contain the PREVIOUS output interpolant
      // even when the saved internal time equals this output exactly. Reload
      // from IDA history at equality as well. Only a just-reinitialized solver
      // with no history uses its already consistent event vectors directly.
      if ((internalTime != tout || acceptedSteps != 0) &&
          (IDAGetDky(idaMemory, tout, 0, variablesVector) != IDA_SUCCESS ||
           IDAGetDky(idaMemory, tout, 1, derivativesVector) != IDA_SUCCESS)) {
        std::cerr << "[stage6g-runtime-probe] error=output_interpolation_failed"
                  << " output_time=" << tout
                  << " internal_time=" << internalTime << std::endl;
        return false;
      }
      currentTime = tout;
      // 中文：IDA 只插值 outer state；输出 callback 读取共享模型数组前，必须
      // 在同一插值状态重建 component-local variables。probe 也会算 residual，
      // 但数学输出契约不能依赖诊断是否开启。
      // English: IDA interpolates only outer state. Reconstruct component-local
      // variables at that interpolated state before output callbacks read the
      // shared arrays. Probe sampling also evaluates residuals, but the
      // mathematical output contract must not depend on diagnostics.
      copyVariablesIntoMARCO(variablesVector, derivativesVector);
      if (!outputLocalWarmStart.empty()) {
        size_t pos = 0;
        for (const auto &execution : constraintComponentExecutions)
          for (const auto &column : execution->localScalarColumns)
            algebraicAndStateVariablesSetters[column.first](
                outputLocalWarmStart.at(pos++), column.second.data());
      }
      for (const auto &[column, value] : eventWarmStart)
        algebraicAndStateVariablesSetters[column.first](value, column.second.data());
      deferLocal = !constraintProbe && canDeferLocalRecovery(currentTime);
      if (!deferLocal) {
        // 中文：普通发表会覆盖步端分解，同一积分步内也须使其失效。
        // Any normal publication (including the first after a reset)
        // overwrites the endpoint factors, even inside the same IDA step.
        if (fixedTimeExecution) fixedTimeExecution->dense.reset();
        if (!refreshConstraintComponents(currentTime)) return false;
      }
      // 中文：从此处到公共尾部，除再次写入相同插值外层向量外，没有求解或模型修改。
      //       probe 可以执行回调，因此启用 probe 时特意保留原刷新。
      // From here to the common tail there is no solve or model mutation
      // except writing these same interpolated outer vectors again. A probe
      // can evaluate callbacks, so it deliberately keeps the original refresh.
      outputClosureCurrent = !constraintProbe;
      if (constraintProbe &&
          !recordConstraintProbeSample("output", currentTime,
                                       variablesVector,
                                       derivativesVector)) {
        return false;
      }
    } else {
      currentTime = internalTime;
    }
  }

  IDA_PROFILER_STEP_STOP

  if (solveRetVal != IDA_SUCCESS) {
    if (modelEvents.isConfigured()) {
      bool restored = restoreAcceptedConstraintCheckpoint();
      modelEventsFailed = !restored;
      std::cerr << "[IDA] event model solve failed restored=" << restored << std::endl;
      return false;
    }
    if (expectedConstraintFailure) {
      return false;
    }
    if (solveRetVal == IDA_TSTOP_RETURN) {
      return true;
    }

    if (solveRetVal == IDA_ROOT_RETURN) {
      return true;
    }

    if (solveRetVal == IDA_MEM_NULL) {
      std::cerr << "IDASolve - The ida_mem pointer is NULL" << std::endl;
    } else if (solveRetVal == IDA_ILL_INPUT) {
      std::cerr
          << "IDASolve - One of the inputs to IDASolve was illegal, or some "
             "other input to the solver was either illegal or missing"
          << std::endl;
    } else if (solveRetVal == IDA_TOO_MUCH_WORK) {
      std::cerr << "IDASolve - The solver took mxstep internal steps but could "
                   "not reach tout"
                << std::endl;
    } else if (solveRetVal == IDA_TOO_MUCH_ACC) {
      std::cerr << "IDASolve - The solver could not satisfy the accuracy "
                   "demanded by the user for some internal step"
                << std::endl;
    } else if (solveRetVal == IDA_ERR_FAIL) {
      std::cerr << "IDASolve - Error test failures occurred too many times "
                   "during one internal time step or occurred with |h| = hmin"
                << std::endl;
    } else if (solveRetVal == IDA_CONV_FAIL) {
      std::cerr
          << "IDASolve - Convergence test failures occurred too many times "
             "during one internal time step or occurred with |h| = hmin"
          << std::endl;
    } else if (solveRetVal == IDA_LINIT_FAIL) {
      std::cerr
          << "IDASolve - The linear solver’s initialization function failed"
          << std::endl;
    } else if (solveRetVal == IDA_LSETUP_FAIL) {
      std::cerr << "IDASolve - The linear solver’s setup function failed in an "
                   "unrecoverable manner"
                << std::endl;
    } else if (solveRetVal == IDA_LSOLVE_FAIL) {
      std::cerr << "IDASolve - The linear solver’s solve function failed in an "
                   "unrecoverable manner"
                << std::endl;
    } else if (solveRetVal == IDA_CONSTR_FAIL) {
      std::cerr << "IDASolve - The inequality constraints were violated and "
                   "the solver was unable to recover"
                << std::endl;
    } else if (solveRetVal == IDA_REP_RES_ERR) {
      std::cerr
          << "IDASolve - The user’s residual function repeatedly returned a "
             "recoverable error flag, but the solver was unable to recover"
          << std::endl;
    } else if (solveRetVal == IDA_RES_FAIL) {
      std::cerr << "IDASolve - The user’s residual function returned a "
                   "nonrecoverable error flag"
                << std::endl;
    } else if (solveRetVal == IDA_RTFUNC_FAIL) {
      std::cerr << "IDASolve - The rootfinding function failed" << std::endl;
    }

    return false;
  }

  copyVariablesIntoMARCO(variablesVector, derivativesVector);
  if (!outputClosureCurrent && !refreshConstraintComponents(currentTime)) {
    return false;
  }

  if (constraintComponents.empty() && constraintExecutionEpochs.empty() &&
      constraintComponentExecutions.empty() && fixedTimeExecution &&
      fixedTimeExecution->publication && fixedTimeExecution->publication->coversRatesOnly()) {
    return prepareFixedStatePoint(currentTime, FixedPointPurpose::StableRateOutput);
  }
  if (deferLocal) {
    auto &step = fixedTimeExecution->dense;
    struct End {
      DenseOutputStep &step;
      ~End() { step.preparing = false; }
    } end{step};
    if (outputMode() == OutputMode::Interpolated && step.brackets(currentTime)) {
      if (!observeInterior(currentTime)) {
        const bool restored = restoreAcceptedConstraintCheckpoint();
        modelEventsFailed |= !restored;
        std::cerr << "[IDA] invalid interior observation restored=" << restored << '\n';
        return false;
      }
    } else {
      step.preparing = true;
      if (!makePublishedPointConsistent(currentTime)) return false;
    }
    step.observed = true;
    return true;
  }
  return makePublishedPointConsistent(currentTime);
}

realtype IDAInstance::getCurrentTime() const { return currentTime; }

int IDAInstance::residualFunction(realtype time, N_Vector variables,
                                  N_Vector derivatives, N_Vector residuals,
                                  void *userData) try {
  IDA_PROFILER_RESIDUALS_CALL_COUNTER_INCREMENT
  static std::atomic<uint64_t> residualCallCounter{0};
  const bool runtimeProbe = isRuntimeIDAProbeEnabled();
  uint64_t residualCall = runtimeProbe ? ++residualCallCounter : 0;
  auto residualStart = runtimeProbe ? std::chrono::steady_clock::now()
                                   : std::chrono::steady_clock::time_point{};

  if (runtimeProbe) {
    std::cerr << "[ida-runtime-probe] residual begin call=" << residualCall
              << " time=" << time << std::endl;
  }

  realtype *rval = N_VGetArrayPointer(residuals);
  auto *instance = static_cast<IDAInstance *>(userData);
  if (!instance->validateBatchRegistration()) return -1;
  if (marco::runtime::simulation::getOptions().profiling)
    ++instance->epochResidualCalls;

  // 中文：先把 IDA 试探值写回 MARCO 数组并求解 local closure，随后 outer
  // residual 才读取完整一致状态。
  // English: Copy IDA trial values into MARCO arrays and solve local closure
  // first, so outer residuals observe a complete consistent state.
  instance->copyVariablesIntoMARCO(variables, derivatives);
  int localSolveResult = instance->solveConstraintComponents(time);
  if (localSolveResult != 0) {
    return localSolveResult < 0 ? -1 : 1;
  }
  if (instance->modelEvents.isConfigured() && !instance->modelEvents.update(time))
    return -1;

  DirectTraversal rowValues(*instance, time);
  IDA_PROFILER_RESIDUALS_START

  // C2 is already restored. An admitted whole family produces its own
  // complete range once. A partially written failure never retries scalars.
  // C2 已闭合。整族回调只执行一次，失败不重试部分写过的标量行。
  int batchStatus = 0;
  std::atomic<int> algebraicCallbackStatus{0};

  instance->visitDirectFamilies(
      EquationsParallelIterationKind::Residuals, false, time, 0, rval, batchStatus,
      [&](Equation eq, const std::vector<int64_t> &equationIndices,
          const DirectSeeds &, bool whole) {
        assert(equationIndices.size() == instance->getEquationRank(eq));
        rowValues.selectEquation(eq);

        uint64_t equationArrayOffset = instance->equationOffsets[eq];

        if (batchStatus)
          return;
        if (whole) {
          const auto &batch = instance->batchResidualFunctions[eq];
          if (marco::runtime::simulation::getOptions().profiling)
            ++instance->epochBatchResidualCalls;
          auto invoke = [&] {
            return batch.function(time, rval + equationArrayOffset, batch.count);
          };
          batchStatus = instance->fixedTimeTrialActive()
              ? AlgebraicExecution::invokeCallback(invoke) : invoke();
          if (!batchStatus)
            for (uint64_t i = 0; i < batch.count; ++i)
              if (!std::isfinite(rval[equationArrayOffset + i])) {
                batchStatus = 1;
                break;
              }
          return;
        }

        uint64_t offset = equationArrayOffset +
            getEquationFlatIndex(equationIndices, instance->equationRanges[eq]);

        auto residualFn = instance->residualFunctions[eq];
        auto *eqIndicesPtr = equationIndices.data();

        if (marco::runtime::simulation::getOptions().profiling)
          ++instance->epochScalarResidualCalls;
        double residualFunctionResult = 0;
        if (instance->fixedTimeTrialActive()) {
          int status = AlgebraicExecution::invokeCallback([&] {
            residualFunctionResult = residualFn(time, eqIndicesPtr);
            return std::isfinite(residualFunctionResult) ? 0 : 1;
          });
          if (status) {
            if (status < 0) algebraicCallbackStatus.store(-1);
            else { int expected = 0; algebraicCallbackStatus.compare_exchange_strong(expected, 1); }
            return;
          }
        } else {
          residualFunctionResult = residualFn(time, eqIndicesPtr);
        }
        *(rval + offset) = residualFunctionResult;
      });

  IDA_PROFILER_RESIDUALS_STOP

  if (int status = algebraicCallbackStatus.load())
    return status;

  if (batchStatus)
    return batchStatus < 0 ? -1 : 1;

  rowValues.finish();
  if (runtimeProbe) {
    std::cerr << "[ida-runtime-probe] residual done call=" << residualCall
              << " elapsed_ms=" << elapsedMillisecondsSince(residualStart)
              << std::endl;
  }

  if (marco::runtime::simulation::getOptions().debug) {
    std::cerr << "[IDA] Residuals function called" << std::endl;
    std::cerr << "Variables:" << std::endl;
    instance->printVariablesVector(variables);
    std::cerr << "Derivatives:" << std::endl;
    instance->printDerivativesVector(derivatives);
    std::cerr << "Residuals vector:" << std::endl;
    instance->printResidualsVector(residuals);
  }

  return IDA_SUCCESS;
} catch (...) {
  // 中文：所有 worker 已完成，向 SUNDIALS 返回致命状态；恢复在外层事务，
  // 不能在回调中重入 IDA 或使异常穿越 C 栈。
  // Workers have joined. Return a fatal status to SUNDIALS; the outer
  // transaction restores state, without reentering IDA from its callback.
  static_cast<IDAInstance *>(userData)->expectedConstraintFailure = true;
  std::cerr << "[IDA] residual callback exception\n";
  return -1;
}

int IDAInstance::jacobianMatrix(realtype time, realtype alpha,
                                N_Vector variables, N_Vector derivatives,
                                N_Vector residuals, SUNMatrix jacobianMatrix,
                                void *userData, N_Vector tempv1,
                                N_Vector tempv2, N_Vector tempv3) {
  const int status = assembleJacobian(JacobianPurpose::Integration, time, alpha, variables,
                                      derivatives, residuals, jacobianMatrix, userData);
  auto &instance = *static_cast<IDAInstance *>(userData);
  if (status == 0 && instance.fixedTimeExecution &&
      instance.fixedTimeExecution->integrationCorrector)
    instance.fixedTimeExecution->integrationCorrector->noteIntegrationJacobian();
  return status;
}

int IDAInstance::assembleJacobian(JacobianPurpose purpose,
    realtype time, realtype alpha, N_Vector variables, N_Vector derivatives,
    N_Vector residuals, SUNMatrix jacobianMatrix, void *userData) try {
  IDA_PROFILER_PARTIAL_DERIVATIVES_CALL_COUNTER_INCREMENT
  static std::atomic<uint64_t> jacobianCallCounter{0};
  const bool runtimeProbe = isRuntimeIDAProbeEnabled();
  uint64_t jacobianCall = runtimeProbe ? ++jacobianCallCounter : 0;
  auto jacobianStart = runtimeProbe ? std::chrono::steady_clock::now()
                                   : std::chrono::steady_clock::time_point{};

  if (runtimeProbe) {
    std::cerr << "[ida-runtime-probe] jacobian begin call=" << jacobianCall
              << " time=" << time << " alpha=" << alpha << std::endl;
  }

  auto *instance = static_cast<IDAInstance *>(userData);
  if (!instance->validateBatchRegistration()) return -1;
  // 中文：数值不能跨该作用域存活；同实例重入在写模型状态前拒绝，不同实例各有独立工作区。
  //       异常和所有失败路径都会释放作用域。
  // No numerical value may survive this scope. A reentrant call on this same
  // instance is rejected before writing model state; different instances own
  // independent workspaces. Exceptions and every failure path release it.
  if (instance->batchPreparedScopeActive) return -1;
  struct PreparedScope {
    IDAInstance *owner;
    explicit PreparedScope(IDAInstance *owner) : owner(owner) {
      owner->batchPreparedScopeActive = !owner->batchPreparedGroups.empty();
      for (auto &group : owner->batchPreparedGroups)
        std::fill(group.ready.begin(), group.ready.end(), 0);
    }
    ~PreparedScope() {
      if (marco::runtime::simulation::getOptions().profiling)
        for (auto &group : owner->batchPreparedGroups)
          owner->epochPreparedPrimalValues +=
              std::count(group.ready.begin(), group.ready.end(), uint8_t(1));
      owner->batchPreparedScopeActive = false;
    }
  } preparedScope(instance);
  if (marco::runtime::simulation::getOptions().profiling)
    ++instance->epochJacobianCalls;

  // 中文：Jacobian 使用同一 local closure 状态，普通 AD 先生成 direct outer
  // 项，再由 applyConstraintSchur 加入局部变量的隐式响应。
  // English: Jacobian evaluation uses the same local-closure state. Ordinary AD
  // produces direct outer terms before applyConstraintSchur adds the implicit
  // response of local variables.
  instance->copyVariablesIntoMARCO(variables, derivatives);
  int localSolveResult = instance->solveConstraintComponents(time);
  if (localSolveResult != 0) {
    return localSolveResult < 0 ? -1 : 1;
  }
  if (instance->modelEvents.isConfigured() && !instance->modelEvents.update(time))
    return -1;

  // 中文：向量方程的每个有效坐标对应雅可比中的一个标量行。
  // For every vectorized equation, compute its row within the Jacobian
  // matrix.
  IDA_PROFILER_PARTIAL_DERIVATIVES_START

  FixedStatePointExecution *point = nullptr;
  if (purpose == JacobianPurpose::FixedStatePoint &&
      instance->fixedTimeExecution && instance->fixedTimeExecution->point &&
      instance->fixedTimeExecution->point->isActive() &&
      instance->fixedTimeExecution->point->needsPhysicalResidualScale())
    point = instance->fixedTimeExecution->point.get();
  if (point) {
    uint64_t bytes;
    if (!PreparationAccounting::multiply(instance->nonZeroValuesNumber,
            sizeof(std::pair<sunindextype, double>), bytes) ||
        !instance->chargeRequiredPreparation(instance->nonZeroValuesNumber, bytes) ||
        !instance->chargeRequiredPreparation(instance->scalarVariablesNumber)) {
      IDA_PROFILER_PARTIAL_DERIVATIVES_STOP
      return -1;
    }
  }
  // Both registrations use exactly the same legacy value seed for an outer
  // algebraic column. Capture its direct term before either Schur projection.
  // State directions, both response traversals and both projections stay fresh.
  // 中文：只复用同一点代数列的直接偏导；两次完整响应各自投影，状态率另算。
  const bool shareAlgebraicDirect = point && alpha == 0 &&
                                    SM_SPARSETYPE_S(jacobianMatrix) == CSR_MAT;
  auto fillDirect = [&](JacobianPurpose directPurpose) -> int {
  auto *fixed = instance->fixedTimeExecution.get();
  // Lease ownership follows the outer trial, including the two column seeds.
  // 中文：使用外层试探目的。独立方向只共享写后且种子无关的原值。
  DirectTraversal valuesLease(*instance, time, purpose);
  const uint64_t generation = valuesLease.generation();
  int batchStatus = 0;
  std::atomic<int> algebraicCallbackStatus{0};
  instance->visitDirectFamilies(
      EquationsParallelIterationKind::Jacobian,
      purpose == JacobianPurpose::Integration &&
          directPurpose == JacobianPurpose::Integration,
      time, alpha, nullptr, batchStatus,
      [&](Equation eq, const std::vector<int64_t> &equationIndices,
          const DirectSeeds &jacobianSeedsMap, bool whole) {
        if (batchStatus)
          return;
        valuesLease.selectEquation(eq);
        if (whole) {
          auto invoke = [&] { return instance->evaluateBatchJacobian(eq, time, alpha); };
          batchStatus = instance->fixedTimeTrialActive()
              ? AlgebraicExecution::invokeCallback(invoke) : invoke();
          return;
        }
        uint64_t equationArrayOffset = instance->equationOffsets[eq];
        uint64_t equationScalarOffset =
            getEquationFlatIndex(equationIndices, instance->equationRanges[eq]);

        uint64_t scalarEquationIndex =
            equationArrayOffset + equationScalarOffset;

        assert(scalarEquationIndex < instance->getNumOfScalarEquations());

        auto &row = instance->jacobianMatrixData[scalarEquationIndex];
        for (auto &entry : row) entry.second = 0.0;
        const bool sorted = orderedColumns(row);
        const auto directColumns =
            instance->computeAccessedJacobianColumns(
                eq, equationIndices.data(), false);

        // 中文：偏导按该行实际访问的标量变量定位。
        // For every scalar variable with respect to which the equation must be
        // partially differentiated.
        for (const JacobianColumn &column : directColumns) {
          Variable variable = column.first;
          const auto &variableIndices = column.second;

          uint64_t variableArrayOffset = instance->variableOffsets[variable];

          uint64_t variableScalarOffset = getVariableFlatIndex(
              instance->variablesDimensions[variable], column.second);

          const auto index = static_cast<sunindextype>(variableArrayOffset + variableScalarOffset);
          auto entry = findColumn(row, index, sorted);
          if (entry == row.end()) {
            algebraicCallbackStatus.store(-1);
            return;
          }
          const bool sharedColumn = shareAlgebraicDirect &&
              instance->getVariableKind(variable) == VariableKind::ALGEBRAIC &&
              !instance->isLocalVariable(variable);
          if (sharedColumn && directPurpose == JacobianPurpose::FixedStatePoint) {
            const auto *starts = SUNSparseMatrix_IndexPointers(jacobianMatrix);
            const auto slot = starts[scalarEquationIndex] + (entry - row.begin());
            if (slot >= starts[scalarEquationIndex + 1] ||
                SUNSparseMatrix_IndexValues(jacobianMatrix)[slot] != index) {
              algebraicCallbackStatus.store(-1);
              return;
            }
            entry->second = SUNSparseMatrix_Data(jacobianMatrix)[slot];
            continue;
          }
          double jacobianFunctionResult = 0;
          {
            auto jacobianFunction =
                instance->jacobianFunctions[eq][variable].first;
            auto seedsMapIt = jacobianSeedsMap.find(variable);
            if (seedsMapIt == jacobianSeedsMap.end() || !jacobianFunction) {
              algebraicCallbackStatus.store(-1);
              return;
            }

            if (marco::runtime::simulation::getOptions().profiling)
              ++instance->epochScalarJacobianCalls;
            auto invoke = [&] {
              if (generation && alpha == 0 && fixed->publication->hasSharedPartials()) {
                const bool rate = directPurpose == JacobianPurpose::FixedStatePoint &&
                                  instance->stateVariablesMapping.count(variable);
                int read = fixed->publication->readPartial(generation,eq,equationScalarOffset,
                    variable,variableScalarOffset,rate,jacobianFunctionResult);
                if (read) return read > 0 ? 0 : -1;
              }
              if (directPurpose == JacobianPurpose::FixedStatePoint || sharedColumn)
                return instance->evaluatePointJacobianEntry(eq, column,
                    equationIndices.data(), time, seedsMapIt->second.data(),
                    seedsMapIt->second.size(), jacobianFunctionResult) == 0 ? 0 : -1;
              jacobianFunctionResult = jacobianFunction(
                  time, equationIndices.data(), variableIndices.data(), alpha,
                  instance->memoryPoolId, seedsMapIt->second.data());
              return std::isfinite(jacobianFunctionResult) ? 0 : 1;
            };
            if (directPurpose == JacobianPurpose::FixedStatePoint || instance->fixedTimeTrialActive()) {
              int status = AlgebraicExecution::invokeCallback(invoke);
              if (status) {
                if (status < 0) algebraicCallbackStatus.store(-1);
                else { int expected = 0; algebraicCallbackStatus.compare_exchange_strong(expected, 1); }
                return;
              }
            } else {
              invoke();
            }
          }

          entry->second = jacobianFunctionResult;
        }
      });

  if (int status = algebraicCallbackStatus.load()) {
    return status;
  }
  if (batchStatus == 0) valuesLease.finish();
  return batchStatus;
  };
  int directStatus = fillDirect(point ? JacobianPurpose::Integration : purpose);
  if (directStatus) {
    IDA_PROFILER_PARTIAL_DERIVATIVES_STOP
    return directStatus;
  }
  if (shareAlgebraicDirect &&
      (!instance->chargeRequiredPreparation(instance->nonZeroValuesNumber) ||
       !writeJacobianRows(jacobianMatrix, instance->jacobianMatrixData,
                          instance->nonZeroValuesNumber))) {
    IDA_PROFILER_PARTIAL_DERIVATIVES_STOP
    return -1;
  }

  std::function<bool()> advancePointDirection;
  if (point)
    advancePointDirection = [&] {
      return point->capturePhysicalJacobian(instance->jacobianMatrixData) &&
             fillDirect(JacobianPurpose::FixedStatePoint) == 0;
    };
  if (shareAlgebraicDirect && instance->fixedTimeExecution->checkingInitial) {
    int status = instance->fixedTimeExecution->checkingInitial->pointMatrix(
        time, advancePointDirection);
    IDA_PROFILER_PARTIAL_DERIVATIVES_STOP
    return status;
  }
  if (purpose == JacobianPurpose::Integration) {
    auto route = AugmentedLinearSolver::assemble(*instance, jacobianMatrix, time, alpha);
    if (route != AugmentedLinearSolver::Result::Schur) {
      IDA_PROFILER_PARTIAL_DERIVATIVES_STOP
      return route == AugmentedLinearSolver::Result::Ready ? 0 : -1;
    }
  }
  if (!instance->applyConstraintSchur(time, alpha, purpose, advancePointDirection)) {
    IDA_PROFILER_PARTIAL_DERIVATIVES_STOP
    return -1;
  }

  // 中文：点一致化和局部代数求解器仍使用原 CSR 布局。
  // Point consistency and local algebraic solvers request the original CSR.
  if (SM_SPARSETYPE_S(jacobianMatrix) == CSC_MAT) {
    if (!instance->writeIntegrationJacobian(jacobianMatrix)) {
      IDA_PROFILER_PARTIAL_DERIVATIVES_STOP
      return -1;
    }
  } else if (!writeJacobianRows(jacobianMatrix, instance->jacobianMatrixData,
                                instance->nonZeroValuesNumber)) {
    IDA_PROFILER_PARTIAL_DERIVATIVES_STOP
    return -1;
  }

  IDA_PROFILER_PARTIAL_DERIVATIVES_STOP

  if (runtimeProbe) {
    std::cerr << "[ida-runtime-probe] jacobian done call=" << jacobianCall
              << " elapsed_ms=" << elapsedMillisecondsSince(jacobianStart)
              << std::endl;
  }

  if (marco::runtime::simulation::getOptions().debug) {
    std::cerr << "[IDA] Jacobian matrix function called" << std::endl;
    std::cerr << "Time: " << time << std::endl;
    std::cerr << "Alpha: " << alpha << std::endl;
    std::cerr << "Variables:" << std::endl;
    instance->printVariablesVector(variables);
    std::cerr << "Derivatives:" << std::endl;
    instance->printDerivativesVector(derivatives);
    std::cerr << "Residuals vector:" << std::endl;
    instance->printResidualsVector(residuals);
    std::cerr << "Jacobian matrix:" << std::endl;
    instance->printJacobianMatrix(jacobianMatrix);
  }

  return IDA_SUCCESS;
} catch (...) {
  static_cast<IDAInstance *>(userData)->expectedConstraintFailure = true;
  std::cerr << "[IDA] Jacobian callback exception\n";
  return -1;
}

uint64_t IDAInstance::getNumOfArrayVariables() const {
  return variablesDimensions.size();
}

uint64_t IDAInstance::getNumOfScalarVariables() const {
  return scalarVariablesNumber;
}

VariableKind IDAInstance::getVariableKind(Variable variable) const {
  auto it = stateVariablesMapping.find(variable);
  auto endIt = stateVariablesMapping.end();
  return it == endIt ? VariableKind::ALGEBRAIC : VariableKind::STATE;
}

uint64_t IDAInstance::getVariableFlatSize(Variable variable) const {
  if (isLocalVariable(variable)) {
    return 0;
  }
  uint64_t result = 1;

  for (uint64_t dimension : variablesDimensions[variable]) {
    result *= dimension;
  }

  return result;
}

uint64_t IDAInstance::getNumOfVectorizedEquations() const {
  return equationRanges.size();
}

uint64_t IDAInstance::getNumOfScalarEquations() const {
  return scalarEquationsNumber;
}

uint64_t IDAInstance::getEquationRank(Equation equation) const {
  return equationRanges[equation].size();
}

uint64_t IDAInstance::getEquationFlatSize(Equation equation) const {
  assert(equation < getNumOfVectorizedEquations());
  if (isLocalEquation(equation)) {
    return 0;
  }
  return getDeclaredEquationFlatSize(equation);
}

uint64_t IDAInstance::getDeclaredEquationFlatSize(Equation equation) const {
  assert(equation < getNumOfVectorizedEquations());
  uint64_t result = 1;

  for (const Range &range : equationRanges[equation]) {
    if (range.end <= range.begin)
      return 0;
    const uint64_t extent = static_cast<uint64_t>(range.end) -
                            static_cast<uint64_t>(range.begin);
    if (result > std::numeric_limits<uint64_t>::max() / extent)
      return 0;
    result *= extent;
  }

  return result;
}

uint64_t IDAInstance::getVariableRank(Variable variable) const {
  return variablesDimensions[variable].rank();
}

void IDAInstance::iterateAccessedArrayVariables(
    Equation equation, std::function<void(Variable)> callback) const {
  if (precomputedAccesses) {
    std::set<Variable> visited;
    if (equation < variableAccesses.size()) {
      for (const auto &access : variableAccesses[equation]) {
        if (isLocalVariable(access.first)) {
          continue;
        }
        if (visited.insert(access.first).second) {
          callback(access.first);
        }
      }
    }
    if (equation < variableRangeAccesses.size()) {
      for (const auto &access : variableRangeAccesses[equation]) {
        if (isLocalVariable(access.first)) {
          continue;
        }
        if (visited.insert(access.first).second) {
          callback(access.first);
        }
      }
    }
  } else {
    uint64_t numOfArrayVariables = getNumOfArrayVariables();

    for (Variable variable = 0; variable < numOfArrayVariables; ++variable) {
      if (isLocalVariable(variable)) {
        continue;
      }
      callback(variable);
    }
  }
}

// 中文：由方程坐标确定当前行需写入的列和各列对应的求导变量。
/// Determine which of the columns of the current Jacobian row has to be
/// populated, and with respect to which variable the partial derivative has
/// to be performed. The row is determined by the indices of the equation.
std::vector<JacobianColumn>
IDAInstance::computeAccessedJacobianColumns(
    Equation eq, const int64_t *equationIndices,
    bool includeLocalVariables) const {
  std::set<JacobianColumn> uniqueColumns;

  if (precomputedAccesses) {
    if (eq < variableAccesses.size()) {
      for (const auto &access : variableAccesses[eq]) {
        Variable variable = access.first;
        if (!includeLocalVariables && isLocalVariable(variable)) {
          continue;
        }
        AccessFunction accessFunction = access.second;

        uint64_t variableRank = getVariableRank(variable);

        std::vector<uint64_t> variableIndices;
        variableIndices.resize(variableRank, 0);
        accessFunction(equationIndices, variableIndices.data());

        bool accessOutOfBounds = false;

        for (uint64_t i = 0; i < variableRank; ++i) {
          if (variableIndices[i] >= variablesDimensions[variable][i]) {
            accessOutOfBounds = true;
            break;
          }
        }

        if (accessOutOfBounds) {
          // 中文：边界模板可能指向域外邻点，不能为这些坐标登记雅可比非零元。
          // Precomputed affine accesses may describe boundary stencils. On
          // boundary rows, out-of-range neighbors cannot be Jacobian nonzeros.
          continue;
        }

        uniqueColumns.insert({variable, variableIndices});
      }
    }

    if (eq < variableRangeAccesses.size()) {
      for (const auto &[variable, range] : variableRangeAccesses[eq]) {
        if (!includeLocalVariables && isLocalVariable(variable)) {
          continue;
        }
        if (range.size() != getVariableRank(variable)) {
          continue;
        }
        for (auto indices = MultidimensionalRangeIterator::begin(range),
                  end = MultidimensionalRangeIterator::end(range);
             indices != end; ++indices) {
          std::vector<uint64_t> variableIndices(range.size(), 0);
          const int64_t *current = *indices;
          bool outOfBounds = false;
          for (size_t dimension = 0; dimension < range.size(); ++dimension) {
            if (current[dimension] < 0 ||
                static_cast<uint64_t>(current[dimension]) >=
                    variablesDimensions[variable][dimension]) {
              outOfBounds = true;
              break;
            }
            variableIndices[dimension] =
                static_cast<uint64_t>(current[dimension]);
          }
          if (!outOfBounds) {
            uniqueColumns.insert({variable, std::move(variableIndices)});
          }
        }
      }
    }
  } else {
    uint64_t numOfArrayVariables = getNumOfArrayVariables();

    for (Variable variable = 0; variable < numOfArrayVariables; ++variable) {
      if (!includeLocalVariables && isLocalVariable(variable)) {
        continue;
      }
      const auto &dimensions = variablesDimensions[variable];

      for (auto indices = dimensions.indicesBegin(),
                end = dimensions.indicesEnd();
           indices != end; ++indices) {
        JacobianColumn column(variable, {});

        for (size_t dim = 0; dim < dimensions.rank(); ++dim) {
          column.second.push_back((*indices)[dim]);
        }

        uniqueColumns.insert(std::move(column));
      }
    }
  }

  // 中文：set 已按变量和索引元组字典序排序；逐轴“任一轴更小”的比较不构成严格弱序，会让两方向同时小于。
  // The set already orders (variable, index tuple) lexicographically.
  // Re-sorting with a per-axis "any less" comparison is not a strict weak
  // order: both (0,1)<(1,0) and its reverse would compare true.
  return {uniqueColumns.begin(), uniqueColumns.end()};
}

std::vector<JacobianColumn>
IDAInstance::computeJacobianColumns(Equation eq,
                                    const int64_t *equationIndices) const {
  std::set<JacobianColumn> columns;
  for (const JacobianColumn &column :
       computeAccessedJacobianColumns(eq, equationIndices, false)) {
    columns.insert(column);
  }

  std::vector<JacobianColumn> allAccesses =
      computeAccessedJacobianColumns(eq, equationIndices, true);
  for (const auto &execution : constraintComponentExecutions) {
    if (std::find(execution->outerResidualConsumers.begin(),
                  execution->outerResidualConsumers.end(),
                  eq) == execution->outerResidualConsumers.end()) {
      continue;
    }

    std::set<uint64_t> localComponents;
    for (const JacobianColumn &column : allAccesses) {
      auto component = execution->localColumnComponents.find(column);
      if (component != execution->localColumnComponents.end()) {
        localComponents.insert(component->second);
      }
    }
    for (uint64_t localComponent : localComponents) {
      auto coupling =
          execution->componentOuterCouplingColumns.find(localComponent);
      if (coupling != execution->componentOuterCouplingColumns.end()) {
        columns.insert(coupling->second.begin(), coupling->second.end());
      }
    }
  }

  return {columns.begin(), columns.end()};
}

// 中文：预先确定雅可比非零位置和容量，数值求值期间无需重复发现列结构。
/// Compute the number of non-zero values in the Jacobian Matrix. Also
/// compute the column indexes of all non-zero values in the Jacobian Matrix.
/// This allows to avoid the recomputation of such indexes during the
/// Jacobian evaluation.
void IDAInstance::rebuildJacobianMatrixStorage() {
  // 中文：basis/epoch 切换会改变 active outer rows 与 columns；重建只遍历 outer
  // descriptors，local closure 的 J_zz 仍由各 execution-group KINSOL 独立持有。
  // English: A basis/epoch switch changes active outer rows and columns. This
  // rebuild visits only outer descriptors; each execution-group KINSOL keeps
  // its local J_zz storage independently.
  jacobianMatrixData.clear();
  jacobianMatrixData.resize(scalarEquationsNumber);
  nonZeroValuesNumber = 0;

  std::vector<int64_t> equationIndices;
  for (Equation equation = 0; equation < getNumOfVectorizedEquations();
       ++equation) {
    if (isLocalEquation(equation)) {
      continue;
    }

    getEquationBeginIndices(equation, equationIndices);
    do {
      uint64_t scalarEquationIndex =
          equationOffsets[equation] +
          getEquationFlatIndex(equationIndices, equationRanges[equation]);
      std::vector<JacobianColumn> columns =
          computeJacobianColumns(equation, equationIndices.data());
      jacobianMatrixData[scalarEquationIndex].resize(columns.size());
      // 中文：批量切向只更新数值，重启后须重新绑定列号，否则默认值会将所有项指向第零列。
      // Batch tangents replace numerical values only. Rebuild their column
      // identities from the same registered access map after every restart;
      // value-initialized pairs would otherwise all designate column zero.
      for (size_t i = 0; i < columns.size(); ++i) {
        const auto &[variable, indices] = columns[i];
        jacobianMatrixData[scalarEquationIndex][i].first =
            variableOffsets[variable] +
            getVariableFlatIndex(variablesDimensions[variable], indices);
      }
      nonZeroValuesNumber += columns.size();
    } while (advanceEquationIndices(equationIndices,
                                    equationRanges[equation]));
  }
}

void IDAInstance::copyVariablesFromMARCO(
    N_Vector algebraicAndStateVariablesVector,
    N_Vector derivativeVariablesVector) {
  if (marco::runtime::simulation::getOptions().debug) {
    std::cerr << "[IDA] Copying variables from MARCO" << std::endl;
  }

  IDA_PROFILER_COPY_VARS_FROM_MARCO_START

  realtype *varsPtr = N_VGetArrayPointer(algebraicAndStateVariablesVector);
  realtype *dersPtr = N_VGetArrayPointer(derivativeVariablesVector);
  uint64_t numOfArrayVariables = getNumOfArrayVariables();

  for (Variable var = 0; var < numOfArrayVariables; ++var) {
    // 中文：component-local blocks 直接读写 MARCO 原数组并由 local solver 管理，
    // 不能再次复制到 outer IDA vector。
    // English: Component-local blocks access original MARCO arrays and belong
    // to the local solver, so they must not be copied into the outer IDA
    // vector again.
    if (isLocalVariable(var)) {
      continue;
    }

    uint64_t offset = variableOffsets[var];
    auto getterFn = algebraicAndStateVariablesGetters[var];
    const auto derivativeVariablePositionIt = stateVariablesMapping.find(var);
    const bool state = derivativeVariablePositionIt != stateVariablesMapping.end();
    if (!marco::runtime::simulation::getOptions().debug &&
        ContiguousVarRun::transfer<false>(
            varsPtr + offset, dersPtr + offset, variableOffsets[var+1]-offset,
            getterFn.slot, state, state ? derivativeVariablesGetters[
                derivativeVariablePositionIt->second].slot : nullptr))
      continue;
    std::vector<uint64_t> varIndices;
    getVariableBeginIndices(var, varIndices);
    do {
      assert(offset == variableOffsets[var] +
                       getVariableFlatIndex(variablesDimensions[var], varIndices.data()));
      auto value = static_cast<realtype>(getterFn(varIndices.data()));
      varsPtr[offset] = value;

      if (marco::runtime::simulation::getOptions().debug) {
        std::cerr << "Got var " << var << " ";
        printIndices(varIndices);
        std::cerr << " with value " << std::fixed << std::setprecision(9)
                  << value << std::endl;
      }

      // 中文：只有状态坐标才有独立的物理导数入口。
      // Get the derivative variable, if the variable was a state.

      if (derivativeVariablePositionIt != stateVariablesMapping.end()) {
        auto derGetterFn =
            derivativeVariablesGetters[derivativeVariablePositionIt->second];

        auto derValue = static_cast<realtype>(derGetterFn(varIndices.data()));

        dersPtr[offset] = derValue;

        if (marco::runtime::simulation::getOptions().debug) {
          std::cerr << "Got der(var " << var << ") ";
          printIndices(varIndices);
          std::cerr << " with value " << std::fixed << std::setprecision(9)
                    << derValue << std::endl;
        }
      }
      ++offset;
    } while (advanceVariableIndices(varIndices, variablesDimensions[var]));
  }

  IDA_PROFILER_COPY_VARS_FROM_MARCO_STOP
}

void IDAInstance::copyVariablesIntoMARCO(
    N_Vector algebraicAndStateVariablesVector,
    N_Vector derivativeVariablesVector) {
  if (marco::runtime::simulation::getOptions().debug) {
    std::cerr << "[IDA] Copying variables into MARCO" << std::endl;
  }

  IDA_PROFILER_COPY_VARS_INTO_MARCO_START

  realtype *varsPtr = N_VGetArrayPointer(algebraicAndStateVariablesVector);
  realtype *dersPtr = N_VGetArrayPointer(derivativeVariablesVector);
  uint64_t numOfArrayVariables = getNumOfArrayVariables();

  for (Variable var = 0; var < numOfArrayVariables; ++var) {
    // 中文：与 copy-from 对称跳过 local blocks，避免 outer accepted state 覆盖
    // 刚由 constraint closure 重建的 dependent values。
    // English: Symmetrically skip local blocks so the outer accepted state
    // cannot overwrite dependent values just reconstructed by the constraint
    // closure.
    if (isLocalVariable(var)) {
      continue;
    }

    uint64_t offset = variableOffsets[var];
    const auto derivativeVariablePositionIt = stateVariablesMapping.find(var);
    auto setterFn = algebraicAndStateVariablesSetters[var];
    const bool state = derivativeVariablePositionIt != stateVariablesMapping.end();
    if (!marco::runtime::simulation::getOptions().debug &&
        ContiguousVarRun::transfer<true>(
            varsPtr + offset, dersPtr + offset, variableOffsets[var+1]-offset,
            setterFn.slot, state, state ? derivativeVariablesSetters[
                derivativeVariablePositionIt->second].slot : nullptr))
      continue;
    std::vector<uint64_t> varIndices;
    getVariableBeginIndices(var, varIndices);
    do {
      assert(offset == variableOffsets[var] +
                       getVariableFlatIndex(variablesDimensions[var],varIndices.data()));
      auto value = static_cast<double>(varsPtr[offset]);

      if (marco::runtime::simulation::getOptions().debug) {
        std::cerr << "Setting var " << var << " ";
        printIndices(varIndices);
        std::cerr << " to " << value << std::endl;
      }

      setterFn(value, varIndices.data());

      assert([&]() -> bool {
        auto getterFn = algebraicAndStateVariablesGetters[var];
        return getterFn(varIndices.data()) == value;
      }() && "Variable value not set correctly");

      // 中文：写回导数时沿用对应状态的坐标。
      // Set the derivative variable, if the variable was a state.

      if (derivativeVariablePositionIt != stateVariablesMapping.end()) {
        auto derSetterFn =
            derivativeVariablesSetters[derivativeVariablePositionIt->second];

        auto derValue = static_cast<double>(dersPtr[offset]);

        if (marco::runtime::simulation::getOptions().debug) {
          std::cerr << "Setting der(var " << var << ") ";
          printIndices(varIndices);
          std::cerr << " to " << derValue << std::endl;
        }

        derSetterFn(derValue, varIndices.data());

        assert([&]() -> bool {
          auto derGetterFn =
              derivativeVariablesGetters[derivativeVariablePositionIt->second];

          return derGetterFn(varIndices.data()) == derValue;
        }() && "Derivative value not set correctly");
      }
      ++offset;
    } while (advanceVariableIndices(varIndices, variablesDimensions[var]));
  }

  IDA_PROFILER_COPY_VARS_INTO_MARCO_STOP
}

void IDAInstance::getVariableBeginIndices(
    Variable variable, std::vector<uint64_t> &indices) const {
  uint64_t variableRank = getVariableRank(variable);
  indices.resize(variableRank);

  for (uint64_t i = 0; i < variableRank; ++i) {
    indices[i] = 0;
  }
}

void IDAInstance::getVariableEndIndices(Variable variable,
                                        std::vector<uint64_t> &indices) const {
  uint64_t variableRank = getVariableRank(variable);
  indices.resize(variableRank);

  for (uint64_t i = 0; i < variableRank; ++i) {
    indices[i] = variablesDimensions[variable][i];
  }
}

void IDAInstance::getEquationBeginIndices(Equation equation,
                                          std::vector<int64_t> &indices) const {
  uint64_t equationRank = getEquationRank(equation);
  indices.resize(equationRank);

  for (uint64_t i = 0; i < equationRank; ++i) {
    indices[i] = equationRanges[equation][i].begin;
  }
}

void IDAInstance::getEquationEndIndices(Equation equation,
                                        std::vector<int64_t> &indices) const {
  uint64_t equationRank = getEquationRank(equation);
  indices.resize(equationRank);

  for (uint64_t i = 0; i < equationRank; ++i) {
    indices[i] = equationRanges[equation][i].end;
  }
}

void IDAInstance::printStatistics() const {
  if (fixedTimeExecution && fixedTimeExecution->point)
    fixedTimeExecution->point->printStatistics();
  if (getAlgebraicExecution()) {
    getAlgebraicExecution()->printStatistics();
    return;
  }
  if (getNumOfScalarEquations() == 0) {
    return;
  }

  if (marco::runtime::simulation::getOptions().profiling)
    std::cerr << "[ida-call-statistics] instance=" << this
              << " epoch=" << statisticsEpoch << " scope=epoch_cumulative"
              << " IDASolve_calls=" << epochSolveCalls
              << " system_residual_calls=" << epochResidualCalls
              << " system_jacobian_calls=" << epochJacobianCalls
              << " scalar_residual_calls=" << epochScalarResidualCalls.load()
              << " batch_residual_calls=" << epochBatchResidualCalls
              << " batch_jacobian_calls=" << epochBatchJacobianCalls
              << " batch_jacobian_baselines=" << epochBatchJacobianBaselines
              << " prepared_primal_values=" << epochPreparedPrimalValues
              << " scalar_jacobian_calls=" << epochScalarJacobianCalls.load()
              << " scalar_scope=registered_equation_iteration"
              << " schur_scalar_jacobian_calls=" << epochSchurJacobianCalls
              << " candidate_scalar_residual_calls=" << epochCandidateResidualCalls
              << " probe_extra_scalar_residual_calls=" << epochProbeResidualCalls
              << '\n';

  long nst = 0, nre = 0, nje = 0, nni = 0, nli = 0, netf = 0, nncf = 0,
       nsetups = 0;
  realtype ais = 0, ls = 0;

  if (!initialized || !idaMemory ||
      IDAGetNumSteps(idaMemory, &nst) != IDA_SUCCESS ||
      IDAGetNumResEvals(idaMemory, &nre) != IDA_SUCCESS ||
      IDAGetNumJacEvals(idaMemory, &nje) != IDA_SUCCESS ||
      IDAGetNumNonlinSolvIters(idaMemory, &nni) != IDA_SUCCESS ||
      IDAGetNumLinIters(idaMemory, &nli) != IDA_SUCCESS ||
      IDAGetNumErrTestFails(idaMemory, &netf) != IDA_SUCCESS ||
      IDAGetNumNonlinSolvConvFails(idaMemory, &nncf) != IDA_SUCCESS ||
      IDAGetNumLinSolvSetups(idaMemory, &nsetups) != IDA_SUCCESS ||
      IDAGetActualInitStep(idaMemory, &ais) != IDA_SUCCESS ||
      IDAGetLastStep(idaMemory, &ls) != IDA_SUCCESS) {
    std::cerr << "[ida-statistics] status=unavailable" << std::endl;
    return;
  }

  std::cerr << std::endl << "SUNDIALS Current Epoch Statistics:" << std::endl;

  std::cerr << "Number of vector equations       = ";
  std::cerr << getNumOfVectorizedEquations() << std::endl;
  std::cerr << "Number of scalar equations       = ";
  std::cerr << getNumOfScalarEquations() << std::endl;
  std::cerr << "Number of non-zero values        = ";
  std::cerr << nonZeroValuesNumber << std::endl;

  std::cerr << "Number of steps                  = " << nst << std::endl;
  std::cerr << "Number of residual evaluations   = " << nre << std::endl;
  std::cerr << "Number of Jacobian evaluations   = " << nje << std::endl;

  std::cerr << "Number of nonlinear iterations   = " << nni << std::endl;
  std::cerr << "Number of linear iterations      = " << nli << std::endl;
  std::cerr << "Number of linear solver setups   = " << nsetups << std::endl;
  std::cerr << "Number of error test failures    = " << netf << std::endl;
  std::cerr << "Number of nonlin. conv. failures = " << nncf << std::endl;

  std::cerr << "Actual initial step size used    = " << ais << std::endl;
  std::cerr << "Step size used for the last step = " << ls << std::endl;
}

bool IDAInstance::idaInit() {
  auto retVal = IDAInit(idaMemory, residualFunction, startTime, variablesVector,
                        derivativesVector);

  if (retVal == IDA_MEM_NULL) {
    std::cerr << "IDAInit - The ida_mem pointer is NULL" << std::endl;
    return false;
  }

  if (retVal == IDA_MEM_FAIL) {
    std::cerr << "IDAInit - A memory allocation request has failed"
              << std::endl;
    return false;
  }

  if (retVal == IDA_ILL_INPUT) {
    std::cerr << "IDAInit - An input argument to IDAInit has an illegal value"
              << std::endl;
    return false;
  }

  return retVal == IDA_SUCCESS;
}

bool IDAInstance::idaSVTolerances() {
  // 中文：每个代次从配置的绝对容差重新缩放，名义量缺省或关闭时恢复统一标量策略。
  // Rebuild from the configured base on every epoch, never compound a scale.
  // Reset from the same scalar policy for undeclared and disabled nominals.
  for (Variable v = 0; v < getNumOfArrayVariables(); ++v) {
    if (isLocalVariable(v) || !variableNominalGetters[v]) continue;
    const auto &dims = variablesDimensions[v];
    auto it = dims.indicesBegin();
    const auto n = getVariableFlatSize(v);
    const double base = getOptions().absoluteTolerance;
    double ceiling = explicitAbsoluteLimit() ? base : std::numeric_limits<double>::infinity();
    if (getVariableKind(v) != VariableKind::STATE)
      ceiling = std::min(ceiling, double(getOptions().maxAlgebraicAbsoluteTolerance));
    for (uint64_t j = 0; j < n; ++j, ++it) {
      if (it == dims.indicesEnd()) return false;
      double nominal = variableNominalGetters[v](*it);
      auto &weight = N_VGetArrayPointer(tolerancesVector)[variableOffsets[v] + j];
      if (!scaling::tolerance(base, nominal, nominalScaling(), weight, ceiling)) {
        std::cerr << "[IDA] nominal must be positive and finite; invalid absolute tolerance at variable "
                  << v << " offset " << j << '\n';
        return false;
      }
      if (tracePublicationGate() && j == 0)
        std::cerr << "[IDA] nominal=" << nominal << " base=" << base << " atol=" << weight << '\n';
    }
  }
  auto retVal = IDASVtolerances(idaMemory, getOptions().relativeTolerance,
                                tolerancesVector);

  if (retVal == IDA_MEM_NULL) {
    std::cerr << "IDASVtolerances - The ida_mem pointer is NULL" << std::endl;
    return false;
  }

  if (retVal == IDA_NO_MALLOC) {
    std::cerr << "IDASVtolerances - The allocation function IDAInit(has not "
                 "been called"
              << std::endl;
    return false;
  }

  if (retVal == IDA_ILL_INPUT) {
    std::cerr << "IDASVtolerances - The relative error tolerance was negative "
                 "or the absolute tolerance vector had a negative component"
              << std::endl;
    return false;
  }

  return retVal == IDA_SUCCESS;
}

bool IDAInstance::idaSetLinearSolver() {
  auto retVal = IDASetLinearSolver(idaMemory, linearSolver,
      fixedTimeExecution && fixedTimeExecution->krylov ? nullptr : sparseMatrix);

  if (retVal == IDALS_MEM_NULL) {
    std::cerr << "IDASetLinearSolver - The ida_mem pointer is NULL"
              << std::endl;
    return false;
  }

  if (retVal == IDALS_ILL_INPUT) {
    std::cerr << "IDASetLinearSolver - The IDALS interface is not compatible "
                 "with the LS or J input objects or is incompatible with the "
                 "N_Vector object passed to IDAInit"
              << std::endl;
    return false;
  }

  if (retVal == IDALS_SUNLS_FAIL) {
    std::cerr << "IDASetLinearSolver - A call to the LS object failed"
              << std::endl;
    return false;
  }

  if (retVal == IDALS_MEM_FAIL) {
    std::cerr << "IDASetLinearSolver - A memory allocation request failed"
              << std::endl;
    return false;
  }

  return retVal == IDALS_SUCCESS;
}

bool IDAInstance::idaSetUserData() {
  auto retVal = IDASetUserData(idaMemory, this);

  if (retVal == IDA_MEM_NULL) {
    std::cerr << "IDASetUserData - The ida_mem pointer is NULL" << std::endl;
    return false;
  }

  return retVal == IDA_SUCCESS;
}

bool IDAInstance::idaSetMaxNumSteps() {
  auto retVal = IDASetMaxNumSteps(idaMemory, getOptions().maxSteps);

  if (retVal == IDA_MEM_NULL) {
    std::cerr << "IDASetMaxNumSteps - The ida_mem pointer is NULL" << std::endl;
    return false;
  }

  if (retVal == IDA_ILL_INPUT) {
    std::cerr << "IDASetMaxNumSteps - Either hmax is not positive or it is "
                 "smaller than the minimum allowable step"
              << std::endl;
    return false;
  }

  return retVal == IDA_SUCCESS;
}

bool IDAInstance::idaSetInitialStepSize() {
  auto retVal = IDASetInitStep(idaMemory, getOptions().initialStepSize);

  if (retVal == IDA_MEM_NULL) {
    std::cerr << "IDASetInitStep - The ida_mem pointer is NULL" << std::endl;
    return false;
  }

  return retVal == IDA_SUCCESS;
}

bool IDAInstance::idaSetMinStepSize() {
#if SUNDIALS_VERSION_MAJOR >= 6 && SUNDIALS_VERSION_MINOR >= 2
  auto retVal = IDASetMinStep(idaMemory, getOptions().minStepSize);

  if (retVal == IDA_MEM_NULL) {
    std::cerr << "IDASetMinStep - The ida_mem pointer is NULL" << std::endl;
    return false;
  }

  if (retVal == IDA_ILL_INPUT) {
    std::cerr << "IDASetMinStep - hmin is negative" << std::endl;
    return false;
  }

  return retVal == IDA_SUCCESS;
#else
  return true;
#endif
}

bool IDAInstance::idaSetMaxStepSize() {
  auto retVal = IDASetMaxStep(idaMemory, getOptions().maxStepSize);

  if (retVal == IDA_MEM_NULL) {
    std::cerr << "IDASetMaxStep - The ida_mem pointer is NULL" << std::endl;
    return false;
  }

  if (retVal == IDA_ILL_INPUT) {
    std::cerr << "IDASetMaxStep - Either hmax is not positive or it is smaller "
                 "than the minimum allowable step"
              << std::endl;
    return false;
  }

  return retVal == IDA_SUCCESS;
}

bool IDAInstance::idaSetMaxErrTestFails() {
  auto retVal = IDASetMaxErrTestFails(idaMemory, getOptions().maxErrTestFails);

  if (retVal == IDA_MEM_NULL) {
    std::cerr << "IDASetMaxErrTestFails - The ida_mem pointer is NULL"
              << std::endl;
    return false;
  }

  return retVal == IDA_SUCCESS;
}

bool IDAInstance::idaSetSuppressAlg() {
  // 中文：优先级固定为 CLI、model default、legacy false，并缓存 effective 值与
  // 来源，保证 probe、重初始化和 basis switch 复用同一策略。
  // English: Precedence is CLI, model default, then legacy false. Cache both
  // the effective value and source so probes, reinitialization, and basis
  // switches reuse one policy.
  booleantype effectiveValue = SUNFALSE;
  const char *source = "legacy";

  if (getOptions().suppressAlgOverride.has_value()) {
    effectiveValue = *getOptions().suppressAlgOverride;
    source = "cli";
  } else if (modelSuppressAlgebraicErrorTest.has_value()) {
    effectiveValue = *modelSuppressAlgebraicErrorTest;
    source = "model-default";
  }

  effectiveSuppressAlgebraicErrorTest = effectiveValue;
  effectiveSuppressAlgebraicErrorTestSource = source;

  if (marco::runtime::simulation::getOptions().debug ||
      isRuntimeIDAProbeEnabled() || isStage6GRuntimeProbeEnabled()) {
    std::cerr << "[ida-runtime-probe] algebraic_error_test suppress="
              << (effectiveValue == SUNTRUE ? 1 : 0)
              << " source=" << source << std::endl;
  }

  auto retVal = IDASetSuppressAlg(idaMemory, effectiveValue);

  if (retVal == IDA_MEM_NULL) {
    std::cerr << "IDASetSuppressAlg - The ida_mem pointer is NULL" << std::endl;
    return false;
  }

  return retVal == IDA_SUCCESS;
}

bool IDAInstance::idaSetId() {
  auto retVal = IDASetId(idaMemory, idVector);

  if (retVal == IDA_MEM_NULL) {
    std::cerr << "IDASetId - The ida_mem pointer is NULL" << std::endl;
    return false;
  }

  return retVal == IDA_SUCCESS;
}

bool IDAInstance::idaSetJacobianFunction() {
  if (fixedTimeExecution && fixedTimeExecution->krylov)
    return fixedTimeExecution->krylov->attach();
  auto retVal = IDASetJacFn(idaMemory, jacobianMatrix);

  if (retVal == IDA_MEM_NULL) {
    std::cerr << "IDASetJacFn - The ida_mem pointer is NULL" << std::endl;
    return false;
  }

  if (retVal == IDALS_LMEM_NULL) {
    std::cerr << "IDASetJacFn - The IDALS linear solver interface has not been "
                 "initialized"
              << std::endl;
    return false;
  }

  return retVal == IDA_SUCCESS;
}

bool IDAInstance::idaSetMaxNonlinIters() {
  auto retVal = IDASetMaxNonlinIters(idaMemory, getOptions().maxNonlinIters);

  if (retVal == IDA_MEM_NULL) {
    std::cerr << "IDASetMaxNonlinIters - The ida_mem pointer is NULL"
              << std::endl;
    return false;
  }

  if (retVal == IDA_MEM_FAIL) {
    std::cerr << "IDASetMaxNonlinIters - The SUNNonlinearSolver object is NULL"
              << std::endl;
    return false;
  }

  return retVal == IDA_SUCCESS;
}

bool IDAInstance::idaSetMaxConvFails() {
  auto retVal = IDASetMaxConvFails(idaMemory, getOptions().maxConvFails);

  if (retVal == IDA_MEM_NULL) {
    std::cerr << "IDASetMaxConvFails - The ida_mem pointer is NULL"
              << std::endl;
    return false;
  }

  return retVal == IDA_SUCCESS;
}

bool IDAInstance::idaSetNonlinConvCoef() {
  auto retVal = IDASetNonlinConvCoef(idaMemory, getOptions().nonlinConvCoef);

  if (retVal == IDA_MEM_NULL) {
    std::cerr << "IDASetNonlinConvCoef - The ida_mem pointer is NULL"
              << std::endl;
    return false;
  }

  if (retVal == IDA_ILL_INPUT) {
    std::cerr << "IDASetNonlinConvCoef - The value of nlscoef is <= 0"
              << std::endl;
    return false;
  }

  return retVal == IDA_SUCCESS;
}

bool IDAInstance::idaSetNonlinConvCoefIC() {
  auto retVal =
      IDASetNonlinConvCoefIC(idaMemory, getOptions().nonlinConvCoefIC);

  if (retVal == IDA_MEM_NULL) {
    std::cerr << "IDASetNonlinConvCoefIC - The ida_mem pointer is NULL"
              << std::endl;
    return false;
  }

  if (retVal == IDA_ILL_INPUT) {
    std::cerr << "IDASetNonlinConvCoefIC - The epiccon factor is <= 0"
              << std::endl;
    return false;
  }

  return retVal == IDA_SUCCESS;
}

bool IDAInstance::idaSetMaxNumStepsIC() {
  auto retVal =
      IDASetMaxNumStepsIC(idaMemory, static_cast<int>(getOptions().maxStepsIC));

  if (retVal == IDA_MEM_NULL) {
    std::cerr << "IDASetMaxNumStepsIC - The ida_mem pointer is NULL"
              << std::endl;
    return false;
  }

  if (retVal == IDA_ILL_INPUT) {
    std::cerr << "IDASetMaxNumStepsIC - maxnh is non-positive" << std::endl;
    return false;
  }

  return retVal == IDA_SUCCESS;
}

bool IDAInstance::idaSetMaxNumJacsIC() {
  auto retVal = IDASetMaxNumJacsIC(idaMemory, getOptions().maxNumJacsIC);

  if (retVal == IDA_MEM_NULL) {
    std::cerr << "IDASetMaxNumJacsIC - The ida_mem pointer is NULL"
              << std::endl;
    return false;
  }

  if (retVal == IDA_ILL_INPUT) {
    std::cerr << "IDASetMaxNumJacsIC - maxnj is non-positive" << std::endl;
    return false;
  }

  return retVal == IDA_SUCCESS;
}

bool IDAInstance::idaSetMaxNumItersIC() {
  auto retVal = IDASetMaxNumItersIC(idaMemory, getOptions().maxNumItersIC);

  if (retVal == IDA_MEM_NULL) {
    std::cerr << "IDASetMaxNumItersIC - The ida_mem pointer is NULL"
              << std::endl;
    return false;
  }

  if (retVal == IDA_ILL_INPUT) {
    std::cerr << "IDASetMaxNumItersIC - maxnit is non-positive" << std::endl;
    return false;
  }

  return retVal == IDA_SUCCESS;
}

bool IDAInstance::idaSetLineSearchOffIC() {
  auto retVal = IDASetLineSearchOffIC(idaMemory, getOptions().lineSearchOff);

  if (retVal == IDA_MEM_NULL) {
    std::cerr << "IDASetLineSearchOffIC - The ida_mem pointer is NULL"
              << std::endl;
    return false;
  }

  return retVal == IDA_SUCCESS;
}

void IDAInstance::printVariablesVector(N_Vector variables) const {
  realtype *data = N_VGetArrayPointer(variables);
  uint64_t numOfArrayVariables = getNumOfArrayVariables();

  for (Variable var = 0; var < numOfArrayVariables; ++var) {
    if (isLocalVariable(var)) {
      continue;
    }

    std::vector<uint64_t> indices;
    getVariableBeginIndices(var, indices);

    do {
      std::cerr << "var " << var << " ";
      printIndices(indices);
      std::cerr << "\t" << std::fixed << std::setprecision(9) << *data
                << std::endl;
      ++data;
    } while (advanceVariableIndices(indices, variablesDimensions[var]));
  }
}

void IDAInstance::printDerivativesVector(N_Vector derivatives) const {
  realtype *data = N_VGetArrayPointer(derivatives);
  uint64_t numOfArrayVariables = getNumOfArrayVariables();

  for (Variable var = 0; var < numOfArrayVariables; ++var) {
    if (isLocalVariable(var)) {
      continue;
    }

    auto it = stateVariablesMapping.find(var);

    if (it != stateVariablesMapping.end()) {
      std::vector<uint64_t> indices;
      getVariableBeginIndices(var, indices);

      do {
        std::cerr << "der(var " << var << ") ";
        printIndices(indices);
        std::cerr << "\t" << std::fixed << std::setprecision(9) << *data
                  << std::endl;
        ++data;
      } while (advanceVariableIndices(indices, variablesDimensions[var]));
    }
  }
}

void IDAInstance::printResidualsVector(N_Vector residuals) const {
  realtype *data = N_VGetArrayPointer(residuals);
  uint64_t numOfVectorizedEquations = getNumOfVectorizedEquations();

  for (Equation eq = 0; eq < numOfVectorizedEquations; ++eq) {
    if (isLocalEquation(eq)) {
      continue;
    }

    std::vector<int64_t> equationIndices;
    getEquationBeginIndices(eq, equationIndices);

    do {
      std::cerr << "eq " << eq << " ";
      printIndices(equationIndices);
      std::cerr << "\t" << std::fixed << std::setprecision(9) << *data << "\n";
      ++data;
    } while (advanceEquationIndices(equationIndices, equationRanges[eq]));
  }
}

// 中文：此输出逐项访问求解向量，仅适合调试。
// Highly inefficient, use only for debug purposes.
static double getCellFromSparseMatrix(SUNMatrix matrix, uint64_t rowIndex,
                                      uint64_t columnIndex) {
  if (SM_SPARSETYPE_S(matrix) == CSC_MAT)
    std::swap(rowIndex, columnIndex);
  realtype *data = SUNSparseMatrix_Data(matrix);

  sunindextype *rowPtrs = SUNSparseMatrix_IndexPointers(matrix);
  sunindextype *columnIndices = SUNSparseMatrix_IndexValues(matrix);

  sunindextype beginIndex = rowPtrs[rowIndex];
  sunindextype endIndex = rowPtrs[rowIndex + 1];

  for (sunindextype i = beginIndex; i < endIndex; ++i) {
    if (columnIndices[i] == static_cast<sunindextype>(columnIndex)) {
      return data[i];
    }
  }

  return 0;
}

void IDAInstance::printJacobianMatrix(SUNMatrix jacobianMatrix) const {
  // 中文：IDA矩阵只含当前outer布局。局部及未激活epoch句柄不得作为
  // 行／列打印，否则诊断会越过实际稀疏存储并改变运行结果。
  // The IDA matrix contains only the current outer layout. Local and inactive
  // epoch handles must not be printed as rows/columns: doing so reads outside
  // the actual sparse storage and makes diagnostics change execution.
  uint64_t numOfArrayVariables = getNumOfArrayVariables();

  // Print the heading row.
  for (Variable var = 0; var < numOfArrayVariables; ++var) {
    if (isLocalVariable(var))
      continue;
    std::vector<uint64_t> variableIndices;
    getVariableBeginIndices(var, variableIndices);

    do {
      std::cerr << "\tvar " << var << " ";
      printIndices(variableIndices);
    } while (advanceVariableIndices(variableIndices, variablesDimensions[var]));
  }

  std::cerr << std::endl;

  // Print the matrix.
  uint64_t numOfVectorizedEquations = getNumOfVectorizedEquations();
  uint64_t rowFlatIndex = 0;

  for (Equation eq = 0; eq < numOfVectorizedEquations; ++eq) {
    if (isLocalEquation(eq))
      continue;
    std::vector<int64_t> equationIndices;
    getEquationBeginIndices(eq, equationIndices);

    do {
      std::cerr << "eq " << eq << " ";
      printIndices(equationIndices);

      uint64_t columnFlatIndex = 0;
      bool previousNegative = false;

      for (Variable var = 0; var < numOfArrayVariables; ++var) {
        if (isLocalVariable(var))
          continue;
        std::vector<uint64_t> varIndices;
        getVariableBeginIndices(var, varIndices);

        do {
          auto value = getCellFromSparseMatrix(jacobianMatrix, rowFlatIndex,
                                               columnFlatIndex);

          if (!previousNegative) {
            std::cerr << " ";
          }

          std::cerr << "\t" << std::fixed << std::setprecision(9) << value;
          previousNegative = value < 0;

          columnFlatIndex++;
        } while (advanceVariableIndices(varIndices, variablesDimensions[var]));
      }

      std::cerr << std::endl;
      rowFlatIndex++;
    } while (advanceEquationIndices(equationIndices, equationRanges[eq]));
  }
}
} // namespace marco::runtime::sundials::ida

//===---------------------------------------------------------------------===//
// Exported functions
//===---------------------------------------------------------------------===//

//===---------------------------------------------------------------------===//
// idaCreate

static void *idaCreate_pvoid() {
  auto *instance = new IDAInstance();
  return static_cast<void *>(instance);
}

RUNTIME_FUNC_DEF(idaCreate, PTR(void))

//===---------------------------------------------------------------------===//
// idaCalcIC

static void idaCalcIC_void(void *instance) {
  bool result = static_cast<IDAInstance *>(instance)->calcIC();
  if (!result) {
    std::exit(EXIT_FAILURE);
  }
}

RUNTIME_FUNC_DEF(idaCalcIC, void, PTR(void))

//===---------------------------------------------------------------------===//
// idaStep

static void idaStep_void(void *instance) {
  bool result = static_cast<IDAInstance *>(instance)->step();
  if (!result) {
    std::exit(EXIT_FAILURE);
  }
}

RUNTIME_FUNC_DEF(idaStep, void, PTR(void))

//===---------------------------------------------------------------------===//
// idaFree

static void idaFree_void(void *instance) {
  delete static_cast<IDAInstance *>(instance);
}

RUNTIME_FUNC_DEF(idaFree, void, PTR(void))

static void idaSetModelEventsV1_void(void *instance, void *description) {
  static_cast<IDAInstance *>(instance)->setModelEventsV1(
      static_cast<const ModelEventsV1 *>(description));
}
RUNTIME_FUNC_DEF(idaSetModelEventsV1, void, PTR(void), PTR(void))

static bool idaModelEventTruthV1_i1(void *instance, uint64_t family,
                                    uint64_t coordinate, bool initialValue) {
  return instance ? static_cast<IDAInstance *>(instance)->modelEventTruthV1(
                        family, coordinate, initialValue)
                  : initialValue;
}
RUNTIME_FUNC_DEF(idaModelEventTruthV1, bool, PTR(void), uint64_t, uint64_t, bool)

//===---------------------------------------------------------------------===//
// idaSetStartTime

static void idaSetStartTime_void(void *instance, double startTime) {
  static_cast<IDAInstance *>(instance)->setStartTime(startTime);
}

RUNTIME_FUNC_DEF(idaSetStartTime, void, PTR(void), double)

//===---------------------------------------------------------------------===//
// idaSetEndTime

static void idaSetEndTime_void(void *instance, double endTime) {
  static_cast<IDAInstance *>(instance)->setEndTime(endTime);
}

RUNTIME_FUNC_DEF(idaSetEndTime, void, PTR(void), double)

//===---------------------------------------------------------------------===//
// idaSetSuppressAlgebraicErrorTest

static void idaSetSuppressAlgebraicErrorTest_void(void *instance,
                                                  bool suppress) {
  static_cast<IDAInstance *>(instance)->setSuppressAlgebraicErrorTest(suppress);
}

RUNTIME_FUNC_DEF(idaSetSuppressAlgebraicErrorTest, void, PTR(void), bool)

//===---------------------------------------------------------------------===//
// idaRegisterConstraintComponent

// 中文：以下 additive C ABI 仅把编译期认证 descriptor 注册到现有 IDA instance；
// 它们不做 matching、owner 推断或数组拆分。
// English: The additive C ABI below only registers compile-time-certified
// descriptors with an existing IDA instance. It performs no matching,
// ownership inference, or array splitting.

static void idaRegisterConstraintComponent_void(void *instance,
                                                uint64_t componentId) {
  static_cast<IDAInstance *>(instance)->registerConstraintComponent(
      componentId);
}

RUNTIME_FUNC_DEF(idaRegisterConstraintComponent, void, PTR(void), uint64_t)

//===---------------------------------------------------------------------===//
// idaRegisterConstraintComponentRoleOwnership

static void idaRegisterConstraintComponentRoleOwnership_void(
    void *instance, uint64_t componentId, void *role, uint64_t ownedScalars,
    uint64_t residualScalars) {
  static_cast<IDAInstance *>(instance)
      ->registerConstraintComponentRoleOwnership(
          componentId, static_cast<const char *>(role), ownedScalars,
          residualScalars);
}

RUNTIME_FUNC_DEF(idaRegisterConstraintComponentRoleOwnership, void, PTR(void),
                 uint64_t, PTR(void), uint64_t, uint64_t)

//===---------------------------------------------------------------------===//
// idaRegisterConstraintEquation

static void idaRegisterConstraintEquation_void(
    void *instance, uint64_t equation, uint64_t componentId, void *role,
    uint64_t order, void *matchedVariableName) {
  static_cast<IDAInstance *>(instance)->registerConstraintEquation(
      componentId, equation, static_cast<const char *>(role), order,
      static_cast<const char *>(matchedVariableName));
}

RUNTIME_FUNC_DEF(idaRegisterConstraintEquation, void, PTR(void), uint64_t,
                 uint64_t, PTR(void), uint64_t, PTR(void))

//===---------------------------------------------------------------------===//
// idaRegisterConstraintVariable

static void idaRegisterConstraintVariable_void(void *instance,
                                               uint64_t variable,
                                               uint64_t componentId,
                                               void *role, void *name) {
  static_cast<IDAInstance *>(instance)->registerConstraintVariable(
      componentId, variable, static_cast<const char *>(role),
      static_cast<const char *>(name));
}

RUNTIME_FUNC_DEF(idaRegisterConstraintVariable, void, PTR(void), uint64_t,
                 uint64_t, PTR(void), PTR(void))

//===---------------------------------------------------------------------===//
// idaRegisterSolverExecutionGroup

static void idaRegisterSolverExecutionGroup_void(
    void *instance, uint64_t groupId, void *kind, void *mode,
    uint64_t topologicalOrder) {
  static_cast<IDAInstance *>(instance)->registerSolverExecutionGroup(
      groupId, static_cast<const char *>(kind), static_cast<const char *>(mode),
      topologicalOrder);
}

RUNTIME_FUNC_DEF(idaRegisterSolverExecutionGroup, void, PTR(void), uint64_t,
                 PTR(void), PTR(void), uint64_t)

//===---------------------------------------------------------------------===//
// idaRegisterSolverExecutionGroupCertificate

static void idaRegisterSolverExecutionGroupCertificate_void(
    void *instance, uint64_t groupId, uint64_t outerEquationScalars,
    uint64_t outerVariableScalars, uint64_t localEquationScalars,
    uint64_t localVariableScalars) {
  static_cast<IDAInstance *>(instance)
      ->registerSolverExecutionGroupCertificate(
          groupId, outerEquationScalars, outerVariableScalars,
          localEquationScalars, localVariableScalars);
}

RUNTIME_FUNC_DEF(idaRegisterSolverExecutionGroupCertificate, void, PTR(void),
                 uint64_t, uint64_t, uint64_t, uint64_t, uint64_t)

//===---------------------------------------------------------------------===//
// idaRegisterSolverExecutionGroupMember

static void idaRegisterSolverExecutionGroupMember_void(
    void *instance, uint64_t groupId, uint64_t componentId) {
  static_cast<IDAInstance *>(instance)->registerSolverExecutionGroupMember(
      groupId, componentId);
}

RUNTIME_FUNC_DEF(idaRegisterSolverExecutionGroupMember, void, PTR(void),
                 uint64_t, uint64_t)

//===---------------------------------------------------------------------===//
// idaRegisterSolverExecutionGroupDependency

static void idaRegisterSolverExecutionGroupDependency_void(
    void *instance, uint64_t groupId, uint64_t dependencyGroupId) {
  static_cast<IDAInstance *>(instance)
      ->registerSolverExecutionGroupDependency(groupId, dependencyGroupId);
}

RUNTIME_FUNC_DEF(idaRegisterSolverExecutionGroupDependency, void, PTR(void),
                 uint64_t, uint64_t)

//===---------------------------------------------------------------------===//
// idaEnableConstraintComponentExecution

static void idaEnableConstraintComponentExecution_void(void *instance,
                                                        uint64_t componentId) {
  static_cast<IDAInstance *>(instance)->enableConstraintComponentExecution(
      componentId);
}

RUNTIME_FUNC_DEF(idaEnableConstraintComponentExecution, void, PTR(void),
                 uint64_t)

//===---------------------------------------------------------------------===//
// idaRegisterConstraintVariableExecution

static void idaRegisterConstraintVariableExecution_void(
    void *instance, uint64_t variable, uint64_t componentId, void *owner) {
  static_cast<IDAInstance *>(instance)->registerConstraintVariableExecution(
      componentId, variable, static_cast<const char *>(owner));
}

RUNTIME_FUNC_DEF(idaRegisterConstraintVariableExecution, void, PTR(void),
                 uint64_t, uint64_t, PTR(void))

//===---------------------------------------------------------------------===//
// idaRegisterConstraintEquationExecution

static void idaRegisterConstraintEquationExecution_void(
    void *instance, uint64_t equation, uint64_t componentId, void *owner) {
  static_cast<IDAInstance *>(instance)->registerConstraintEquationExecution(
      componentId, equation, static_cast<const char *>(owner));
}

RUNTIME_FUNC_DEF(idaRegisterConstraintEquationExecution, void, PTR(void),
                 uint64_t, uint64_t, PTR(void))

//===---------------------------------------------------------------------===//
// idaRegisterConstraintStateSet

static void idaRegisterConstraintStateSet_void(
    void *instance, uint64_t componentId, uint64_t stateSetId, uint64_t active,
    void *canonicalKey) {
  static_cast<IDAInstance *>(instance)->registerConstraintStateSet(
      componentId, stateSetId, active != 0,
      static_cast<const char *>(canonicalKey));
}

RUNTIME_FUNC_DEF(idaRegisterConstraintStateSet, void, PTR(void), uint64_t,
                 uint64_t, uint64_t, PTR(void))

//===---------------------------------------------------------------------===//
// idaRegisterConstraintStateSetVariable

static void idaRegisterConstraintStateSetVariable_void(
    void *instance, uint64_t variable, uint64_t componentId,
    uint64_t stateSetId, void *owner, void *name) {
  static_cast<IDAInstance *>(instance)->registerConstraintStateSetVariable(
      componentId, stateSetId, variable, static_cast<const char *>(owner),
      static_cast<const char *>(name));
}

RUNTIME_FUNC_DEF(idaRegisterConstraintStateSetVariable, void, PTR(void),
                 uint64_t, uint64_t, uint64_t, PTR(void), PTR(void))

//===---------------------------------------------------------------------===//
// idaRegisterConstraintStateSetEquation

static void idaRegisterConstraintStateSetEquation_void(
    void *instance, uint64_t equation, uint64_t componentId,
    uint64_t stateSetId, void *owner, void *role, uint64_t order,
    void *matchedVariableName) {
  static_cast<IDAInstance *>(instance)->registerConstraintStateSetEquation(
      componentId, stateSetId, equation, static_cast<const char *>(owner),
      static_cast<const char *>(role), order,
      static_cast<const char *>(matchedVariableName));
}

RUNTIME_FUNC_DEF(idaRegisterConstraintStateSetEquation, void, PTR(void),
                 uint64_t, uint64_t, uint64_t, PTR(void), PTR(void), uint64_t,
                 PTR(void))

//===---------------------------------------------------------------------===//
// Constraint execution epochs

static void idaRegisterConstraintExecutionEpoch_void(
    void *instance, uint64_t domainId, uint64_t epochId, uint64_t active,
    void *canonicalKey, uint64_t preferDummyScalars,
    uint64_t defaultDummyScalars, uint64_t avoidDummyScalars) {
  static_cast<IDAInstance *>(instance)->registerConstraintExecutionEpoch(
      domainId, epochId, active != 0, static_cast<const char *>(canonicalKey),
      preferDummyScalars, defaultDummyScalars, avoidDummyScalars);
}

RUNTIME_FUNC_DEF(idaRegisterConstraintExecutionEpoch, void, PTR(void),
                 uint64_t, uint64_t, uint64_t, PTR(void), uint64_t, uint64_t,
                 uint64_t)

static void idaRegisterConstraintExecutionEpochTransition_void(
    void *instance, uint64_t domainId, uint64_t fromEpochId,
    uint64_t toEpochId) {
  static_cast<IDAInstance *>(instance)
      ->registerConstraintExecutionEpochTransition(domainId, fromEpochId,
                                                   toEpochId);
}

RUNTIME_FUNC_DEF(idaRegisterConstraintExecutionEpochTransition, void,
                 PTR(void), uint64_t, uint64_t, uint64_t)

static void idaRegisterConstraintExecutionEpochGroup_void(
    void *instance, uint64_t domainId, uint64_t epochId,
    uint64_t executionGroupId, void *kind, void *mode,
    uint64_t topologicalOrder) {
  static_cast<IDAInstance *>(instance)->registerConstraintExecutionEpochGroup(
      domainId, epochId, executionGroupId, static_cast<const char *>(kind),
      static_cast<const char *>(mode), topologicalOrder, 0, 0, 0, 0);
}

RUNTIME_FUNC_DEF(idaRegisterConstraintExecutionEpochGroup, void, PTR(void),
                 uint64_t, uint64_t, uint64_t, PTR(void), PTR(void), uint64_t)

static void idaRegisterConstraintExecutionEpochGroupCertificate_void(
    void *instance, uint64_t domainId, uint64_t epochId,
    uint64_t executionGroupId, uint64_t outerEquationScalars,
    uint64_t outerVariableScalars, uint64_t localEquationScalars,
    uint64_t localVariableScalars) {
  static_cast<IDAInstance *>(instance)
      ->registerConstraintExecutionEpochGroupCertificate(
          domainId, epochId, executionGroupId, outerEquationScalars,
          outerVariableScalars, localEquationScalars, localVariableScalars);
}

RUNTIME_FUNC_DEF(idaRegisterConstraintExecutionEpochGroupCertificate, void,
                 PTR(void), uint64_t, uint64_t, uint64_t, uint64_t, uint64_t,
                 uint64_t, uint64_t)

static void idaRegisterConstraintExecutionEpochGroupMember_void(
    void *instance, uint64_t domainId, uint64_t epochId,
    uint64_t executionGroupId, uint64_t componentId) {
  static_cast<IDAInstance *>(instance)
      ->registerConstraintExecutionEpochGroupMember(
          domainId, epochId, executionGroupId, componentId);
}

RUNTIME_FUNC_DEF(idaRegisterConstraintExecutionEpochGroupMember, void,
                 PTR(void), uint64_t, uint64_t, uint64_t, uint64_t)

static void idaRegisterConstraintExecutionEpochGroupDependency_void(
    void *instance, uint64_t domainId, uint64_t epochId,
    uint64_t executionGroupId, uint64_t dependencyGroupId) {
  static_cast<IDAInstance *>(instance)
      ->registerConstraintExecutionEpochGroupDependency(
          domainId, epochId, executionGroupId, dependencyGroupId);
}

RUNTIME_FUNC_DEF(idaRegisterConstraintExecutionEpochGroupDependency, void,
                 PTR(void), uint64_t, uint64_t, uint64_t, uint64_t)

static void idaRegisterConstraintExecutionEpochVariable_void(
    void *instance, uint64_t variable, uint64_t domainId, uint64_t epochId,
    uint64_t executionGroupId, void *owner, void *name) {
  static_cast<IDAInstance *>(instance)->registerConstraintExecutionEpochVariable(
      domainId, epochId, executionGroupId, variable,
      static_cast<const char *>(owner), static_cast<const char *>(name));
}

RUNTIME_FUNC_DEF(idaRegisterConstraintExecutionEpochVariable, void,
                 PTR(void), uint64_t, uint64_t, uint64_t, uint64_t, PTR(void),
                 PTR(void))

static void idaRegisterConstraintExecutionEpochEquation_void(
    void *instance, uint64_t equation, uint64_t domainId, uint64_t epochId,
    uint64_t executionGroupId, void *owner) {
  static_cast<IDAInstance *>(instance)->registerConstraintExecutionEpochEquation(
      domainId, epochId, executionGroupId, equation,
      static_cast<const char *>(owner));
}

RUNTIME_FUNC_DEF(idaRegisterConstraintExecutionEpochEquation, void,
                 PTR(void), uint64_t, uint64_t, uint64_t, uint64_t, PTR(void))

static void idaRegisterConstraintExecutionEpochEquationMetadata_void(
    void *instance, uint64_t equation, uint64_t domainId, uint64_t epochId,
    void *role, uint64_t order, void *matchedVariableName) {
  static_cast<IDAInstance *>(instance)
      ->registerConstraintExecutionEpochEquationMetadata(
          domainId, epochId, equation, static_cast<const char *>(role), order,
          static_cast<const char *>(matchedVariableName));
}

RUNTIME_FUNC_DEF(idaRegisterConstraintExecutionEpochEquationMetadata, void,
                 PTR(void), uint64_t, uint64_t, uint64_t, PTR(void), uint64_t,
                 PTR(void))

//===---------------------------------------------------------------------===//
// idaSetTimeStep

static void idaSetTimeStep_void(void *instance, double timeStep) {
  static_cast<IDAInstance *>(instance)->setTimeStep(timeStep);
}

RUNTIME_FUNC_DEF(idaSetTimeStep, void, PTR(void), double)

//===---------------------------------------------------------------------===//
// idaGetCurrentTime

static double idaGetCurrentTime_f64(void *instance) {
  return static_cast<double>(
      static_cast<IDAInstance *>(instance)->getCurrentTime());
}

RUNTIME_FUNC_DEF(idaGetCurrentTime, double, PTR(void))

//===---------------------------------------------------------------------===//
// idaAddAlgebraicVariable

static uint64_t idaAddAlgebraicVariable_i64(void *instance, uint64_t rank,
                                            uint64_t *dimensions, void *getter,
                                            void *setter, void *name) {
  return static_cast<IDAInstance *>(instance)->addAlgebraicVariable(
      rank, dimensions, reinterpret_cast<VariableGetter>(getter),
      reinterpret_cast<VariableSetter>(setter),
      static_cast<const char *>(name));
}

RUNTIME_FUNC_DEF(idaAddAlgebraicVariable, uint64_t, PTR(void), uint64_t,
                 PTR(uint64_t), PTR(void), PTR(void), PTR(void))

//===---------------------------------------------------------------------===//
// idaAddStateVariable

static uint64_t idaAddStateVariable_i64(void *instance, uint64_t rank,
                                        uint64_t *dimensions, void *stateGetter,
                                        void *stateSetter,
                                        void *derivativeGetter,
                                        void *derivativeSetter, void *name) {
  return static_cast<IDAInstance *>(instance)->addStateVariable(
      rank, dimensions, reinterpret_cast<VariableGetter>(stateGetter),
      reinterpret_cast<VariableSetter>(stateSetter),
      reinterpret_cast<VariableGetter>(derivativeGetter),
      reinterpret_cast<VariableSetter>(derivativeSetter),
      static_cast<const char *>(name));
}

RUNTIME_FUNC_DEF(idaAddStateVariable, uint64_t, PTR(void), uint64_t,
                 PTR(uint64_t), PTR(void), PTR(void), PTR(void), PTR(void),
                 PTR(void))

//===---------------------------------------------------------------------===//
// idaSetVariableNominal

static void idaSetVariableNominal_void(void *instance, uint64_t variable,
                                       void *getter) {
  // 中文：nominal getter 必须在 solver 初始化前绑定到准确的 compact block；
  // 注册失败保留结构化诊断，不能退回随 trial point 变化的隐式尺度。
  // English: Bind the nominal getter to the exact compact block before solver
  // initialization. Registration failure is diagnosed rather than falling
  // back to a trial-point-dependent scale.
  if (!static_cast<IDAInstance *>(instance)->setVariableNominal(
          variable, reinterpret_cast<VariableGetter>(getter))) {
    std::cerr << "stage7e_invalid_nominal_registration variable=" << variable
              << std::endl;
  }
}

RUNTIME_FUNC_DEF(idaSetVariableNominal, void, PTR(void), uint64_t, PTR(void))

//===---------------------------------------------------------------------===//
// idaAddVariableAccess

static void idaAddVariableAccess_void(void *instance, uint64_t equationIndex,
                                      uint64_t variableIndex,
                                      void *accessFunction) {
  static_cast<IDAInstance *>(instance)->addVariableAccess(
      equationIndex, variableIndex,
      reinterpret_cast<AccessFunction>(accessFunction));
}

RUNTIME_FUNC_DEF(idaAddVariableAccess, void, PTR(void), uint64_t, uint64_t,
                 PTR(void))

//===---------------------------------------------------------------------===//
// idaAddVariableRangeAccess

static void idaAddVariableRangeAccess_void(void *instance,
                                           uint64_t equationIndex,
                                           uint64_t variableIndex,
                                           int64_t *ranges, uint64_t rank) {
  // 中文：range access 表达 equation-independent compact slice，主要供 helper
  // closure 的保守 sparsity 使用；它不改变 variable block 的 storage owner。
  // English: A range access denotes an equation-independent compact slice,
  // primarily for conservative helper-closure sparsity; it does not change
  // the variable block's storage owner.
  static_cast<IDAInstance *>(instance)->addVariableRangeAccess(
      equationIndex, variableIndex, ranges, rank);
}

RUNTIME_FUNC_DEF(idaAddVariableRangeAccess, void, PTR(void), uint64_t,
                 uint64_t, PTR(int64_t), uint64_t)

//===---------------------------------------------------------------------===//
// idaAddEquation

static uint64_t idaAddEquation_i64(void *instance, int64_t *ranges,
                                   uint64_t rank, void *stringRepresentation) {
  return static_cast<IDAInstance *>(instance)->addEquation(
      ranges, rank, static_cast<const char *>(stringRepresentation));
}

RUNTIME_FUNC_DEF(idaAddEquation, uint64_t, PTR(void), PTR(int64_t), uint64_t,
                 PTR(void))

//===---------------------------------------------------------------------===//
// idaSetResidual

static void idaSetResidual_void(void *instance, uint64_t equationIndex,
                                void *residualFunction) {
  static_cast<IDAInstance *>(instance)->setResidualFunction(
      equationIndex, reinterpret_cast<ResidualFunction>(residualFunction));
}

RUNTIME_FUNC_DEF(idaSetResidual, void, PTR(void), uint64_t, PTR(void))

// 中文：V1 为附加接口，已有生成程序继续使用原标量 ABI。
// V1 is additive: existing generated programs keep their scalar ABI.
static void idaSetBatchResidualV1_void(void *instance, uint64_t equation,
                                       uint64_t count, void *function) {
  static_cast<IDAInstance *>(instance)->setBatchResidualFunctionV1(
      equation, count, reinterpret_cast<BatchResidualFunctionV1>(function));
}

RUNTIME_FUNC_DEF(idaSetBatchResidualV1, void, PTR(void), uint64_t, uint64_t,
                 PTR(void))

static void idaSetBatchJacobianV1_void(void *instance, uint64_t equation,
                                      uint64_t count, void *function,
                                      uint64_t numVariables,
                                      uint64_t *variables) {
  static_cast<IDAInstance *>(instance)->setBatchJacobianFunctionV1(
      equation, count, reinterpret_cast<BatchJacobianFunctionV1>(function),
      numVariables, variables);
}

RUNTIME_FUNC_DEF(idaSetBatchJacobianV1, void, PTR(void), uint64_t, uint64_t,
                 PTR(void), uint64_t, PTR(uint64_t))

static void idaSetBatchTangentV2_void(
    void *instance, uint64_t equation, uint64_t count, void *function,
    uint64_t numVariables, uint64_t *variables) {
  static_cast<IDAInstance *>(instance)->setBatchTangentFunctionV2(
      equation, count, reinterpret_cast<BatchJacobianFunctionV1>(function),
      numVariables, variables);
}

RUNTIME_FUNC_DEF(idaSetBatchTangentV2, void, PTR(void), uint64_t, uint64_t,
                 PTR(void), uint64_t, PTR(uint64_t))

static void idaSetBatchPreparedTangentV3_void(
    void *instance, uint64_t equation, uint64_t count, void *function,
    void *layout, uint64_t slots) {
  static_cast<IDAInstance *>(instance)->setBatchPreparedTangentV3(
      equation, count, reinterpret_cast<BatchPreparedTangentFunctionV3>(function),
      layout, slots);
}

RUNTIME_FUNC_DEF(idaSetBatchPreparedTangentV3, void, PTR(void), uint64_t,
                 uint64_t, PTR(void), PTR(void), uint64_t)

static void idaSetScalarPolynomialV1_void(
    void *instance, uint64_t equation, uint64_t matched, uint64_t numVariables,
    uint64_t *variables, uint64_t numTerms, uint64_t *linear, uint64_t *squared) {
  static_cast<IDAInstance *>(instance)->setScalarPolynomialV1(
      equation, matched, numVariables, variables, numTerms, linear, squared);
}

RUNTIME_FUNC_DEF(idaSetScalarPolynomialV1, void, PTR(void), uint64_t, uint64_t,
                 uint64_t, PTR(uint64_t), uint64_t, PTR(uint64_t), PTR(uint64_t))

static void idaSetScalarExplicitV1_void(void *instance, uint64_t equation,
                                      uint64_t matched, void *function) {
  static_cast<IDAInstance *>(instance)->setScalarExplicitV1(
      equation, matched, reinterpret_cast<ResidualFunction>(function));
}

RUNTIME_FUNC_DEF(idaSetScalarExplicitV1, void, PTR(void), uint64_t, uint64_t,
                 PTR(void))

static void idaSetBatchJacobianSupportV1_void(void *instance, uint64_t equation,
                                           uint64_t variable, void *function,
                                           uint64_t queryWork) {
  static_cast<IDAInstance *>(instance)->setBatchJacobianSupportV1(
      equation, variable,
      reinterpret_cast<IDAInstance::JacobianSupportFunctionV1>(function), queryWork);
}

RUNTIME_FUNC_DEF(idaSetBatchJacobianSupportV1, void, PTR(void), uint64_t, uint64_t,
                 PTR(void), uint64_t)

//===---------------------------------------------------------------------===//
// idaAddJacobian

static void idaAddJacobian_void(void *instance, uint64_t equationIndex,
                                uint64_t variableIndex, void *jacobianFunction,
                                uint64_t numOfSeeds, uint64_t *seedSizes) {
  static_cast<IDAInstance *>(instance)->addJacobianFunction(
      equationIndex, variableIndex,
      reinterpret_cast<JacobianFunction>(jacobianFunction), numOfSeeds,
      seedSizes);
}

RUNTIME_FUNC_DEF(idaAddJacobian, void, PTR(void), uint64_t, uint64_t, PTR(void),
                 uint64_t, PTR(uint64_t))

//===---------------------------------------------------------------------===//
// idaPrintStatistics

static void printStatistics_void(void *instance) {
  static_cast<IDAInstance *>(instance)->printStatistics();
}

RUNTIME_FUNC_DEF(printStatistics, void, PTR(void))

#endif // SUNDIALS_ENABLE
