// 中文：以活动域到代次的映射准备求解组，试探失败时恢复原布局并撤销数值资格。
// English: Prepare solver groups from the domain-to-epoch map. Restore the prior layout and invalidate trial results on failure.
#ifdef SUNDIALS_ENABLE

#include "ConstraintExecutionRuntime.h"
#include "marco/Runtime/Simulation/Options.h"
#include "marco/Runtime/Support/MemoryManagement.h"
#include <algorithm>
#include <iostream>
#include <new>
#include <stdexcept>

namespace marco::runtime::sundials::ida {

bool IDAInstance::isStaticSupportClosure(
    const SolverExecutionGroupDescriptor &group,
    const ConstraintComponentExecutionRuntime &execution) const {
  // 中文：只消费已验证注册和真实owned变量角色；不从数值、名称或一次
  // 健康检查推断结构。布局/epoch重建时重新判定，不能跨配置复用此事实。
  // Consume validated registration and actual owned roles, never numerical
  // values or names. Re-derive on every layout/epoch construction.
  // The execution mode chooses an existing numerical route; it is not a
  // mathematical coordinate role. A certified implicit algebraic support
  // closure needs full F/J health, but has no physical state chart to invent.
  // 中文：执行mode不是坐标角色。已认证隐式support同样检查完整F/J，
  // 不能仅因需要隐式求解便要求不存在的物理状态chart。
  if ((group.mode != "exact_causalized" && group.mode != "implicit_closure") ||
      !execution.localScalars ||
      group.localEquationScalars != execution.localScalars ||
      group.localVariableScalars != execution.localScalars ||
      execution.semanticComponentIds.empty() || execution.switchScope)
    return false;
  for (uint64_t id : execution.semanticComponentIds) {
    auto found = constraintComponents.find(id);
    if (found == constraintComponents.end())
      return false;
    const auto &component = found->second;
    if (component.positionScalars || component.residualPositionScalars ||
        component.tangentScalars || component.residualTangentScalars ||
        component.highestScalars || component.residualHighestScalars ||
        !component.supportScalars || !component.residualSupportScalars)
      return false;
  }
  for (Variable variable : execution.globalVariables)
    if (stateVariablesMapping.count(variable))
      return false;
  return true;
}

bool IDAInstance::chargeRequiredPreparation(uint64_t work, uint64_t storage) {
  if (requiredPreparation.charge(work, storage))
    return true;
  expectedConstraintFailure |= initialized;
  std::cerr << "[IDA] required preparation resource_failure: accounting overflow\n";
  return false;
}

bool IDAInstance::chargeRequiredControl(uint64_t work, uint64_t storage) {
  if (requiredPreparation.chargeControl(work, storage))
    return true;
  expectedConstraintFailure |= initialized;
  std::cerr << "[IDA] required control resource_limit: cumulative event/progress budget\n";
  return false;
}

std::unique_ptr<IDAInstance::ConstraintPreparationSnapshot>
IDAInstance::captureConstraintPreparation() {
  // 中文：只复制准备元数据，求解对象以move保有；绝不复制模型状态／数值缓存。
  // 注册容器给出此次复制上界，所有计费先于分配，实例累计账本不随失败回退。
  // English: Copy preparation metadata, retaining solvers by move. Do not copy
  // model state or numeric caches. Registered containers bound the copy;
  // precharge before allocation and never roll back cumulative accounting.
  auto charge = [&](uint64_t count, uint64_t bytes) {
    uint64_t storage;
    return PreparationAccounting::multiply(count, bytes, storage) &&
           chargeRequiredPreparation(count, storage);
  };
  if (!charge(1, sizeof(ConstraintPreparationSnapshot)) ||
      !charge(localConstraintVariables.size() + localConstraintEquations.size(), 1) ||
      !charge(variableOffsets.size() + equationOffsets.size(), sizeof(uint64_t)) ||
      !charge(activeEpochRuntimeExecutionGroupIds.size(), 4 * sizeof(uint64_t)) ||
      !charge(executableConstraintComponents.size(), 4 * sizeof(uint64_t)) ||
      !charge(epochRuntimeExecutionGroupIds.size(), 7 * sizeof(uint64_t)) ||
      !charge(preparedConstraintConfiguration.size(), 5 * sizeof(uint64_t)))
    throw std::length_error("required preparation snapshot bound overflow");
  for (const auto &[id, group] : solverExecutionGroups) {
    (void)id;
    if (!charge(1, sizeof(SolverExecutionGroupDescriptor) + 3 * sizeof(void *)) ||
        !charge(group.dependencies.size() + group.semanticComponentIds.size(),
                4 * sizeof(uint64_t)) ||
        !charge(group.kind.size() + group.mode.size() + 2, sizeof(char)))
      throw std::length_error("required preparation group bound overflow");
  }
  auto state = std::make_unique<ConstraintPreparationSnapshot>();
  state->configuration = preparedConstraintConfiguration;
  state->valid = constraintPreparationValid;
  state->localVariables = localConstraintVariables;
  state->localEquations = localConstraintEquations;
  state->groups = solverExecutionGroups;
  state->executable = executableConstraintComponents;
  state->activeRuntimeGroups = activeEpochRuntimeExecutionGroupIds;
  state->runtimeIds = epochRuntimeExecutionGroupIds;
  state->variableOffsets = variableOffsets;
  state->equationOffsets = equationOffsets;
  // This is last: allocation failure above leaves the active solver untouched.
  // 中文：最后才移动不可复制求解对象，前面的分配失败不会破坏现有布局。
  state->executions = std::move(constraintComponentExecutions);
  return state;
}

void IDAInstance::restoreConstraintPreparation(ConstraintPreparationSnapshot &state) {
  localConstraintVariables = std::move(state.localVariables);
  localConstraintEquations = std::move(state.localEquations);
  solverExecutionGroups = std::move(state.groups);
  executableConstraintComponents = std::move(state.executable);
  activeEpochRuntimeExecutionGroupIds = std::move(state.activeRuntimeGroups);
  epochRuntimeExecutionGroupIds = std::move(state.runtimeIds);
  variableOffsets = std::move(state.variableOffsets);
  equationOffsets = std::move(state.equationOffsets);
  constraintComponentExecutions = std::move(state.executions);
  preparedConstraintConfiguration = std::move(state.configuration);
  constraintPreparationValid = state.valid;
  invalidateConstraintPreparationTrials();
}

void IDAInstance::invalidateConstraintPreparationTrials(bool lendEndpoint) {
  // 中文：回滚运输布局／容量，不运输数值证书。原checkpoint还原模型值，
  // 下一次原local solve/factorize从当前试探输入重新建立F/J与健康证书。
  // English: Restore layout/capacity, never numeric authority. The original
  // checkpoint restores values; local solve/factorize recomputes F/J and health.
  for (auto &execution : constraintComponentExecutions) {
    execution->totalResponses.clear();
    execution->lastHealthCertificate = {};
    execution->solver->invalidateTrialState();
    if (auto *f = execution->reconstruction.get()) {
      // 中文：不外借当前点响应或端点健康结论，限定的弦步只可借用获准的因子。
      // Never lend a current-point response or the endpoint's health verdict.
      // A scoped chord may call solveLinear only with its original trial.
      if (lendEndpoint) {
        f->completedPointGeneration = 0;
        f->current = false;
        f->sensitivityReady = false;
      } else {
        f->invalidate();
      }
    }
  }
}

void IDAInstance::releaseAcceptedPreparation() {
  if (!physicalEventEntry && !evaluatingBasisCandidate)
    acceptedPreparationBackup.reset();
}

bool IDAInstance::prepareConstraintComponentExecutions() {
  // 中文：无C2模型保持原准备路线，不为可选功能建立事务容器。
  // English: Ordinary non-C2 models retain their original preparation path.
  if (constraintComponents.empty() && constraintExecutionEpochs.empty())
    return buildConstraintComponentExecutions();
  std::unique_ptr<ConstraintPreparationSnapshot> previous;
  try {
    // 中文：注册初始化后不可变。配置键是domain→epoch，不是随机组号或hash；
    // 恢复旧配置无需重新分配准备资源，也不依赖可选优化剩余额度。
    // English: Registration is immutable after initialization. Bind by the
    // domain->epoch configuration, not a random group ID/hash. Recovery of the
    // accepted layout requires neither new preparation allocations nor an
    // optional optimization budget.
    if (initialized && acceptedPreparationBackup &&
        acceptedPreparationBackup->valid &&
        acceptedPreparationBackup->configuration == activeConstraintStateSets) {
      // Even accounting failure must not prevent physical rollback. It marks
      // fail-stop above; the coordinator still restores the accepted values.
      // 中文：计费失败登记fail-stop，但不能阻止原协调器还原已接受物理状态。
      chargeRequiredPreparation(1);
      auto accepted = std::move(acceptedPreparationBackup);
      restoreConstraintPreparation(*accepted);
      ++preparationReuses;
      return true;
    }
    // 中文：构造失败已经还原previous时，协调器会再次请求原配置。
    // 该布局仍有效且注册不可变；复用现存资源，不能在持续内存失败时
    // 再次分配旧solver。仅失效数值试探，不把旧F/J或健康证书复用。
    // English: A failed build has already restored the previous layout. The
    // coordinator may request it again during rollback. Reuse these live,
    // registration-bound resources even under persistent allocation failure;
    // invalidate all numeric trials rather than reuse old F/J or certificates.
    if (initialized && constraintPreparationValid &&
        preparedConstraintConfiguration == activeConstraintStateSets) {
      chargeRequiredPreparation(1);
      invalidateConstraintPreparationTrials();
      ++preparationReuses;
      return true;
    }
    if (simulation::getOptions().profiling)
      printConstraintExecutionStatistics("[ida-local-retired-statistics]");
    previous = captureConstraintPreparation();
    if (!buildConstraintComponentExecutions()) {
      restoreConstraintPreparation(*previous);
      expectedConstraintFailure |= initialized;
      return false;
    }
    preparedConstraintConfiguration = activeConstraintStateSets;
    constraintPreparationValid = true;
    ++preparationBuilds;
    // The first private candidate retains the accepted resource set until a
    // stable accepted checkpoint is published. Later private trials cannot
    // replace that recovery anchor with another trial's layout.
    // 中文：首个私有候选保有已接受资源，后续试探不得覆盖恢复锚点。
    if (initialized && previous->valid && !acceptedPreparationBackup)
      acceptedPreparationBackup = std::move(previous);
    if (simulation::getOptions().profiling)
      std::cerr << "[ida-required-preparation] builds=" << preparationBuilds
                << " restored=" << preparationReuses
                << " skipped_families=" << preparationSkippedFamilies
                << " visited_rows=" << preparationVisitedRows
                << " cumulative_work=" << requiredPreparation.work()
                << " cumulative_storage=" << requiredPreparation.bytes() << '\n';
    return true;
  } catch (const std::bad_alloc &) {
    std::cerr << "[IDA] required preparation resource_failure: allocation\n";
  } catch (const std::length_error &error) {
    std::cerr << "[IDA] required preparation resource_failure: " << error.what() << '\n';
  } catch (...) {
    std::cerr << "[IDA] required preparation callback_failure\n";
  }
  if (previous)
    restoreConstraintPreparation(*previous);
  expectedConstraintFailure |= initialized;
  return false;
}

IDAInstance::CouplingSeedStatus IDAInstance::attachCouplingSeeds(
    ConstraintComponentExecutionRuntime &execution, Equation equation,
    Variable variable) {
  if (equation >= jacobianFunctions.size() ||
      variable >= jacobianFunctions[equation].size() ||
      !jacobianFunctions[equation][variable].first)
    return CouplingSeedStatus::MissingCallback;
  const auto &descriptor = jacobianFunctions[equation][variable];
  if (execution.couplingSeeds.count(descriptor.first))
    return CouplingSeedStatus::Ready;
  // 中文：初始化重试会创建新pool，旧pool的seed ID不能运输到新pool。
  // English: An initialization retry creates a new pool. Old seed IDs cannot
  // be transported into it, even with identical group/callback registrations.
  const auto storageKey = std::make_pair(memoryPoolId, execution.executionGroupId);
  auto groupIt = constraintSeedStorage.find(storageKey);
  if (groupIt == constraintSeedStorage.end()) {
    if (!chargeRequiredPreparation(1, sizeof(decltype(constraintSeedStorage)::value_type) +
                                    3 * sizeof(void *)))
      return CouplingSeedStatus::ResourceFailure;
    groupIt = constraintSeedStorage.emplace(storageKey,
                                            decltype(constraintSeedStorage)::mapped_type{}).first;
  }
  auto &group = groupIt->second;
  auto found = group.find(descriptor.first);
  auto &pool = MemoryPoolManager::getInstance().get(memoryPoolId);
  if (found == group.end()) {
    uint64_t bytes;
    if (!PreparationAccounting::multiply(descriptor.second.size(),
                                         2 * sizeof(uint64_t), bytes) ||
        !chargeRequiredPreparation(descriptor.second.size() + 1,
            bytes + sizeof(CouplingSeedStorage) + 3 * sizeof(void *)))
      return CouplingSeedStatus::ResourceFailure;
    for (uint64_t size : descriptor.second)
      if (!PreparationAccounting::multiply(size, sizeof(double), bytes) ||
          !chargeRequiredPreparation(1, bytes))
        return CouplingSeedStatus::ResourceFailure;
    CouplingSeedStorage storage;
    storage.sizes = descriptor.second;
    for (uint64_t size : storage.sizes) {
      const uint64_t id = pool.create(size);
      if (size && !pool.get(id))
        return CouplingSeedStatus::ResourceFailure;
      storage.ids.push_back(id);
    }
    found = group.emplace(descriptor.first, std::move(storage)).first;
  }
  if (found->second.sizes != descriptor.second) {
    std::cerr << "[IDA] required preparation invalid_registration: seed shape changed\n";
    return CouplingSeedStatus::MissingCallback;
  }
  uint64_t copyBytes;
  if (!PreparationAccounting::multiply(found->second.ids.size(), sizeof(uint64_t), copyBytes) ||
      !chargeRequiredPreparation(found->second.ids.size() + 1, copyBytes + 3 * sizeof(void *)))
    return CouplingSeedStatus::ResourceFailure;
  for (size_t i = 0; i < found->second.sizes.size(); ++i) {
    const uint64_t size = found->second.sizes[i];
    if (!chargeRequiredPreparation(size))
      return CouplingSeedStatus::ResourceFailure;
    if (size)
      std::fill_n(pool.get(found->second.ids[i]), size, 0.0);
  }
  execution.couplingSeeds.emplace(descriptor.first, found->second.ids);
  return CouplingSeedStatus::Ready;
}

} // namespace marco::runtime::sundials::ida

#endif
