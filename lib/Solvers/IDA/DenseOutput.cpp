// 中文：将步内输出绑定到已接受的相邻端点，越过事件或切基时禁止沿用前一段的值。
// English: Bind interior output to adjacent accepted endpoints. Never carry values across an event or basis change.
#ifdef SUNDIALS_ENABLE

#include "C2ReconstructionRuntime.h"
#include "ConstraintExecutionRuntime.h"
#include "FixedTimeExecution.h"
#include "../KINSOL/ReconstructedChord.h"
#include "marco/Runtime/Solvers/IDA/Instance.h"
#include <cmath>
#include <cstdio>

namespace marco::runtime::sundials::ida {

bool IDAInstance::bindOutputStep(realtype left, realtype right) {
  if (!fixedTimeExecution) return true;
  auto &step = fixedTimeExecution->dense;
  const auto &entry = acceptedConstraintCheckpoint;
  // A reconfigurable chart does not require a fixed affine exterior.
  // Reuse accepted endpoint values only, and solve the true dependent
  // coordinates at the interpolated state before publishing anything.
  // 换基图沿用实际已接受端点，插值只作初值，约束及健康仍按原行重建。
  if (outputMode()==OutputMode::Interpolated && !forceFullPublication() &&
      modelEvents.size()==0 && !physicalEventEntry && !pendingModelEvent &&
      !modelEventsFailed && !pendingBasisSwitch && !evaluatingBasisCandidate &&
      !modelEventConsistencyActive && entry.valid && entry.time==right &&
      !constraintExecutionEpochs.empty() && hasFixedStatePointContract() &&
      !constraintComponentExecutions.empty() && scalarPolynomialRegistrationValid &&
      fixedTimeExecution->publicationRegistrationValid &&
      fixedTimeExecution->point && fixedTimeExecution->pointEpoch==basisEpoch &&
      entry.relations==modelEvents.state()) {
    size_t count=0;
    for (const auto &g:constraintComponentExecutions) {
      auto *f=g->reconstruction.get();
      if (!f || !f->current || !f->core || f->trial.epoch!=f->layout.epoch ||
          f->trial.time!=right || !g->hasCoordinateChart ||
          f->stableColumnOffsets.empty() || f->fixedExterior.source ||
          g->localScalarColumns.size()>SIZE_MAX-count) return true;
      count+=g->localScalarColumns.size();
    }
    if (count>SIZE_MAX/16 || !chargeRequiredPreparation(count,16*count)) return false;
    step.bind(left,right,basisEpoch);
    if (!step.ready) return true;
    step.localChart=true;
    step.current.reserve(count);
    for (const auto &g:constraintComponentExecutions)
      for (const auto &c:g->localScalarColumns) {
        auto value=algebraicAndStateVariablesGetters[c.first](c.second.data());
        if (!std::isfinite(value)) {step.reset(); return true;}
        step.current.push_back(value);
      }
    return true;
  }
  if (constraintComponentExecutions.empty() || !entry.valid ||
      entry.time != right || !continuousEventSideEntered ||
      physicalEventEntry || pendingBasisSwitch || pendingModelEvent ||
      evaluatingBasisCandidate || modelEventConsistencyActive ||
      !modelEvents.isInitialized() || !(modelEvents.state() == entry.relations) ||
      !fixedTimeExecution->publicationRegistrationValid ||
      !fixedTimeExecution->publication || !fixedTimeExecution->point ||
      fixedTimeExecution->pointEpoch != basisEpoch || !hasFixedStatePointContract() ||
      forceFullPublication())
    return true;
  for (const auto &g : constraintComponentExecutions) {
    const auto *f = g->reconstruction.get();
    if (!f || !f->core || !f->current || f->trial.time != right ||
        f->trial.epoch != basisEpoch || !f->core->getOriginalJacobian(f->trial) ||
        !g->dependencies.empty() || f->stableColumnOffsets.empty() ||
        f->fixedExterior.source != fixedTimeExecution->publication.get() ||
        f->fixedExterior.directed.size() + f->fixedExterior.columns.size() != g->localScalars)
      return true;
  }
  step.bind(left, right, basisEpoch);
  if (!step.ready || outputMode() != OutputMode::Interpolated ||
      !fixedTimeExecution->point->certificate.accepts(basisEpoch, entry.relations))
    return true;

  // 中文：捕获私有帧前已取检查点；观测失败不得留下部分写入的模型。
  // No display failure is permission to advance with a partially written
  // model. This checkpoint was taken before capturing the private frame.
  try {
    if (fixedTimeExecution->publication->captureObservation(right, step.current))
      return true;
  } catch (...) {
    // 中文：分配失败也必须恢复下方的已接受帧。
    // Restore the accepted frame below, including on allocation failure.
  }
  const bool restored = restoreAcceptedConstraintCheckpoint();
  modelEventsFailed |= !restored;
  std::fprintf(stderr, "[IDA] observation endpoint failed t=%a restored=%d\n",
               double(right), int(restored));
  return false;
}

bool IDAInstance::observeInterior(realtype t) try {
  const auto &step = fixedTimeExecution->dense;
  if (!step.brackets(t) || !canDeferLocalRecovery(t) ||
      outputMode() != OutputMode::Interpolated)
    return false;
  const double theta = (t - step.left) / (step.right - step.left);
  if (!(theta >= 0 && theta <= 1) || !chargeRequiredPreparation(step.current.size()))
    return false;
  const auto *y = N_VGetArrayPointer(variablesVector);
  const auto *yp = N_VGetArrayPointer(derivativesVector);
  for (uint64_t i = 0; i < scalarVariablesNumber; ++i)
    if (!std::isfinite(y[i]) || !std::isfinite(yp[i])) return false;
  // 中文：有向定义可能只是状态的别名，应在 IDA 插值点求值，避免对同一状态再作线性插值。
  // A directed (non-feedback) definition can be a second name for an
  // IDA state. Evaluate its registered expression at Dky, never a chord
  // through the two endpoint copies of that state. No KLU or Newton.
  if (step.localChart) {
    if (step.prior.size()!=step.current.size() || !modelEvents.restoreTime(t)) return false;
    size_t i=0;
    for (const auto &g:constraintComponentExecutions)
      for (const auto &c:g->localScalarColumns) {
        if (i>=step.current.size()) return false;
        const auto value=DenseOutputStep::blend(step.prior[i],step.current[i],theta);
        if (!std::isfinite(value)) return false;
        algebraicAndStateVariablesSetters[c.first](value,c.second.data());
        ++i;
      }
    if (i!=step.current.size() || !refreshConstraintComponents(t) ||
        pendingBasisSwitch || basisEpoch!=step.basis) return false;
    // The chart can retain an algebraic IDA coordinate. Local convergence
    // alone cannot certify its coupled equation. Project at fixed state.
    // 代数坐标仍可能在外层，局部收敛不能充当完整约束证明。
    if (!makePublishedPointConsistent(t)) return false;
  } else if (!modelEvents.restoreTime(t) ||
      !fixedTimeExecution->publication->writeObservation(t, step.prior, step.current, theta))
    return false;
  if (tracePublicationGate())
    std::fprintf(stderr, "[ida-publication] t=%a mode=interpolated ok=1 left=%a right=%a\n",
                 double(t), step.left, step.right);
  return true;
} catch (...) {
  // 中文：整次观测由调用者负责回滚。
  // The caller owns rollback for the entire observation.
  return false;
}

// 中文：延迟回代需要证明当前输出属于同一平滑步，端点仍按完整路径处理。
// English: Deferral requires an observation inside the same smooth step. Endpoints retain the full recovery path.
bool IDAInstance::canDeferLocalRecovery(realtype t) const {
  const auto *clock = fixedTimeExecution.get();
  if (clock && clock->dense.localChart)
    return outputMode()==OutputMode::Interpolated && !forceFullPublication() &&
        clock->dense.brackets(t) && clock->point && clock->pointEpoch==basisEpoch &&
        clock->dense.contains(t,acceptedConstraintCheckpoint.time,basisEpoch) &&
        acceptedConstraintCheckpoint.valid && t>startTime && t<endTime &&
        modelEvents.size()==0 && !modelEventsFailed && !modelEventConsistencyActive &&
        !physicalEventEntry && !pendingModelEvent && !evaluatingBasisCandidate &&
        !pendingBasisSwitch && scalarPolynomialRegistrationValid &&
        acceptedConstraintCheckpoint.relations==modelEvents.state();
  if (!clock || !clock->point || !clock->publication || clock->eventExterior ||
      !clock->publicationRegistrationValid || !clock->publication->matchesActiveRoles() ||
      !scalarPolynomialRegistrationValid || clock->pointEpoch != basisEpoch ||
      !clock->dense.contains(t, acceptedConstraintCheckpoint.time, basisEpoch) ||
      !acceptedConstraintCheckpoint.valid || !(t > startTime && t < endTime) || t == 0 ||
      !continuousEventSideEntered || modelEventConsistencyActive ||
      pendingBasisSwitch || evaluatingBasisCandidate ||
      (pendingModelEvent && t >= pendingModelEvent->time) ||
      physicalEventEntry || modelEventsFailed || !modelEvents.isInitialized() ||
      !(modelEvents.state() == acceptedConstraintCheckpoint.relations) ||
      modelEvents.nextTime(std::nextafter(t, -INFINITY), t) == t ||
      forceFullPublication() || !clock->point->certificate.accepts(basisEpoch, modelEvents.state()))
    return false;
  return true;
}

// 中文：有向行只读固定输入或前序结果，其余坐标由联合块覆盖；此中间向量不得用于发表或认证。
// prepareC2FixedExterior already proved a disjoint, exhaustive split.
// Every W row reads only fixed inputs or earlier W; every other local
// coordinate is overwritten at the origin and at the solution of the same
// joint source block. Do not publish or qualify this intermediate vector.
bool IDAInstance::prepareDirectedOutput(realtype t) {
  auto &step = fixedTimeExecution->dense;
  if (!canDeferLocalRecovery(t)) return step.numericalMiss();
  for (auto &g : constraintComponentExecutions) {
    auto &f = *g->reconstruction;
    if (f.fixedExterior.source != fixedTimeExecution->publication.get() ||
        !chargeRequiredPreparation(2 * g->localScalars + 1))
      return false;
    for (size_t i = 0; i < f.warm.size(); ++i) {
      const auto &c = g->localScalarColumns[f.localForPrivate[i]];
      f.warm[i] = algebraicAndStateVariablesGetters[c.first](c.second.data());
      if (!std::isfinite(f.warm[i])) return step.numericalMiss();
    }
    const int status = evaluateC2DirectedRows(*g, t);
    if (status) return status > 0 ? step.numericalMiss() : false;
    for (const auto &w : f.fixedExterior.directed) {
      const auto &c = g->localScalarColumns[f.localForPrivate[w.column]];
      algebraicAndStateVariablesSetters[c.first](f.warm[w.column], c.second.data());
    }
  }
  return !pendingBasisSwitch;
}
int IDAInstance::verifyDenseReconstruction(ConstraintComponentExecutionRuntime &g,
                                           realtype t) {
  auto &f = *g.reconstruction;
  const auto &step = fixedTimeExecution->dense;
  auto &plan = f.fixedExterior;
  if (!canDeferLocalRecovery(t) || !f.core || f.trial.time != step.right ||
      f.trial.epoch != step.basis || f.originalRows.active || f.current ||
      plan.source != fixedTimeExecution->publication.get())
    return -1;
  if (plan.workPerTrial > UINT64_MAX / 4 ||
      !chargeRequiredPreparation(4 * plan.workPerTrial)) return -1;
  using Chord = kinsol::ReconstructedChord;
  unsigned iterations = 0;
  const auto result = Chord::solve(*f.core, f.trial, t, f.warm, plan.rhs,
                                   f.response, iterations);
  if (tracePublicationGate())
    std::fprintf(stderr, "[ida-chord] t=%a end=%a passes=%u result=%u\n",
                 double(t), double(step.right), iterations, unsigned(result));
  if (result != Chord::Result::Pass)
    return result == Chord::Result::Invalid ? -1 : 1;
  if (iterations > 1) {
    // 中文：局部点变化后仍须核验原始绑定与存储行，失败时由所有者恢复入口。
    // A changed local point is still subject to the full source binding
    // and stored-row checks. The owner restores the entry on any miss.
    for (size_t i = 0; i < f.warm.size(); ++i) {
      const auto &c = g.localScalarColumns[f.localForPrivate[i]];
      algebraicAndStateVariablesSetters[c.first](f.warm[i], c.second.data());
    }
  }
  return 0;
}
} // namespace marco::runtime::sundials::ida
#endif
