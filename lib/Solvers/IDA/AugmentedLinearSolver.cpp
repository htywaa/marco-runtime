// 中文：用联合系统求外层增量。结构不适用与非法输入必须走不同的返回路径。
// English: Solve the joint system for an outer increment. Distinguish an ineligible layout from invalid input.
#include "AugmentedLinearSolver.h"
#ifdef SUNDIALS_ENABLE
#include "ConstraintExecutionRuntime.h"
#include "FixedTimeExecution.h"
#include "marco/Runtime/Simulation/Options.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>

namespace marco::runtime::sundials::ida {

AugmentedLinearSolver::AugmentedLinearSolver(IDAInstance &owner)
    : x(owner), policy(c2Linear()),
      observing(simulation::getOptions().profiling) {}

AugmentedLinearSolver::~AugmentedLinearSolver() {
  if (observing)
    std::cerr << (atPoint ? "[ida-augmented-initial]" : "[ida-augmented]")
              << " outer=" << n << " local=" << m
              << " entries=" << matrix.size() << " direct=" << direct.size()
              << " rz=" << local.size() << " gs=" << external.size()
              << " gz=" << privateSlots.size() << " jacobians=" << jacobians
              << " solves=" << solved << " refine=" << refine
              << " declined=" << rejected << " ordinary=" << ordinary
              << " reason=" << reason << " chart_bound=" << worstBound
              << " fill="
              << (numeric ? numeric->lnz + numeric->unz + numeric->nzoff : 0)
              << '\n';
  if (weights)
    N_VDestroy(weights);
  if (original)
    SUNLinSolFree(original);
}

SUNLinearSolver_ID AugmentedLinearSolver::identifier(SUNLinearSolver) {
  return SUNLINEARSOLVER_CUSTOM;
}
AugmentedLinearSolver &AugmentedLinearSolver::get(SUNLinearSolver s) {
  return *static_cast<AugmentedLinearSolver *>(s->content);
}

bool AugmentedLinearSolver::attach(IDAInstance &owner) {
#if SUNDIALS_VERSION_MAJOR < 6
  (void)owner;
  return true;
#else
  if (c2Linear() == C2Linear::Schur ||
      owner.constraintComponentExecutions.size() != 1 ||
      !owner.constraintComponentExecutions[0]->reconstruction ||
      !owner.fixedTimeExecution ||
      !owner.fixedTimeExecution->integrationCorrector ||
      owner.scalarVariablesNumber == 0 || owner.evaluatingBasisCandidate ||
      simulation::getOptions().debug)
    return true;
  if (!owner.chargeRequiredPreparation(1, sizeof(AugmentedLinearSolver)))
    return false;
  auto state =
      std::unique_ptr<AugmentedLinearSolver>(new AugmentedLinearSolver(owner));
  if (!state->defaults())
    return false;
  auto wrapper = SUNLinSolNewEmpty(owner.ctx);
  if (!wrapper)
    return false;
  wrapper->ops->gettype = [](SUNLinearSolver) {
    return SUNLINEARSOLVER_DIRECT;
  };
  wrapper->ops->getid = identifier;
  wrapper->ops->initialize = initialize;
  wrapper->ops->setup = setup;
  wrapper->ops->solve = solve;
  wrapper->ops->lastflag = [](SUNLinearSolver self) { return get(self).last; };
  wrapper->ops->space = [](SUNLinearSolver self, long *real, long *integer) {
    auto &a = get(self);
    int rc = SUNLinSolSpace(a.original, real, integer);
    if (!rc) {
      *real += long(a.matrix.size() + a.solution.size());
      *integer += long(a.starts.size() + a.row.size());
    }
    return rc;
  };
  wrapper->ops->free = [](SUNLinearSolver self) {
    delete &get(self);
    self->content = nullptr;
    SUNLinSolFreeEmpty(self);
    return SUNLS_SUCCESS;
  };
  state->original = owner.linearSolver;
  wrapper->content = state.release();
  owner.linearSolver = wrapper;
  return true;
#endif
}

int AugmentedLinearSolver::initialize(SUNLinearSolver self) {
  auto &a = get(self);
  a.active = a.prepared = false;
  return a.last = SUNLinSolInitialize(a.original);
}

int AugmentedLinearSolver::setup(SUNLinearSolver self, SUNMatrix mat) {
  auto &a = get(self);
  a.active = a.prepared;
  a.prepared = false;
  return a.last = a.active ? SUNLS_SUCCESS : SUNLinSolSetup(a.original, mat);
}

AugmentedLinearSolver::Result AugmentedLinearSolver::decline(const char *why,
                                                             bool permanent) {
  ++rejected;
  reason = why;
  disabled |= permanent;
  prepared = false;
  return Result::Schur;
}

// Only for IDA's original start-time Newton system. Unlike event restarts
// this has no pending event side, no basis transition and no published data.
// 首次初值求解的授权限于回调栈，跨重启、初点发表或错误返回即失效。
int AugmentedLinearSolver::initial(IDAInstance &owner, double horizon,
                                   bool enabled) {
  auto *fixed = owner.fixedTimeExecution.get();
  struct Scope {
    FixedTimeExecution *fixed;
    ~Scope() {
      if (fixed)
        fixed->initialLinearization = false;
    }
  } guard{fixed};
  if (fixed)
    fixed->initialLinearization =
        enabled && !owner.continuousEventSideEntered && !fixed->inLinearStep;
  return IDACalcIC(owner.idaMemory, IDA_YA_YDP_INIT, horizon);
}

AugmentedLinearSolver::Result AugmentedLinearSolver::assemble(IDAInstance &x,
                                                              SUNMatrix mat,
                                                              double t,
                                                              double cj) {
  if (!x.linearSolver || x.linearSolver->ops->getid != identifier ||
      mat != x.sparseMatrix)
    return Result::Schur;
  auto &a = get(x.linearSolver);
  a.prepared = false;
  // Reassemble on this side only. A bound event IC has its own solver,
  // frozen entry, checked private completion and first-order restart.
  // 中文：绝不跨边界带数值矩阵，前侧只认实际接受步起点，
  // 后侧只认本次私有初猜已完成且绑定当前 epoch 的 IDACalcIC。
  const auto *clock = x.fixedTimeExecution.get();
  const auto &accepted = x.acceptedConstraintCheckpoint;
  const bool atStart = clock && clock->initialLinearization && t == x.startTime;
  const bool bound = clock && clock->point &&
                     clock->pointEpoch == x.basisEpoch && accepted.valid &&
                     x.modelEvents.isInitialized() &&
                     !x.modelEvents.proposalActive() &&
                     accepted.relations == x.modelEvents.state();
  const bool fromCheckpoint = bound && clock->inLinearStep &&
                              accepted.time == clock->linearStepStart &&
                              t > accepted.time;
  const bool freshRestart = x.verifyFirstOrderAfterReInit &&
                            x.restartRecovery.active &&
                            x.restartRecovery.currentMaximumOrder == 1;
  const bool privateIC =
      bound && freshRestart && !clock->inLinearStep &&
      !clock->initialLinearization && t > x.startTime && t <= x.endTime &&
      accepted.time == t && x.modelEventConsistencyActive &&
      x.physicalEventEntry && x.physicalEventEntry->valid &&
      x.physicalEventEntry->time == t &&
      clock->holdsEventPointScope(t, x.basisEpoch, x.modelEvents.state());
  const auto inStep = [&]() {
    if (!clock || (!atStart && !clock->inLinearStep) || clock->eventExterior ||
        x.modelEventConsistencyActive || x.physicalEventEntry ||
        (x.verifyFirstOrderAfterReInit && !(fromCheckpoint && freshRestart)) ||
        (!atStart && (!(t > x.startTime) || t > x.endTime)))
      return false;
    if (!x.modelEvents.isConfigured())
      return t < x.endTime;
    if (!x.modelEvents.isInitialized())
      return false;
    const auto edge =
        x.modelEvents.nextTime(atStart ? t : clock->linearStepStart, x.endTime);
    return t < edge || (t == edge && fromCheckpoint);
  };
  if (a.disabled || !clock || clock->checkingReturnedExterior ||
      x.pendingBasisSwitch || x.evaluatingBasisCandidate ||
      x.pendingModelEvent || !std::isfinite(cj) ||
      x.constraintComponentExecutions.size() != 1 ||
      (!privateIC && !inStep())) {
    ++a.ordinary;
    return Result::Schur;
  }
  return a.prepare(t, cj);
}

int AugmentedLinearSolver::solve(SUNLinearSolver self, SUNMatrix mat,
                                 N_Vector result, N_Vector rhs, realtype tol) {
  auto &a = get(self);
  if (!a.active)
    return a.last = SUNLinSolSolve(a.original, mat, result, rhs, tol);
  if (a.disabled || !a.numeric || a.x.basisEpoch != a.epoch ||
      mat != a.x.sparseMatrix)
    return a.last = SUNLS_PACKAGE_FAIL_REC;
  auto *b = N_VGetArrayPointer(rhs);
  auto *out = N_VGetArrayPointer(result);
  if (!b || !out)
    return a.last = SUNLS_ILL_INPUT;
  if (a.correct(b, a.n, [](const Vector &, unsigned) { return true; })) {
    std::copy_n(a.solution.data(), a.n, out);
    ++a.solved;
    return a.last = SUNLS_SUCCESS;
  }
  // Never reconstruct an obsolete chord Jacobian with a newer model state.
  // Request a fresh IDA linearization, and retain the original route.
  // 中文：拒绝未验过的增量，让 IDA 重建当前试探，不跨点借回调。
  a.decline("linear-defect", true);
  return a.last = SUNLS_PACKAGE_FAIL_REC;
}
} // namespace marco::runtime::sundials::ida
#endif
