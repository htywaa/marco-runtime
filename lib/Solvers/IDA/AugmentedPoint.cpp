// 中文：对固定状态点分别检验物理值和率的方向，避免消元相消放宽原行判据。
// English: Check value and rate directions separately at a fixed state so elimination cannot weaken the original row tests through cancellation.
#include "AugmentedLinearSolver.h"
#ifdef SUNDIALS_ENABLE
#include "C2ReconstructionRuntime.h"
#include "ConstraintExecutionRuntime.h"
#include "FixedTimeExecution.h"
#include "marco/Runtime/Solvers/IDA/Options.h"
#include <cmath>
#include <iostream>
#include <limits>

namespace marco::runtime::sundials::ida {

// The operator acts on the original blocks, independently of the integrator's
// last factor. Only a completed entry trial can use this short-lived object.
// At a physical transition the private guess and committed point must bind
// independently and can never exchange numerical evidence.
// 入场试探可在初值、一致化私有侧、已提交事件侧或末点独立完成全量检查。
AugmentedLinearSolver::Result AugmentedLinearSolver::verifyInitial(
    PublicationAffineExecution &source, double t, const Vector &nominals,
    const std::function<int(bool)> &evaluate, const double *rawResidual,
    Vector &rows, Vector &correction) {
  auto &x = source.owner;
  auto *clock = x.fixedTimeExecution.get();
  if (!x.linearSolver || x.linearSolver->ops->getid != identifier || !clock ||
      !clock->point || !clock->point->needsPhysicalResidualScale() ||
      clock->publication.get() != &source ||
      clock->pointEpoch != x.basisEpoch || clock->checkingInitial ||
      clock->inLinearStep || clock->initialLinearization ||
      clock->checkingReturnedExterior || forceFullPublication() ||
      x.pendingModelEvent || x.pendingBasisSwitch || x.evaluatingBasisCandidate ||
      x.constraintComponentExecutions.size() != 1 ||
      !x.modelEvents.isInitialized() || x.modelEvents.proposalActive() ||
      !x.tolerancesVector || get(x.linearSolver).disabled ||
      nominals.size() != x.scalarVariablesNumber || !rawResidual ||
      !source.unchangedContext(t))
    return Result::Schur;
  const auto &c = x.acceptedConstraintCheckpoint;
  const bool stable = !x.physicalEventEntry && !clock->eventExterior &&
                      !x.modelEventConsistencyActive;
  const bool start = stable && t == x.startTime &&
                     !x.continuousEventSideEntered &&
                     !x.verifyFirstOrderAfterReInit && get(x.linearSolver).layout;
  const bool committed = stable && c.valid && c.time == t &&
                         c.relations == x.modelEvents.state() &&
                         (t == x.endTime ||
                          (x.verifyFirstOrderAfterReInit &&
                           x.restartRecovery.active));
  const bool event = x.physicalEventEntry && x.modelEventConsistencyActive &&
                     clock->holdsEventPointScope(t, x.basisEpoch,
                                                 x.modelEvents.state());
  if (!start && !committed && !event)
    return Result::Schur;
  if (!x.chargeRequiredPreparation(12 * nominals.size() + 1,
                                   sizeof(AugmentedLinearSolver) +
                                       96 * nominals.size()))
    return Result::Invalid;
  AugmentedLinearSolver a(x);
  a.atPoint = &nominals;
  if (!a.defaults())
    return Result::Schur;
  {
    struct Scope {
      FixedTimeExecution &clock;
      ~Scope() { clock.checkingInitial = nullptr; }
    } guard{*clock};
    clock->checkingInitial = &a;
    if (evaluate(true))
      return Result::Invalid;
  }
  if (!a.prepared)
    return Result::Schur;
  if (evaluate(false))
    return Result::Invalid;
  Vector rhs(nominals.size());
  for (size_t i = 0; i < rhs.size(); ++i) {
    if (!std::isfinite(rawResidual[i]))
      return Result::Invalid;
    rhs[i] = -rawResidual[i];
  }
  if (!a.correct(rhs.data(), a.n,
                 [](const Vector &, unsigned) { return true; }))
    return a.decline("entry-defect");
  rows.swap(a.provenScales);
  correction.assign(a.solution.begin(), a.solution.begin() + a.n);
  ++a.solved;
  return Result::Ready;
}

// For a row of J11 - J12 inv(J22) J21, entries outside the Cartesian
// product of participating rows and columns are EXACTLY the direct ones.
// Removing other terms only decreases sum(abs(Jij)*nominal[j]), therefore
// the residual multiplier can only increase (a STRICTER test). No assumption
// that the two terms cannot cancel. The same rule applies to each seed.
// 中文：只计不受消元影响的直连列；可能相消的一项也不用来放松残差。
bool AugmentedLinearSolver::atLeastAsStrict(
    const std::vector<std::pair<Index, double>> &row, const Vector &nominal,
    const std::vector<uint8_t> &externalColumns, bool coupled, double &scale) {
  if (nominal.size() != externalColumns.size())
    return false;
  double magnitude = 0;
  for (auto [column, value] : row) {
    if (column < 0 || size_t(column) >= nominal.size() ||
        !std::isfinite(value) || !(nominal[column] > 0) ||
        !std::isfinite(nominal[column]))
      return false;
    if (!coupled || !externalColumns[column])
      magnitude += std::abs(value) * nominal[column];
  }
  if (!std::isfinite(magnitude))
    return false;
  scale = std::min(scale, 1. / std::max(1., magnitude));
  return scale > 0 && std::isfinite(scale);
}

int AugmentedLinearSolver::pointMatrix(double t,
                                       const std::function<bool()> &advance) {
  if (!atPoint || !advance || prepared)
    return -1;
  auto result = prepare(t, 0);
  if (result != Result::Ready)
    return result == Result::Invalid ? -1 : 0;
  auto &g = *x.constraintComponentExecutions.front();
  auto &f = *g.reconstruction;
  std::vector<uint8_t> coupled(n, 0), columns(n, 0);
  for (auto const &e : local)
    coupled[row[e.out]] = 1;
  for (auto c : outerIndex)
    columns[c] = 1;
  provenScales.assign(n, 1.);
  auto capture = [&] {
    for (Index i = 0; i < n; ++i)
      if (!atLeastAsStrict(x.jacobianMatrixData[i], *atPoint, columns,
                           coupled[i], provenScales[i]))
        return false;
    return true;
  };
  if (!capture() || !advance() || !capture())
    return -1;
  for (const auto &e : direct)
    matrix[e.out] = x.jacobianMatrixData[e.r][e.slot].second;
  // J12 and J22 are local value derivatives at exactly this trial.
  // J21 must be regenerated with the independent point/rate seeds.
  // 值方向资格不移给率方向；另证它的全列响应有限。
  std::fill(bounds.begin(), bounds.end(), 0);
  for (const auto &e : external) {
    const auto &[eq, at] = g.localScalarRows[e.r];
    if (!x.evaluateConstraintJacobian(
            g, eq, at, g.outerCouplingColumns[e.column], t, 0, matrix[e.out],
            IDAInstance::JacobianPurpose::FixedStatePoint) ||
        !std::isfinite(matrix[e.out]))
      return -1;
    bounds[e.r] = std::max(bounds[e.r],
                           std::abs(static_cast<long double>(matrix[e.out])));
  }
  auto *j = f.core->getOriginalJacobian(f.trial);
  if (!j || !f.current || x.basisEpoch != epoch)
    return -1;
  if (!comparison.enclose(f.layout.rowPointers, f.layout.columnIndices, *j,
                          bounds, response) ||
      !std::all_of(response.begin(), response.end(), [](auto v) {
        return v >= 0 && v < std::numeric_limits<double>::max();
      })) {
    decline("entry-response");
    return 0;
  }
  if (!factor()) {
    decline("entry-factor");
    return 0;
  }
  ++jacobians;
  prepared = true;
  return 0;
}
} // namespace marco::runtime::sundials::ida
#endif
