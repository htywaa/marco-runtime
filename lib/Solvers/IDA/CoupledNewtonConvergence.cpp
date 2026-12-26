// 中文：复用 IDA 的牛顿收敛判定；沿用旧弦矩阵时，首轮大修正还须观测当次收缩。
// English: Delegate to IDA's Newton test, but require evidence of contraction after a large first update with a reused chord matrix.
#ifdef SUNDIALS_ENABLE
#include "CoupledNewtonConvergence.h"
#include <cmath>

namespace marco::runtime::sundials::ida {
CoupledNewtonConvergence::~CoupledNewtonConvergence() {
  if (solver)
    SUNNonlinSolFree(solver);
}

bool CoupledNewtonConvergence::attach(void *ida, N_Vector state) {
#if SUNDIALS_VERSION_MAJOR >= 6
  solver = SUNNonlinSol_Newton(state, state->sunctx);
#else
  solver = SUNNonlinSol_Newton(state);
#endif
  if (!solver || IDASetNonlinearSolver(ida, solver) != IDA_SUCCESS)
    return false;
  // 中文：挂接后才可保存 IDA 安装的原生判定及上下文，必须传回其失败状态。
  // IDA installs its native convergence test when attaching a Newton
  // solver. Keep that test and its own data, including convergence failures.
  auto *newton = static_cast<SUNNonlinearSolverContent_Newton>(solver->content);
  nativeCheck = newton->CTest;
  nativeContext = newton->ctest_data;
  runNewton = solver->ops->solve;
  if (!nativeCheck || !runNewton ||
      SUNNonlinSolSetConvTestFn(solver, check, this) != SUN_NLS_SUCCESS)
    return false;
  solver->ops->solve = solve;
  return true;
}

void CoupledNewtonConvergence::noteIntegrationJacobian() {
  if (solving)
    currentLinearization = true;
}

int CoupledNewtonConvergence::solve(SUNNonlinearSolver solver, N_Vector prediction,
                                    N_Vector correction, N_Vector weights,
                                    realtype tolerance, booleantype setup,
                                    void *memory) {
  auto *newton = static_cast<SUNNonlinearSolverContent_Newton>(solver->content);
  auto *self = static_cast<CoupledNewtonConvergence *>(newton->ctest_data);
  if (!self || self->solving)
    return SUN_NLS_MEM_NULL;
  self->solving = true;
  self->currentLinearization = false;
  const int status = self->runNewton(solver, prediction, correction, weights,
                                     tolerance, setup, memory);
  self->solving = false;
  return status;
}

int CoupledNewtonConvergence::check(SUNNonlinearSolver solver, N_Vector correction,
                                    N_Vector increment, realtype tolerance,
                                    N_Vector weights, void *context) {
  auto &self = *static_cast<CoupledNewtonConvergence *>(context);
  const int status = self.nativeCheck(solver, correction, increment, tolerance,
                                      weights, self.nativeContext);
  if (status != SUN_NLS_SUCCESS || self.currentLinearization)
    return status;
  int iteration;
  if (!self.solving || SUNNonlinSolGetCurIter(solver, &iteration) != SUN_NLS_SUCCESS)
    return SUN_NLS_EXT_FAIL;
  if (iteration != 0)
    return status;
  // A chord from an earlier trial may predict small *remaining* error from
  // an old contraction rate. A large first update has no observed contraction
  // in this trial yet. Let the native Newton solver measure it with the next
  // original F evaluation, using the same norm, tolerance and iteration cap.
  // 中文：旧分解仍作弦迭代，原尺度内的小更新以及当次已测收缩均沿用原判定。
  const realtype norm = N_VWrmsNorm(increment, weights);
  if (!std::isfinite(norm))
    return SUN_NLS_CONV_RECVR;
  return norm > tolerance ? SUN_NLS_CONTINUE : SUN_NLS_SUCCESS;
}
} // namespace marco::runtime::sundials::ida
#endif
