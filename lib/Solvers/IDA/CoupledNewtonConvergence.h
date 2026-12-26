#ifndef MARCO_RUNTIME_IDA_COUPLEDNEWTONCONVERGENCE_H
#define MARCO_RUNTIME_IDA_COUPLEDNEWTONCONVERGENCE_H

#ifdef SUNDIALS_ENABLE
#include <ida/ida.h>
#include <sunnonlinsol/sunnonlinsol_newton.h>

namespace marco::runtime::sundials::ida {
// Owns the standard IDA Newton corrector for an instance with an eliminated
// constraint subsystem. The only extra fact lives for one nonlinear solve:
// whether IDA obtained a new integration Jacobian in that solve.
// 中文：只在当前非线性试探内记录线性化是否更新，不保存残差或数值矩阵。
class CoupledNewtonConvergence {
public:
  // 中文：持有求解器的实例须比挂接的回调活得更久。
  // English: The owning instance must outlive the callbacks installed on its solver.
  CoupledNewtonConvergence() = default;
  CoupledNewtonConvergence(const CoupledNewtonConvergence &) = delete;
  CoupledNewtonConvergence &operator=(const CoupledNewtonConvergence &) = delete;
  ~CoupledNewtonConvergence();
  bool attach(void *ida, N_Vector state);
  void noteIntegrationJacobian();

private:
  static int solve(SUNNonlinearSolver solver, N_Vector prediction,
                   N_Vector correction, N_Vector weights, realtype tolerance,
                   booleantype setup, void *memory);
  static int check(SUNNonlinearSolver solver, N_Vector correction,
                   N_Vector increment, realtype tolerance, N_Vector weights,
                   void *context);
  SUNNonlinearSolver solver{nullptr};
  decltype(&SUNNonlinSolSolve) runNewton{nullptr};
  SUNNonlinSolConvTestFn nativeCheck{nullptr};
  void *nativeContext{nullptr};
  bool solving{false};
  bool currentLinearization{false};
};
} // namespace marco::runtime::sundials::ida
#endif
#endif
