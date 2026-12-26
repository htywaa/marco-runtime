// 中文：在创建求解器时按真实外部耦合选择主元策略，避免对其他系统施加填充代价。
// English: Choose pivoting at solver creation from actual external coupling, avoiding extra fill in unrelated systems.
#ifndef MARCO_INTEGRATION_PIVOT_H
#define MARCO_INTEGRATION_PIVOT_H

#include "ConstraintExecutionRuntime.h"
#include <sunlinsol/sunlinsol_klu.h>

namespace marco::runtime::sundials::ida {
// A Schur response can couple algebraic forces to scaled state rates.
// Its diagonal follows the storage order, not a numerically preferred
// pivot. Use a largest-in-column pivot on this factorization only.
// 仅对当前有外部响应的 C2 布局启用列内最大主元。新 epoch 创建线性
// 求解器时重选。该阈值不参与步长、非线性停止或发布资格判断。
template<class Groups>
bool selectIntegrationPivot(SUNLinearSolver solver, const Groups &active) {
#if SUNDIALS_VERSION_MAJOR >= 6
  for (const auto &group : active) {
    if (!group)
      return false;
    if (!group->reconstruction || group->outerCouplingColumns.empty())
      continue;
    auto *settings = SUNLinSol_KLUGetCommon(solver);
    if (!settings)
      return false;
    settings->tol = 1.0;
    break;
  }
#endif
  return true;
}
} // namespace marco::runtime::sundials::ida
#endif
