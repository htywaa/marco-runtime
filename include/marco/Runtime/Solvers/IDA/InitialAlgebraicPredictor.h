// 中文：为一致化后的代数坐标准备起步方向，预测不可用时保留原初值。
// English: Prepare a starting direction for consistent algebraic coordinates. An unavailable prediction leaves the initial values intact.
#ifndef MARCO_RUNTIME_SOLVERS_IDA_INITIALALGEBRAICPREDICTOR_H
#define MARCO_RUNTIME_SOLVERS_IDA_INITIALALGEBRAICPREDICTOR_H

#ifdef SUNDIALS_ENABLE
#include "marco/Runtime/Solvers/KINSOL/SparseNonlinearSystem.h"
#include <functional>
#include <string>
#include <vector>

namespace marco::runtime::sundials::ida {
/// 中文：只生成混合DAE的代数预测切向，不求新状态、不拥有模型或事件事务。
/// 输入角色来自完整注册；临时数值仅在一次一致化点有效，调用者恢复回调存储。
/// Produce only an algebraic predictor for a consistent mixed DAE. Registered
/// roles are authoritative; no state, event, or model storage is owned here.
/// Numerical scratch lives for one point. The caller restores callback storage.
class InitialAlgebraicPredictor {
public:
  enum class Status { Prepared, Unavailable, Failure };
  struct Result {
    Status status;
    std::string detail;
  };
  using Residual = std::function<int(double, N_Vector, N_Vector, N_Vector)>;
  using Jacobian =
      std::function<int(double, double, N_Vector, N_Vector, N_Vector, SUNMatrix)>;

  /// 中文：只在全部准备／线性验证成功后写destination；原y和y'不改。
  /// W奇异或方向不稳定只表示预测不可用，不授予永久结构判断。
  /// Write destination only after complete preparation and a linear check.
  /// Singularity or an unstable direction means unavailable prediction, not
  /// a permanent structural claim. Original y/y' and solver options are intact.
  static Result prepare(double time, double upperTime, uint64_t nonZeros,
                        const std::vector<uint8_t> &states, N_Vector values,
                        N_Vector derivatives, N_Vector destination,
                        const Residual &residual, const Jacobian &jacobian);
};
} // namespace marco::runtime::sundials::ida
#endif
#endif
