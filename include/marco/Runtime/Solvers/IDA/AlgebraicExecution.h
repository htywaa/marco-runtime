// 中文：将一次代数点求解的停止条件与当前原方程的验收分开，调用方负责提交。
// English: Separate a point solver's stopping criterion from acceptance against the current equations. The caller owns the commit.
#ifndef MARCO_RUNTIME_SOLVERS_IDA_ALGEBRAICEXECUTION_H
#define MARCO_RUNTIME_SOLVERS_IDA_ALGEBRAICEXECUTION_H

#ifdef SUNDIALS_ENABLE
#include "marco/Runtime/Solvers/KINSOL/SparseNonlinearSystem.h"
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace marco::runtime::sundials::ida {
class PublicationAffineExecution;
/// 中文：已认证零状态系统的固定时刻求解适配；不拥有时间队列、事件
/// 事务或模型存储。每次调用重算 F/J，调用者负责完整模型的提交／恢复。
/// Fixed-time adapter for certified zero-state systems. It owns neither the
/// time queue, event transaction nor model storage. F/J are fresh per call;
/// its caller owns complete-model publication and rollback.
class AlgebraicExecution {
public:
  using Kernel = kinsol::SparseNonlinearSystem;
  using Residual = std::function<int(double, N_Vector, N_Vector)>;
  using Jacobian = std::function<int(double, N_Vector, N_Vector, SUNMatrix)>;
  // The producer supplies equation scales from the same freshly assembled
  // physical point. This is not an alternative solve Jacobian or tolerance.
  // 中文：同一新鲜物理点提供原方程尺度，不替换求解J或容差。
  using ResidualScaleProvider = std::function<const std::vector<double> *()>;
  // A source-bound owner actually solves and restores its certified affine
  // rate block, then returns the exact columns it has certified at these
  // values. This is not a flag inferred from a sampled F/J. A null result
  // rejects the private trial. The borrowed mask is valid only for this check.
  // 中文：由源证书owner实际求解/恢复后借出本点列掩码；不能用采样猜证明。
  struct SourceAffineCompletion {
    std::function<const std::vector<uint8_t> *(double, N_Vector)> complete;
    // 中文：所有原残差、雅可比与恢复回调返回后重验，不能让回调改动使已取凭据失效。
    // Revalidate after all original F/J/recovery callbacks. A callback must
    // not invalidate the point or its binding after completion returned.
    std::function<bool(double, N_Vector)> isCurrent;
  };

  AlgebraicExecution(Kernel::Configuration configuration, Residual residual,
                     Jacobian jacobian, std::vector<double> nominals,
                     std::vector<double> absoluteTolerances,
                     double relativeTolerance);
  ~AlgebraicExecution();
  bool solve(double time, N_Vector destination);
  bool solve(double time, N_Vector destination,
             const ResidualScaleProvider &physicalScale);
  // Borrow roles only for this call's failure diagnostic. They do not alter
  // the guard, derive rate tolerances, or become cached solver state.
  // 中文：仅借用本次角色说明失败对象，不改门、不推导率容差或缓存角色。
  bool solve(double time, N_Vector destination,
             const ResidualScaleProvider &physicalScale,
             const std::vector<uint8_t> &rateColumns);
  bool solve(double time, N_Vector destination,
             const ResidualScaleProvider &physicalScale,
             const std::vector<uint8_t> &rateColumns,
             const SourceAffineCompletion &completion);
  const std::string &error() const { return failure; }
  double maximumCorrection() const { return correctionNorm; }
  double maximumResidual() const { return residualNorm; }
  void printStatistics() const;
  // 中文：异常必须在实际worker调用边界变成失败，不能越过线程池的
  // noexcept边界后才尝试恢复。仅新代数后端使用，旧后端契约不变。
  // Translate exceptions at the actual worker-call boundary, before crossing
  // the pool's noexcept boundary. Legacy backend behavior remains unchanged.
  template <typename Callback>
  static int invokeCallback(Callback &&callback) noexcept {
    try {
      return callback();
    } catch (...) {
      return -1;
    }
  }

private:
  friend class FixedStatePointExecution;
  bool solveBoundPoint(double time, N_Vector destination,
      const ResidualScaleProvider &, const std::vector<uint8_t> &,
      const SourceAffineCompletion &, bool completionOnly, PublicationAffineExecution *,
      bool blockCorrection=false);
  bool solveBoundLimit(double time, N_Vector destination,
      const ResidualScaleProvider &, const std::vector<uint8_t> &,
      const SourceAffineCompletion &, double limit, bool completionOnly, PublicationAffineExecution *,
      bool blockCorrection=false);
  bool solvePoint(double time, N_Vector destination,
                  const ResidualScaleProvider &physicalScale,
                  const std::vector<uint8_t> &rateColumns,
                  const SourceAffineCompletion &completion, bool completionOnly);
  bool solveWithFunctionNormLimit(double time, N_Vector destination,
                                  const ResidualScaleProvider &physicalScale,
                                  const std::vector<uint8_t> &rateColumns,
                                  const SourceAffineCompletion &completion,
                                  double limit, bool completionOnly);
  // 中文：入口分解未获认证时仍可求解，不能凭此状态接受最终结果。
  // English: An uncertified entry factorization may still lead to a solve. It cannot authorize acceptance.
  enum class AccuracyStatus { Accepted, NeedsSolve, UncertifiedFactorization, Failure,
                              TryInitialMove, RestoreInitial };
  /// 中文：在当前输入重新认证，不以时间相同或旧成功码复用数值结论。
  /// Re-certify the current input, never reuse a result by time or stop flag.
  AccuracyStatus checkAccuracy(double time, N_Vector values,
                               bool &needsScaling);
  AccuracyStatus checkAccuracy(double time, N_Vector values,
                               bool &needsScaling,
                               const ResidualScaleProvider &physicalScale);
  AccuracyStatus checkAccuracy(double time, N_Vector values,
                               bool &needsScaling,
                               const ResidualScaleProvider &physicalScale,
                               const std::vector<uint8_t> &rateColumns);
  AccuracyStatus checkAccuracy(double time, N_Vector values,
                               bool &needsScaling,
                               const ResidualScaleProvider &physicalScale,
                               const std::vector<uint8_t> &rateColumns,
                               const SourceAffineCompletion &completion,
                               const std::vector<uint8_t> *certified = nullptr,
                               std::vector<double> *pointDirection = nullptr);
  Kernel::Configuration configuration;
  AccuracyStatus checkBoundAccuracy(double time, N_Vector values, bool &needsScaling,
      const ResidualScaleProvider &, const std::vector<uint8_t> &, const SourceAffineCompletion &,
      const std::vector<uint8_t> *, std::vector<double> *, bool retainFullDirection,
      PublicationAffineExecution *source = nullptr, std::vector<double> *entryRows = nullptr);
  Residual residual;
  Jacobian jacobian;
  std::vector<double> nominals, absoluteTolerances;
  double relativeTolerance, currentTime{0};
  std::unique_ptr<Kernel> kernel;
  N_Vector residualScratch{nullptr};
  bool scaled{false}, active{false};
  double correctionNorm{0}, residualNorm{0};
  std::string failure;
};
} // namespace marco::runtime::sundials::ida
#endif
#endif
