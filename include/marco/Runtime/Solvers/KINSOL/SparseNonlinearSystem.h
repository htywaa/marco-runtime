#ifndef MARCO_RUNTIME_SOLVERS_KINSOL_SPARSENONLINEARSYSTEM_H
#define MARCO_RUNTIME_SOLVERS_KINSOL_SPARSENONLINEARSYSTEM_H

#ifdef SUNDIALS_ENABLE

#include "kinsol/kinsol.h"
#include "nvector/nvector_serial.h"
#include "sunlinsol/sunlinsol_klu.h"
#include "sunmatrix/sunmatrix_sparse.h"
#include <cstdint>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <vector>

namespace marco::runtime::sundials::ida {
class AlgebraicExecution;
}

namespace marco::runtime::sundials::kinsol {

/// 中文：KINSOL 与 IDA local closure 共用的稀疏非线性内核；所有 scaling、
/// recoverable failure 与 KLU 生命周期都由实例局部配置控制。
/// English: Sparse nonlinear kernel shared by KINSOL and IDA local closures;
/// scaling, recoverable failures, and KLU lifetime are controlled by the
/// instance-local configuration.
class SparseNonlinearSystem {
public:
  /// 中文：区分局部试探点可恢复失败与结构/回调致命失败，IDA 据此决定缩步重试
  /// 还是终止当前执行计划。
  /// English: Distinguishes recoverable trial-point failures from structural
  /// or callback failures so IDA can retry with a smaller step or terminate.
  enum class SolveStatus { Success, RecoverableFailure, FatalFailure };

  // 中文：回调或分配失败不能作为奇异性的证明。
  // A failed callback or allocation is not a certificate of singularity.
  enum class FactorizationStatus {
    Success,
    Singular,
    EvaluationFailure,
    ResourceFailure,
    SolverFailure
  };

  /// 中文：条件证书同时承载小型 dense 精确估计和大型 sparse KLU 估计；
  /// sparseEstimator 标明采用的路径，避免把近似证书误读成完整 dense 分析。
  /// English: The condition certificate represents both exact small dense
  /// estimates and large sparse KLU estimates; sparseEstimator identifies the
  /// path so callers do not mistake it for a full dense analysis.
  struct ConditionEstimate {
    uint64_t rank{0};
    double minimumPivot{0};
    double maximumPivot{0};
    double reciprocalCondition{0};
    double oneNormCondition{0};
    bool rankDeficient{false};
    bool sparseEstimator{false};
  };

  using ResidualCallback =
      std::function<int(N_Vector variables, N_Vector residuals)>;
  using JacobianCallback =
      std::function<int(N_Vector variables, N_Vector residuals,
                        SUNMatrix jacobian)>;

  /// 中文：每个局部系统独立携带容差、Newton 步长和错误输出策略，不继承
  /// 全局 KINSOL CLI 状态。
  /// English: Each local system carries its own tolerances, Newton-step bound,
  /// and error policy instead of inheriting global KINSOL CLI state.
  struct Configuration {
    uint64_t size{0};
    uint64_t nonZeros{0};
    realtype functionNormTolerance{0};
    realtype scaledStepTolerance{0};
    realtype maximumNewtonStep{0};
    bool lineSearch{true};
    bool quietErrors{false};
  };

  // 中文：被动计数按实例生命周期累计，计时为包含内部工作的区间且可重叠；读取统计不会执行残差或 Jacobian。
  // Passive, instance-lifetime counters. Timings are inclusive and overlap;
  // reading these values never evaluates a residual or a Jacobian.
  struct Statistics {
    uint64_t id{0};
    uint64_t solves{0}, residuals{0}, jacobians{0};
    uint64_t factorizations{0}, rightHandSides{0}, conditions{0};
    uint64_t solveNanoseconds{0}, factorNanoseconds{0};
    uint64_t rhsNanoseconds{0}, conditionNanoseconds{0};
    uint64_t nonlinearIterations{0};
    std::map<int, uint64_t> solveFlags;
    uint64_t reusedResiduals{0};
  };

  // 中文：仅在启用 profile 时由本来必需的残差调用填写；它描述最近一次求值，不一定是最后一次求解。
  // Populated only by already-required residual calls while profiling.
  // It describes the most recent evaluation, not necessarily the last solve.
  struct ResidualObservation {
    bool available{false};
    bool finite{true};
    double maximumNorm{0};
    double scaledMaximumNorm{0};
  };

  ResidualObservation getLastResidualObservation() const {
    return lastResidualObservation;
  }

  const Statistics &getStatistics() const { return statistics; }
  void printStatistics(const char *phase) const;

  SparseNonlinearSystem(Configuration configuration,
                        ResidualCallback residualCallback,
                        JacobianCallback jacobianCallback);
  ~SparseNonlinearSystem();

  SparseNonlinearSystem(const SparseNonlinearSystem &) = delete;
  SparseNonlinearSystem &operator=(const SparseNonlinearSystem &) = delete;

  bool initialize();

  /// 中文：solve 只推进非线性迭代；factorize/solveFactorized 则暴露同一
  /// 稀疏 Jacobian 分解，供 component Schur 多右端项重复使用。
  /// English: solve performs nonlinear iteration, while
  /// factorize/solveFactorized expose the same sparse Jacobian factorization
  /// for repeated component Schur right-hand sides.
  SolveStatus solve(realtype time);
  bool factorize(realtype time);
  FactorizationStatus factorizeWithStatus(realtype time);
  bool solveFactorized(const std::vector<double> &rhs,
                       std::vector<double> &solution);

  // 中文：变量与残差分属列、行两个空间，调用者须按各自的标量顺序传入尺度。
  // English: Variable and residual scales belong to column and row spaces respectively. Supply each in its own scalar order.
  bool setScaling(const std::vector<double> &variableScale,
                  const std::vector<double> &residualScale);

  /// 中文：nominal/初始化锚点建立后，变量与残差尺度在后续试探点保持固定，
  /// 使收敛判据和 chart condition 可比较。
  /// English: Once nominal/initialization anchors establish the scales, they
  /// remain fixed across trial points so convergence and chart conditions are
  /// comparable.
  bool setScalingFromVariableNominals(
      const std::vector<double> &variableNominals);
  void setLineSearchEnabled(bool enabled) {
    configuration.lineSearch = enabled;
  }

  bool extractEntries(const std::vector<uint64_t> &rows,
                      const std::vector<uint64_t> &columns,
                      std::vector<double> &values) const;

  /// 中文：condition probe 只提取请求的局部子块；大系统保持 sparse estimate，
  /// 不分配全局 dense matrix。
  /// English: Condition probing extracts only the requested local submatrix;
  /// large systems retain a sparse estimate without allocating a global dense
  /// matrix.
  bool estimateScaledSubmatrixCondition(
      const std::vector<uint64_t> &rows,
      const std::vector<uint64_t> &columns, ConditionEstimate &estimate,
      uint64_t denseLimit = 64) const;

  /// A borrowed numeric point, not a matching/ownership certificate. Arrays
  /// have size+1, nonZeros, nonZeros, size, size entries respectively and must
  /// remain alive/unchanged during the query. The external overload validates
  /// CSR and scales, then uses the SAME estimator as the ordinary solver.
  /// 中文：只借用当前数值点，不授予结构权威；外部视图验证CSR和尺度后，
  /// 共用原估计器，不修改求解器矩阵、回调、模型值或分解资格。
  struct ScaledJacobianView {
    uint64_t size, nonZeros;
    const sunindextype *rowPointers, *columnIndices;
    const realtype *values, *variableScale, *residualScale;
  };
  bool estimateScaledSubmatrixCondition(
      const ScaledJacobianView &, const std::vector<uint64_t> &rows,
      const std::vector<uint64_t> &columns, ConditionEstimate &estimate,
      uint64_t denseLimit = 64) const;

  const std::vector<double> &getVariableScale() const {
    return currentVariableScale;
  }

  const std::vector<double> &getResidualScale() const {
    return currentResidualScale;
  }

  double getVariableNominal(uint64_t scalarIndex) const {
    return scalarIndex < currentVariableScale.size() &&
                   currentVariableScale[scalarIndex] > 0
               ? 1.0 / currentVariableScale[scalarIndex]
               : 0;
  }

  N_Vector getVariablesVector() const { return variablesVector; }
  SUNMatrix getJacobianMatrix() const { return sparseMatrix; }
  int getLastSolveFlag() const { return lastSolveFlag; }
  uint64_t getLastNonlinearIterations() const {
    return lastNonlinearIterations;
  }

private:
  friend class ReconstructedResponseBatch;
  friend class MonolithicClosure;
  FactorizationStatus setupEvaluated();
  friend class ida::AlgebraicExecution;
  bool setFunctionNormTolerance(realtype tolerance);
  bool estimateScaledSubmatrixConditionImpl(
      const ScaledJacobianView &, const std::vector<uint64_t> &,
      const std::vector<uint64_t> &, ConditionEstimate &, uint64_t) const;
  friend class KINSOLInstance;
  bool estimateFlatCondition(const double *matrix,
      const std::vector<uint64_t> &rows, const std::vector<uint64_t> &columns,
      ConditionEstimate &estimate) const;
  // 中文：只有 facade 能把认证标量闭包的完整残差传给紧接着的 owner 健康检查；公开 solver API 和任意回调始终重新计算 F。
  // The facade alone can transport a complete residual from its certified
  // scalar closure into the immediate owner health check. The public solver
  // API and arbitrary callbacks always evaluate F afresh.
  FactorizationStatus factorizeWithResidual(
      realtype time, const std::vector<double> &residuals);
  FactorizationStatus factorizeImpl(
      realtype time, const std::vector<double> *residuals);
  void observeResidual(N_Vector residuals, int result);
  /// 中文：bridge 将用户 callback 状态归一化为 KINSOL 返回码，并记录 callback
  /// 是否真正失败，供 classifySolveFlag 区分数值重试与结构错误。
  /// English: The bridges normalize user callback status to KINSOL return
  /// codes and remember callback failure so classifySolveFlag can distinguish
  /// numerical retries from structural errors.
  static int residualBridge(N_Vector variables, N_Vector residuals,
                            void *userData);
  static int jacobianBridge(N_Vector variables, N_Vector residuals,
                            SUNMatrix jacobian, void *userData,
                            N_Vector temp1, N_Vector temp2);
  static void quietErrorHandler(int errorCode, const char *module,
                                const char *function, char *message,
                                void *userData);

  FactorizationStatus evaluateJacobian(realtype time);
  FactorizationStatus evaluateJacobianImpl(
      realtype time, const std::vector<double> *residuals);
  static SolveStatus classifySolveFlag(int flag, bool callbackFailed);

private:
  /// 中文：configuration 和 callbacks 是不可变描述；currentTime、solve flag
  /// 与 scaling 是每次试探/初始化更新的运行状态。
  /// English: Configuration and callbacks describe the immutable system;
  /// current time, solve flags, and scales are mutable trial/initialization
  /// state.
  Configuration configuration;
  ResidualCallback residualCallback;
  JacobianCallback jacobianCallback;
  realtype currentTime{0};
  bool initialized{false};
  bool callbackFailed{false};
  // 中文：C 回调只记录异常；离开 SUNDIALS 后交还拥有恢复责任的 C++ 调用者。
  // C callbacks capture exceptions; the C++ recovery owner receives them only
  // after control has returned from SUNDIALS.
  std::exception_ptr callbackException;
  bool explicitFactorizationValid{false};
  int lastSolveFlag{KIN_SUCCESS};
  uint64_t lastNonlinearIterations{0};
  mutable Statistics statistics;
  ResidualObservation lastResidualObservation;

#if SUNDIALS_VERSION_MAJOR >= 7
  SUNComm comm{0};
#endif
#if SUNDIALS_VERSION_MAJOR >= 6
  SUNContext context{nullptr};
#endif

  void *memory{nullptr};
  N_Vector variablesVector{nullptr};
  N_Vector variableScaleVector{nullptr};
  N_Vector residualScaleVector{nullptr};
  // 中文：scratch 容量属于实例；每次使用都重新求残差、复制完整右端项或重置解，不跨 trial 保留数值结果。
  //       同实例重入仍不受支持。
  // Scratch capacity is instance-local. Every use recomputes the residual,
  // copies the complete RHS, or resets the solution; no numerical result is
  // carried from one trial to another. Same-instance reentry remains unsupported.
  N_Vector factorResidualVector{nullptr};
  N_Vector linearRightHandSideVector{nullptr};
  N_Vector linearSolutionVector{nullptr};
  SUNMatrix sparseMatrix{nullptr};
  SUNLinearSolver linearSolver{nullptr};
  std::vector<double> currentVariableScale;
  std::vector<double> currentResidualScale;
  // 中文：稠密路径仅重用容量。稀疏估计每次重提 CSC，仅以精确模式
  // 复用排序，且仅在缩放后矩阵逐位相等时复用数值因子。
  // Dense scratch retains capacity only. No estimator changes denseLimit.
  // The sparse path rebuilds CSC and rechecks rank and condition on every call.
  struct ConditionFactors;
  mutable std::unique_ptr<ConditionFactors> sparseCondition;
  struct ConditionWorkspace {
    std::vector<int64_t> localColumns;
    std::vector<bool> localRows;
    std::vector<double> dense, lu, rhs, forward, solution;
    std::vector<uint64_t> permutation;
  };
  mutable ConditionWorkspace conditionWorkspace;
};

} // namespace marco::runtime::sundials::kinsol

#endif // SUNDIALS_ENABLE

#endif // MARCO_RUNTIME_SOLVERS_KINSOL_SPARSENONLINEARSYSTEM_H
