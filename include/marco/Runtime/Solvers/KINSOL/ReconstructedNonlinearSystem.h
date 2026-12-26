#ifndef MARCO_RUNTIME_KINSOL_RECONSTRUCTEDNONLINEARSYSTEM_H
#define MARCO_RUNTIME_KINSOL_RECONSTRUCTEDNONLINEARSYSTEM_H

#ifdef SUNDIALS_ENABLE
#include "marco/Runtime/Solvers/KINSOL/SparseNonlinearSystem.h"
#include <functional>
#include <memory>

namespace marco::runtime::sundials::kinsol {

/// 中文：只改变已认证局部闭包的数值表示，不选择M、状态或owner。
/// 原始CSR、直接定义DAG及保护坐标由IR/注册适配器提供并绑定同一epoch。
/// 全部数值保存在私有trial；此类没有模型setter，也无发布权。
/// A numerical representation of an already certified local closure, never
/// a matching/state/ownership analysis. The IR/registration adapter supplies
/// original CSR, direct-definition DAG and protected coordinates for one epoch.
/// Every value is trial-private; this class has no model setter or commit right.
class ReconstructedNonlinearSystem {
public:
  // 中文：直接定义的主元由上游证明为带符号的单位系数，不能从当前数值猜测。
  // English: The producer proves the signed unit pivot of each direct definition. A numerical sample cannot establish it.
  struct Definition {
    uint64_t row, column;
    double diagonal; // Proven coefficient of the original direct definition: +/-1.
  };
  struct Layout {
    uint64_t epoch{0}, size{0};
    std::vector<uint64_t> rowPointers, columnIndices;
    std::vector<uint64_t> feedbackRows, feedbackColumns;
    std::vector<Definition> definitions; // Original dependency order, not M order.
    std::vector<uint64_t> protectedRows, protectedColumns;
  };
  struct Trial {
    uint64_t epoch, generation, side;
    double time;
  };
  enum class Evaluation { Success, DomainFailure, CallbackFailure };
  enum class Failure {
    None, InvalidBinding, ResourceLimit, StaleTrial, DomainFailure,
    CallbackFailure, NumericalFailure, OriginalResidualFailure
  };
  struct Callbacks {
    // 中文：回调只可读本trial的外部输入，且仅写所给私有缓冲；输入变化
    // 必须新建trial。原F/J保留所有行和结构条目，不能仅返回反馈残差。
    // Callbacks read this trial's external inputs and write only supplied
    // private buffers. Changed inputs require a new trial. F/J retain every
    // original row/structural entry, not only the reduced residual.
    std::function<Evaluation(double, double *)> reconstruct;
    std::function<Evaluation(double, const double *, double *)> residual;
    std::function<Evaluation(double, const double *, double *)> jacobian;
  };
  // Additive input types: the legacy Layout/Callbacks remain byte-for-byte
  // unchanged. Block correspondence/order is supplied by a certified caller,
  // not inferred by this numerical kernel from names, sampled rank or M.
  // 中文：新增独立输入类型，旧布局不变；块对应／层序来自认证producer。
  struct ConditionBlock {
    std::vector<uint64_t> rows, columns;
  };
  struct HierarchicalLayout {
    Layout original;
    std::vector<ConditionBlock> blocks;
  };
  // Borrow only for the factory invocation. Ownership is acquired AFTER the
  // supplied accounting boundary, avoiding an unneeded deep temporary copy.
  // 中文：工厂调用内借用；先计费再持有，避免实参构造时先深复制布局。
  struct HierarchicalLayoutView {
    const Layout &original;
    const std::vector<ConditionBlock> &blocks;
  };
  struct HierarchicalCallbacks {
    Callbacks original;
    // Definition indices address original.definitions, not equation IDs.
    // Row callbacks write the requested original row/CSR positions only.
    // 中文：定义索引属于原DAG；子集回调只写请求的原行／CSR位置。
    std::function<Evaluation(double, double *, const std::vector<uint64_t> &)> definitions;
    std::function<Evaluation(double, const double *, const std::vector<uint64_t> &, double *)> residualRows;
    std::function<Evaluation(double, const double *, const std::vector<uint64_t> &, double *)> jacobianRows;
    std::function<bool(uint64_t, const SparseNonlinearSystem::ConditionEstimate &)> condition;
  };
  struct Configuration {
    SparseNonlinearSystem::Configuration solver;
    std::vector<double> nominals, originalResidualScale;
  };
  using Charge = std::function<bool(uint64_t, uint64_t)>;
  static std::unique_ptr<ReconstructedNonlinearSystem>
  create(const Layout &, const Configuration &, Callbacks, const Charge &,
         Failure &);
  static std::unique_ptr<ReconstructedNonlinearSystem>
  createHierarchical(const HierarchicalLayout &, const Configuration &,
                     HierarchicalCallbacks, const Charge &, Failure &);
  static std::unique_ptr<ReconstructedNonlinearSystem>
  createHierarchical(const HierarchicalLayoutView &, const Configuration &,
                     HierarchicalCallbacks, const Charge &, Failure &);
  ~ReconstructedNonlinearSystem();

  bool begin(const Trial &, const std::vector<double> &acceptedValues);
  /// Import an already completed private point for ORIGINAL R/J and response
  /// validation. This does not reconstruct or solve it again; no qualification
  /// is granted until inspect and qualifyRecovered both succeed.
  /// 中文：导入已完成私有点，仅复验原式/响应；不重复求解或提前授证。
  bool beginRecovered(const Trial &, const std::vector<double> &values);
  bool qualifyRecovered(const Trial &);
  SparseNonlinearSystem::SolveStatus solve();
  /// A pre/failed-trial health inspection cannot qualify a candidate or a
  /// Schur response. Only factorize() on a verified candidate can do that.
  /// 中文：预检／失败点检查不授予候选或响应资格，须与发布证书分开。
  bool inspect(const Trial &);
  bool factorize(const Trial &);
  /// The owning adapter has revalidated this trial's complete external input
  /// binding. Reuse only bit-identical private evaluations; still validate the
  /// original residual and rebuild the numerical factorization as needed.
  /// Legacy inspect/factorize remain explicit refresh operations.
  /// 中文：owner已重验完整外部输入租期；只复用逐位相同私有点求值，
  /// 原式和分解资格仍须验证，旧显式刷新入口不改变。
  bool factorizeCurrent(const Trial &);
  bool solveLinear(const Trial &, const std::vector<double> &originalRhs,
                   std::vector<double> &completeResponse);
  /// Apply the inspected ORIGINAL linear operator, including its certified
  /// definition DAG. This is a private numerical result, not a nonlinear
  /// candidate, Schur-response certificate or publication receipt. The caller
  /// must validate its source and complete result before using it as a solve.
  /// 中文：复用原算子与定义回代，不授予非线性候选／发布资格。
  bool applyInspectedLinear(const Trial &, const std::vector<double> &originalRhs,
                            std::vector<double> &completeResponse);
  using LinearAcceptance = std::function<bool(const std::vector<double> &)>;
  /// Reuse the existing bounded original-row correction with a consumer's
  /// stricter acceptance predicate. A bound monolithic solver can factor
  /// the original CSR directly. No new F/J evaluation or NLS is added.
  /// 中文：可对已验原矩阵直接分解，原接受者和有界缺陷校正仍保留。
  bool applyInspectedLinear(const Trial &, const std::vector<double> &originalRhs,
                            std::vector<double> &completeResponse,
                            const LinearAcceptance &);
  bool copyCandidate(const Trial &, std::vector<double> &) const;
  bool estimateFeedbackCondition(SparseNonlinearSystem::ConditionEstimate &) const;
  bool estimateChartCondition(const std::vector<uint64_t> &originalRows,
                             const std::vector<uint64_t> &originalColumns,
                             SparseNonlinearSystem::ConditionEstimate &) const;
  bool estimateReducedChartCondition(const std::vector<uint64_t> &originalRows,
                                    const std::vector<uint64_t> &originalColumns,
                                    SparseNonlinearSystem::ConditionEstimate &) const;
  bool estimateOriginalCondition(SparseNonlinearSystem::ConditionEstimate &) const;
  void invalidate();
  Failure getFailure() const { return failure; }
  // Diagnostic data, never a full-closure health certificate or a commit token.
  // 中文：原始敏感性数据与反馈健康分开，不赋予发布或完整闭包健康资格。
  const std::vector<double> *getOriginalJacobian(const Trial &t) const {
    return matches(t) && jacobianAvailable ? &jacobian : nullptr;
  }
  const Layout &getLayout() const { return layout; }
  uint64_t getLastNonlinearIterations() const {
    return lastNonlinearIterations;
  }
  uint64_t getImplicitNonlinearIterations() const;
  uint64_t getImplicitBlockCount() const;
  bool estimateImplicitCondition(uint64_t, SparseNonlinearSystem::ConditionEstimate &) const;

private:
  friend class ReconstructedResponseBatch;
  friend class MonolithicClosure;
  friend class ReconstructedChord;
  friend class FeedbackBlockAnchor;
  friend class ReconstructedConditionalStart;
  ReconstructedNonlinearSystem(const Layout &, const Configuration &, Callbacks);
  static std::unique_ptr<ReconstructedNonlinearSystem>
  createImpl(const Layout &, const Configuration &, Callbacks, const Charge &,
             Failure &, const HierarchicalLayoutView *, const HierarchicalCallbacks *);
  bool initializeImplicit(const HierarchicalLayoutView &, const HierarchicalCallbacks &,
                          const Charge &, Failure &);
  bool initialize(const HierarchicalLayoutView *,const Charge &,Failure &);
  bool prepareFeedbackPattern(const HierarchicalLayoutView *,const Charge &,Failure &);
  bool matches(const Trial &) const;
  bool beginImpl(const Trial &, const std::vector<double> &, bool recovered);
  bool inspectImpl(const Trial &, bool refresh);
  bool factorizeImpl(const Trial &, bool refresh);
  bool evaluate(N_Vector, bool withJacobian);
  bool reconstruct();
  bool composeJacobian();
  bool storeFeedbackDirection(uint64_t);
  bool storeFeedbackRow(uint64_t feedbackRow, uint64_t slot);
  bool composeDirections();
  bool composeDirectDefinition(uint64_t index);
  bool applyLinearFactors(const std::vector<double> &);
  bool refineLinearResponse(const std::vector<double> &,std::vector<double> &,
                            const LinearAcceptance &);
  bool linearDefect(const std::vector<double> &, const std::vector<double> &,
                    bool &);
  bool evaluateLinearDefect(const std::vector<double> &, const std::vector<double> &,
                            bool &, std::vector<double> &error) const;
  bool checkOriginalResidual();
  bool accept(Evaluation);
  bool recoverableFailure() const;
  SparseNonlinearSystem::ScaledJacobianView originalView() const;
  SparseNonlinearSystem::ScaledJacobianView feedbackHealthView() const;

  Layout layout;
  Configuration configuration;
  Callbacks callbacks;
  std::unique_ptr<SparseNonlinearSystem> feedback;
  Trial trial{};
  bool active{false}, qualified{false}, factorized{false}, jacobianAvailable{false};
  bool anchorScalingConfigured{false};
  Failure failure{Failure::None};
  std::vector<int64_t> feedbackRowIndex, feedbackColumnIndex;
  std::vector<double> values, residual, jacobian, reconstructionJacobian;
  // ABI padding: retain the old vector object, but never allocate a dense
  // feedback matrix. Values live in the source-path CSR below.
  // 中文：保留旧vector对象及后续inline成员偏移，不再分配密集反馈矩阵。
  std::vector<double> unusedDenseFeedback, feedbackBefore, linearPrivate, reducedRhs;
  std::vector<double> reducedSolution, completeResponse;
  std::vector<uint64_t> feedbackIndices;
  std::vector<uint64_t> originalIndices;
  std::vector<sunindextype> originalRowPointers, originalColumnIndices;
  std::vector<double> originalVariableScale, feedbackNominals;
  mutable std::vector<uint64_t> chartRows, chartColumns;
  // Kept last: old inline accessors retain their existing member offsets.
  // 中文：附加私有状态置于末尾，不改变旧inline访问器所用偏移。
  struct ImplicitState;
  std::unique_ptr<ImplicitState> implicit;
  uint64_t lastNonlinearIterations{0};
  // 中文：固定参考坐标与NLS停止范数分离；附加状态不移动旧inline偏移。
  // Fixed reference coordinates, separate from stopping norms. Append state
  // to preserve the member offsets used by legacy inline accessors.
  bool feedbackHealthScalingConfigured{false};
  std::vector<double> feedbackHealthVariableScale, feedbackHealthResidualScale;
  std::vector<double> feedbackOriginalVariableScale, feedbackOriginalResidualScale;
  std::vector<double> responseCandidate, responseDefect;
  uint64_t lastLinearCorrections{0};
  std::vector<sunindextype> feedbackPatternRows, feedbackPatternColumns;
  std::vector<double> rawFeedbackJacobian;
  // One column maximum per feedback coordinate, prepaid with the workspace.
  // 中文：平衡只需每列一个最大值；由工厂预付，不在trial内新分配。
  std::vector<long double> feedbackColumnMaxima;
  bool recoveredOnly{false};
  // Appended private evaluation lease; no new symbolic plan, solver or public
  // C layout. begin()/failure/explicit refresh revoke it. External input
  // changes require a new Trial under the existing Callbacks contract.
  // 中文：附加同trial求值回执，不改旧成员偏移；失效规则与原回调契约一致。
  bool evaluationCurrent{false}, evaluationJacobianCurrent{false};
  std::vector<double> evaluatedPoint;

  // 中文：工厂构造的 CSR 指令仅描述三角或分层布局，不携带数值和试探身份，并保留原访问器偏移。
  // Immutable, factory-owned CSR program for either a triangular layout or
  // a hierarchical one. No numeric data or active-trial identities survive.
  // The private append leaves all previous inline accessor offsets intact.
  std::vector<uint64_t> definitionPivots;
  std::vector<uint64_t> directionStarts, directionSteps;
  // 中文：预编译路径保存反馈槽映射，流式回退则复用该空间存放逐行游标。
  // For a program, map each CSR slot to the feedback row it consumes.
  // For the streaming fallback this storage holds one cursor per row.
  std::vector<uint64_t> feedbackSlots;
};
} // namespace marco::runtime::sundials::kinsol
#endif
#endif
