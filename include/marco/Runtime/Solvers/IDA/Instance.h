// 中文：IDA 实例把生成模型的登记映射到当前积分布局，并协调私有求解、事件和换基。
// English: The IDA instance maps model registrations to the active integration layout and coordinates private solves, events and basis changes.
#ifndef MARCO_RUNTIME_SOLVERS_IDA_INSTANCE_H
#define MARCO_RUNTIME_SOLVERS_IDA_INSTANCE_H

#ifdef SUNDIALS_ENABLE

#include "ida/ida.h"
#include "marco/Runtime/Solvers/KINSOL/ScalarBlockPlan.h"
#include "marco/Runtime/Solvers/IDA/C2KernelV1.h"
#include "marco/Runtime/Solvers/IDA/C2KernelV2.h"
#include "marco/Runtime/Solvers/IDA/C2KernelV3.h"
#include "marco/Runtime/Solvers/IDA/C2KernelV4.h"
#include "marco/Runtime/Solvers/IDA/StructuredKernelABI.h"
#include "marco/Runtime/Solvers/IDA/ModelEventsV1.h"
#include "marco/Runtime/Solvers/IDA/PreparationAccounting.h"
#include "marco/Runtime/Solvers/IDA/JacobianSeedsV1.h"
#include "marco/Runtime/Solvers/IDA/PublicationAffineV1.h"
#include "marco/Runtime/Solvers/SUNDIALS/DiscontinuityCoordinator.h"
#include "marco/Runtime/Solvers/SUNDIALS/BoundVariable.h"
#include "nvector/nvector_serial.h"
#include "sundials/sundials_config.h"
#include "sundials/sundials_types.h"
#include "sunlinsol/sunlinsol_klu.h"
#include "sunmatrix/sunmatrix_sparse.h"
#include <atomic>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace marco::runtime::sundials::ida {
class CallbackFrames;
class AlgebraicExecution;
class PublicationAffineExecution;
struct FixedTimeExecution;
namespace structured { struct Frame; }
enum class VariableKind { ALGEBRAIC, STATE };

// 中文：按当前时刻与方程下标求单行残差。
/// Signature of residual functions.
/// The 1st argument is the current time.
/// The 2nd argument is a pointer to the list of equation indices.
/// The result is the residual value.
using ResidualFunction = double (*)(double, const int64_t *);

/// Optional V1 whole-family callback. The compiler certifies a pure evaluation
/// of exactly the registered range, in its canonical row-major order. Every
/// call writes count fresh values; it must not retain the output pointer or
/// reuse numeric state from another call. Return 0, positive (recoverable), or
/// negative (fatal), as for an IDA residual callback.
// 中文：批量回调返回状态码并覆盖登记的整组行；不能发布只有部分行成功的结果。
// English: Batch callbacks return a status and cover the complete registered row group;
// partial success must not be published.
using BatchResidualFunctionV1 = int32_t (*)(double, double *, uint64_t);

/// 中文：可选 V1 批量前向 AD 使用当前 IDA 标量变量顺序，offset 绑定显式注册变量句柄，并为每个方程族行返回新值。
///       V1 保留零方向 baseline，以 P(v)-P(0) 计算 Jv；任何数值，包括零 baseline，都不能跨系统 Jacobian 回调保留。
/// Optional V1 batched forward-AD template. The direction uses the current
/// IDA scalar-variable ordering; offsets bind the explicitly registered
/// variable handles to that ordering. Return one fresh value per family row.
/// V1 retains the existing zero-direction baseline: J*v is P(v)-P(0).
/// Nothing, including a zero baseline, survives a system Jacobian callback.
using BatchJacobianFunctionV1 = int32_t (*)(double, double, const double *,
                                           const uint64_t *, double *, uint64_t);

/// V3 extends a registered V2 tangent with private, lazy primal preparation.
/// The final arrays have the registered number of scalar slots. A zero ready
/// byte means unprepared; publish it only after writing the corresponding value.
/// Only certified direction-independent pure operations may be shared. The
/// layout identity certifies identical expressions and input/iteration mappings
/// across participating families, not merely a hash. Pointers never escape.
/// Values, including nonfinite intermediates, retain the original semantics;
/// output validation is unchanged. All ready bytes start at zero for EVERY
/// system Jacobian, including failed trials and repeated calls at equal time.
// 中文：V3 工作区由实例持有，准备标志仅在一次系统 Jacobian 求值期间有效；布局相同不代表数值仍有效。
// English: The instance owns V3 workspace; preparation is valid only for one system Jacobian
// evaluation, and equal layout does not imply valid values.
using BatchPreparedTangentFunctionV3 = int32_t (*)(
    double, double, const double *, const uint64_t *, double *, uint64_t,
    double *, uint8_t *);

// 中文：雅可比回调按时刻、方程和变量下标、率权重及池中的种子编号返回单项偏导。
/// Signature of Jacobian functions.
/// The 1st argument is the current time.
/// The 2nd argument is a pointer to the list of equation indices.
/// The 3rd argument is a pointer to the list of variable indices.
/// The 4th argument is the 'alpha' value.
/// The 5th argument is the identifier of the memory pool owning the AD seeds.
/// The 6th argument is a pointer to the list of AD seed identifiers
/// The result is the Jacobian value.
using JacobianFunction = double (*)(double, const int64_t *, const uint64_t *,
                                    double, uint64_t, const uint64_t *);

// 中文：描述符绑定函数及各自动微分种子的元素数。
/// A descriptor of a Jacobian function is a pair of value consisting in:
///  - the function pointer
///  - the number of elements of each AD seed
using JacobianFunctionDescriptor =
    std::pair<JacobianFunction, std::vector<uint64_t>>;

// 中文：每个雅可比函数使用所属内存池中的种子缓冲区编号。
/// A map indicating the IDs of the buffers living inside the memory pool to
/// be used as AD seeds for each Jacobian function.
using JacobianSeedsMap = std::map<JacobianFunction, std::vector<uint64_t>>;

// 中文：线程工作块携带方程编号、左闭右开下标范围和求偏导所用的缓冲区映射。
/// A chunk of equations to be processed by a thread while computing the
/// residual values or partial derivatives.
/// A chunk is composed of:
///   - the identifier (position) of the equation.
///   - the begin indices (included)
///   - the end indices (excluded)
///   - the map indicating the buffer IDs to be used when computing the
///     partial derivatives
using ThreadEquationsChunk = std::tuple<Equation, std::vector<int64_t>,
                                        std::vector<int64_t>, JacobianSeedsMap>;

enum class EquationsParallelIterationKind { Residuals, Jacobian };

/// 中文：以下 descriptors 是编译期 compact execution 证书的 runtime 镜像；
/// 它们引用已有 variable/equation handles，不复制原数组或重新执行 Matching。
/// English: The descriptors below mirror the compile-time compact execution
/// certificate at runtime. They reference existing variable/equation handles
/// without copying arrays or rerunning Matching.
struct ConstraintComponentDescriptor {
  uint64_t componentId;
  uint64_t positionScalars;
  uint64_t residualPositionScalars;
  uint64_t tangentScalars;
  uint64_t residualTangentScalars;
  uint64_t highestScalars;
  uint64_t residualHighestScalars;
  uint64_t supportScalars;
  uint64_t residualSupportScalars;
};

struct ConstraintEquationDescriptor {
  uint64_t componentId;
  Equation equation;
  std::string role;
  uint64_t order;
  std::string matchedVariableName;
};

struct ConstraintVariableDescriptor {
  uint64_t componentId;
  Variable variable;
  std::string role;
  std::string name;
};

/// 中文：execution descriptors 指向实际 outer/local runtime owner；它们与
/// 上面的数学 provenance 分离，因此多个 semantic components 可合并到同一
/// solver group。
/// English: Execution descriptors identify actual outer/local runtime owners.
/// They are separate from semantic provenance, so multiple semantic components
/// may be merged into one solver group.
struct ConstraintVariableExecutionDescriptor {
  uint64_t executionGroupId;
  Variable variable;
  std::string owner;
};

struct ConstraintEquationExecutionDescriptor {
  uint64_t executionGroupId;
  Equation equation;
  std::string owner;
};

struct SolverExecutionGroupDescriptor {
  uint64_t groupId;
  std::string kind;
  std::string mode;
  uint64_t topologicalOrder;
  uint64_t outerEquationScalars;
  uint64_t outerVariableScalars;
  uint64_t localEquationScalars;
  uint64_t localVariableScalars;
  std::set<uint64_t> semanticComponentIds;
  std::set<uint64_t> dependencies;
};

/// 中文：state-set descriptors 描述单 component 的候选基；epoch descriptors
/// 则把一个或多个 component 候选组合成可原子切换的执行域。
/// English: State-set descriptors describe candidate bases for one component;
/// epoch descriptors combine one or more component candidates into an
/// atomically switchable execution domain.
struct ConstraintStateSetDescriptor {
  uint64_t componentId;
  uint64_t stateSetId;
  bool active;
  std::string canonicalKey;
};

struct ConstraintStateSetVariableDescriptor {
  uint64_t componentId;
  uint64_t stateSetId;
  Variable variable;
  std::string owner;
  std::string name;
};

struct ConstraintStateSetEquationDescriptor {
  uint64_t componentId;
  uint64_t stateSetId;
  Equation equation;
  std::string owner;
  std::string role;
  uint64_t order;
  std::string matchedVariableName;
};

struct ConstraintExecutionEpochDescriptor {
  uint64_t domainId;
  uint64_t epochId;
  bool active;
  std::string canonicalKey;
  uint64_t preferDummyScalars;
  uint64_t defaultDummyScalars;
  uint64_t avoidDummyScalars;
  std::set<uint64_t> transitions;
};

struct ConstraintExecutionEpochGroupDescriptor {
  uint64_t domainId;
  uint64_t epochId;
  SolverExecutionGroupDescriptor group;
};

struct ConstraintExecutionEpochVariableDescriptor {
  uint64_t domainId;
  uint64_t epochId;
  uint64_t executionGroupId;
  Variable variable;
  std::string owner;
  std::string name;
};

struct ConstraintExecutionEpochEquationDescriptor {
  uint64_t domainId;
  uint64_t epochId;
  uint64_t executionGroupId;
  Equation equation;
  std::string owner;
  std::string role;
  uint64_t order;
  std::string matchedVariableName;
};

struct ConstraintExecutionEpochCandidate {
  uint64_t epochId;
  uint64_t preferDummyScalars;
  uint64_t defaultDummyScalars;
  uint64_t avoidDummyScalars;
  double condition;
  bool safe;
};

struct ConstraintConditionEstimate {
  uint64_t rank{0};
  double minimumPivot{0};
  double maximumPivot{0};
  double reciprocalCondition{0};
  double oneNormCondition{0};
  bool rankDeficient{false};
  bool scaled{false};
  bool sparseEstimator{false};
};

/// 中文：chart 与 local closure 的联合健康证书决定接受、请求预认证切换或
/// fail-stop；单一未经缩放的 condition 不得独立触发切换。
/// English: The joint chart/local-closure health certificate decides whether
/// to accept, request a pre-certified switch, or fail-stop; an unscaled
/// condition estimate alone must not drive switching.
enum class ConstraintBasisHealthAction {
  Accept,
  RequestSwitch,
  Unsafe
};

struct ConstraintBasisHealthCertificate {
  ConstraintConditionEstimate chart;
  ConstraintConditionEstimate localClosure;
  double responseAmplification{0};
  bool responseAvailable{false};
};

// 中文：只供经原M／直接定义DAG验证的V2表示。原辅助敏感性不伪装成
// 反馈健康；旧V1证书及其完整闭包字段保持原义。
// V2 representation certificate, used only after actual-M/direct-DAG binding.
// Original auxiliary sensitivity is distinct from feedback health. Old V1
// certificates and their full-closure fields retain their meaning.
struct ConstraintReconstructionHealthCertificate {
  ConstraintConditionEstimate originalChart, composedChart, feedback;
  ConstraintConditionEstimate originalSensitivity;
  bool originalSensitivityAvailable{false};
  double feedbackResponseAmplification{0}, originalResponseAmplification{0};
  bool responseAvailable{false};
};

ConstraintConditionEstimate
estimateConstraintCondition(const std::vector<double> &matrix, uint64_t size);

bool requiresDynamicStateSelection(
    const ConstraintConditionEstimate &estimate, bool failedLocalTrial);

bool shouldRequestConstraintStateSetSwitch(
    const ConstraintConditionEstimate &estimate, bool failedLocalTrial);

ConstraintBasisHealthAction classifyConstraintBasisHealth(
    const ConstraintBasisHealthCertificate &certificate,
    bool failedLocalTrial);
ConstraintBasisHealthAction classifyConstraintReconstructionHealth(
    const ConstraintReconstructionHealthCertificate &, bool failedLocalTrial,
    bool hasCoordinateChart);

/// 中文：IDAReInit 后只通过公开 API 以 order 1 重建历史，并受控恢复步长与阶数。
/// English: After IDAReInit, rebuild history through public APIs at order one
/// and recover step size and order under explicit limits.
struct IDARestartRecoveryState {
  bool active{false};
  uint64_t acceptedSteps{0};
  double initialStep{0};
  double targetStep{0};
  double currentStepLimit{0};
  int currentMaximumOrder{1};
  int targetMaximumOrder{5};
};

IDARestartRecoveryState createIDARestartRecoveryState(
    double acceptedStep, double outputStep, double configuredInitialStep,
    double configuredMinimumStep, double configuredMaximumStep);

bool advanceIDARestartRecoveryState(IDARestartRecoveryState &state);

bool isSafeConstraintStateSetCandidate(bool localSolveSucceeded,
                                       double maximumCondition,
                                       double maximumConstraintResidual,
                                       double maximumOuterStateJump);

struct ConstraintResidualRoleCounts {
  uint64_t position{0};
  uint64_t tangent{0};
  uint64_t highest{0};
  uint64_t support{0};
};

bool hasCompleteConstraintResidualCertificate(
    const ConstraintResidualRoleCounts &expected,
    const ConstraintResidualRoleCounts &observed);

enum class ConstraintSwitchScopeKind {
  SemanticComponent,
  ExecutionDomain,
};

/// 中文：切换 scope 可以是单一语义 component 或预认证 execution domain；
/// runtime 只能在编译期登记的 epoch 图中移动。
/// English: A switch scope may cover one semantic component or a certified
/// execution domain; runtime transitions are restricted to the compiled epoch
/// graph.
struct ConstraintSwitchScope {
  ConstraintSwitchScopeKind kind{ConstraintSwitchScopeKind::SemanticComponent};
  uint64_t id{0};

  bool operator==(const ConstraintSwitchScope &other) const {
    return kind == other.kind && id == other.id;
  }

  bool operator!=(const ConstraintSwitchScope &other) const {
    return !(*this == other);
  }
};

struct ConstraintSwitchHealthSample {
  ConstraintSwitchScope scope;
  double condition{0};
};

std::optional<double> getMaximumConstraintSwitchScopeCondition(
    const std::vector<ConstraintSwitchHealthSample> &samples,
    ConstraintSwitchScope scope);

std::optional<uint64_t> selectConstraintExecutionEpoch(
    const std::vector<ConstraintExecutionEpochCandidate> &candidates);

bool shouldSuppressIDAError(int errorCode, bool pendingBasisSwitch,
                            bool expectedConstraintFailure);

bool composeExecutionGroupDerivative(
    double directDerivative,
    const std::vector<double> &crossDerivatives,
    const std::vector<double> &dependencyResponses, double &result);

/// 中文：IDA 实例统一管理 outer integration、component-local sparse closure、
/// accepted checkpoint 以及事件/状态基共享的 discontinuity transaction。
/// English: An IDA instance coordinates outer integration, component-local
/// sparse closures, accepted checkpoints, and discontinuity transactions
/// shared by model events and state-basis switches.
/// Whole-family callbacks and opaque equations retain caller TLS. Eligible
/// disjoint range kernels may use the instance pool. The solver instance is
/// still neither concurrently callable nor reentrant.
class IDAInstance {
  friend struct BoundRegistration;
  friend class IntegrationKrylov;
  friend class AugmentedLinearSolver;
  friend class CallbackFrames;
  friend class DeviceExecutionBackend;
  class DirectTraversal;
public:
  IDAInstance();

  ~IDAInstance();
  void reserveStructuredFrame(int64_t elements);
  void bindFrameCallbacks(uint64_t, const void *const *);

  int32_t registerJacobianSeedsV1(Equation equation, Variable variable,
                                 const MarcoIDAJacobianSeedsV1 &descriptor);
  int32_t bindJacobianSeedsV1(Equation, Variable, const void *,
      MarcoIDASeededJacobianV1, MarcoIDAIndexedJacobianV1);
  // 中文：索引求值只写调用者的私有临时区，不发表、不更新事件、不缓存数值。
  /// Indexed evaluation writes only caller-private scratch. No publication,
  /// event update or cached numeric value belongs to this registry.
  int32_t evaluateJacobianSeedsV1(Equation equation, Variable variable,
      double time, uint64_t count, const int64_t *equationIndices,
      uint64_t equationIndexCount, const uint64_t *variableIndices,
      uint64_t variableIndexCount, const double *valueWeights,
      const double *rateWeights, uint64_t weightCount, uint64_t pool,
      const uint64_t *seeds, uint64_t seedCount, double *output,
      uint64_t outputCount) const;

  void setStartTime(double time);
  void setEndTime(double time);
  void setTimeStep(double time);
  void setSuppressAlgebraicErrorTest(bool suppress);
  void setModelEventsV1(const ModelEventsV1 *description);
  bool modelEventTruthV1(uint64_t family, uint64_t coordinate, bool initialValue);

  /// 中文：以下注册函数只装配编译期证书，不执行运行时 Matching。initialize()
  /// 会在分配 IDA 向量前统一校验 handles、owners、维数和活动状态集。
  /// English: These registration methods only assemble compile-time
  /// certificates; they do not run Matching. initialize() validates handles,
  /// owners, dimensions, and active state sets before allocating IDA vectors.
  void registerConstraintComponent(uint64_t componentId);
  void registerConstraintComponentRoleOwnership(uint64_t componentId,
                                                const char *role,
                                                uint64_t ownedScalars,
                                                uint64_t residualScalars);
  void registerConstraintEquation(uint64_t componentId, Equation equation,
                                  const char *role, uint64_t order,
                                  const char *matchedVariableName);
  void registerConstraintVariable(uint64_t componentId, Variable variable,
                                  const char *role, const char *name);
  void registerSolverExecutionGroup(uint64_t groupId, const char *kind,
                                    const char *mode,
                                    uint64_t topologicalOrder);
  void registerSolverExecutionGroupCertificate(
      uint64_t groupId, uint64_t outerEquationScalars,
      uint64_t outerVariableScalars, uint64_t localEquationScalars,
      uint64_t localVariableScalars);
  void registerSolverExecutionGroupMember(uint64_t groupId,
                                          uint64_t componentId);
  void registerSolverExecutionGroupDependency(uint64_t groupId,
                                              uint64_t dependencyGroupId);
  void enableConstraintComponentExecution(uint64_t executionGroupId);
  void registerConstraintVariableExecution(uint64_t executionGroupId,
                                           Variable variable,
                                           const char *owner);
  void registerConstraintEquationExecution(uint64_t executionGroupId,
                                           Equation equation,
                                           const char *owner);
  void registerConstraintStateSet(uint64_t componentId, uint64_t stateSetId,
                                  bool active, const char *canonicalKey);
  void registerConstraintStateSetVariable(uint64_t componentId,
                                          uint64_t stateSetId,
                                          Variable variable,
                                          const char *owner,
                                          const char *name);
  void registerConstraintStateSetEquation(uint64_t componentId,
                                          uint64_t stateSetId,
                                          Equation equation,
                                          const char *owner,
                                          const char *role, uint64_t order,
                                          const char *matchedVariableName);
  void registerConstraintExecutionEpoch(
      uint64_t domainId, uint64_t epochId, bool active,
      const char *canonicalKey, uint64_t preferDummyScalars,
      uint64_t defaultDummyScalars, uint64_t avoidDummyScalars);
  void registerConstraintExecutionEpochTransition(uint64_t domainId,
                                                  uint64_t fromEpochId,
                                                  uint64_t toEpochId);
  void registerConstraintExecutionEpochGroup(
      uint64_t domainId, uint64_t epochId, uint64_t executionGroupId,
      const char *kind, const char *mode, uint64_t topologicalOrder,
      uint64_t outerEquationScalars, uint64_t outerVariableScalars,
      uint64_t localEquationScalars, uint64_t localVariableScalars);
  void registerConstraintExecutionEpochGroupCertificate(
      uint64_t domainId, uint64_t epochId, uint64_t executionGroupId,
      uint64_t outerEquationScalars, uint64_t outerVariableScalars,
      uint64_t localEquationScalars, uint64_t localVariableScalars);
  void registerConstraintExecutionEpochGroupMember(
      uint64_t domainId, uint64_t epochId, uint64_t executionGroupId,
      uint64_t componentId);
  void registerConstraintExecutionEpochGroupDependency(
      uint64_t domainId, uint64_t epochId, uint64_t executionGroupId,
      uint64_t dependencyGroupId);
  void registerConstraintExecutionEpochVariable(
      uint64_t domainId, uint64_t epochId, uint64_t executionGroupId,
      Variable variable, const char *owner, const char *name);
  void registerConstraintExecutionEpochEquation(
      uint64_t domainId, uint64_t epochId, uint64_t executionGroupId,
      Equation equation, const char *owner);
  void registerConstraintExecutionEpochEquationMetadata(
      uint64_t domainId, uint64_t epochId, Equation equation,
      const char *role, uint64_t order, const char *matchedVariableName);

  /// 中文：variable/equation handles 是扁平求解向量与原数组 getter/setter
  /// 之间的桥梁；一个 handle 始终对应一个已认证 compact block。
  /// English: Variable/equation handles bridge flattened solver vectors and
  /// original-array getters/setters. Each handle represents one certified
  /// compact block.
  Variable addAlgebraicVariable(uint64_t rank, const uint64_t *dimensions,
                                VariableGetter getterFunction,
                                VariableSetter setterFunction,
                                const char *name);

  Variable addStateVariable(uint64_t rank, const uint64_t *dimensions,
                            VariableGetter stateGetterFunction,
                            VariableSetter stateSetterFunction,
                            VariableGetter derivativeGetterFunction,
                            VariableSetter derivativeSetterFunction,
                            const char *name);

  bool setVariableNominal(Variable variable,
                          VariableGetter nominalGetterFunction);

  // 中文：登记由 IDA 负责求解的方程信息。
  /// Add the information about an equation that is handled by IDA.
  Equation addEquation(const int64_t *ranges, uint64_t rank,
                       const char *stringRepresentation);

  void addVariableAccess(Equation equation, Variable variableIndex,
                         AccessFunction accessFunction);

  void addVariableRangeAccess(Equation equation, Variable variable,
                              const int64_t *ranges, uint64_t rank);

  // 中文：为原方程绑定残差回调。
  /// Add the function pointer that computes the residual value of an
  /// equation.
  void setResidualFunction(Equation equationIndex,
                           ResidualFunction residualFunction);

  /// 中文：整族在调用线程执行，按族核验布局与覆盖；仍需标量入口。
  ///       重复或无效注册在 initialize() 分配前失败。
  /// Optional whole-family batch on the calling thread. The scalar callback
  /// remains mandatory. Validate layout and coverage independently per family.
  /// Invalid or duplicate registrations fail initialize(), before allocation.
  bool setBatchResidualFunctionV1(Equation equation, uint64_t count,
                                   BatchResidualFunctionV1 function);

  bool setBatchJacobianFunctionV1(Equation equation, uint64_t count,
                                  BatchJacobianFunctionV1 function,
                                  uint64_t numVariables,
                                  const uint64_t *variables);

  /// 中文：V2 直接返回齐次 tangent F_y·v+alpha·F_yp·v，结果不再携带与 seed 无关的 baseline。
  /// V2 supplies the homogeneous tangent F_y*v + alpha*F_yp*v itself.
  /// Unlike V1 there is no seed-independent baseline in its result.
  bool setBatchTangentFunctionV2(Equation equation, uint64_t count,
                                BatchJacobianFunctionV1 function,
                                uint64_t numVariables,
                                const uint64_t *variables);

  bool setBatchPreparedTangentV3(Equation equation, uint64_t count,
                               BatchPreparedTangentFunctionV3 function,
                               const void *layoutIdentity, uint64_t slots);

  /// 中文：按注册的扁平行/变量顺序提供认证计算 support：已证明结构零返回 0，可能非零返回 1。
  /// Certified computation support in registered flat row/variable order.
  /// Returns 0 for a proven structural zero, 1 for a possible nonzero.
  using JacobianSupportFunctionV1 = int32_t (*)(uint64_t, uint64_t);
  bool setBatchJacobianSupportV1(Equation equation, Variable variable,
                                JacobianSupportFunctionV1 function,
                                uint64_t queryWork);

  bool setScalarPolynomialV1(Equation equation, Variable matched,
      uint64_t numVariables, const uint64_t *variables, uint64_t numTerms,
      const uint64_t *linear, const uint64_t *squared);

  /// 中文：可选唯一标量解由编译器现有显式化规则隔离，要求相同多项式证明与实际配对。
  /// Optional unique scalar solution, isolated by the compiler's existing
  /// explicitation rules. Requires the same polynomial proof and pairing.
  bool setScalarExplicitV1(Equation equation, Variable matched,
                           ResidualFunction function);

  // 中文：登记计算指定方程偏导的函数。
  /// Add the function pointer that computes a partial derivative of an
  /// equation.
  void addJacobianFunction(Equation equationIndex, Variable variableIndex,
                           JacobianFunction jacobianFunction,
                           uint64_t numOfSeeds, uint64_t *seedSizes);

  // 中文：分配后、首次推进前建立求解对象与选项，无效登记可能导致初始化失败。
  /// Instantiate and initialize all the classes needed by IDA in order to
  /// solve the given system of equations. It also sets optional simulation
  /// parameters for IDA. It must be called before the first usage of
  /// idaStep() and after a call to idaAllocData(). It may fail in case of
  /// malformed model.
  bool initialize();

  // 中文：通过返回值报告一致初值求解是否成功。
  /// Invoke IDA to perform the computation of the initial values of the
  /// variables. Returns true if the computation was successful, false
  /// otherwise.
  bool calcIC();

  // 中文：请求下一输出时刻。指定间隔时按等距网格输出，否则逐步输出。
  /// Invoke IDA to perform one step of the computation. If a time step is
  /// given, the output will show the variables in an equidistant time grid
  /// based on the step time parameter. Otherwise, the output will show the
  /// variables at every step of the computation. Returns true if the
  /// computation was successful, false otherwise.
  bool step();

  // 中文：最近一次推进到达的时刻。
  /// Returns the time reached by the solver after the last step.
  realtype getCurrentTime() const;

  // 中文：输出本系统的求解统计。
  /// Prints statistics regarding the computation of the system.
  void printStatistics() const;

  /// IDAResFn user-defined residual function, passed to IDA through
  /// IDAInit. It contains how to compute the Residual Function of the
  /// system, starting from the provided UserData struct, iterating through
  /// every equation.
  /// 中文：这两个 SUNDIALS callbacks 先刷新 component-local closures，再计算
  /// outer residual 或带 Schur 修正的 Jacobian；普通模型直接走原有路径。
  /// English: These SUNDIALS callbacks refresh component-local closures before
  /// computing outer residuals or Schur-corrected Jacobians. Ordinary models
  /// retain the original path.
  static int residualFunction(realtype time, N_Vector variables,
                              N_Vector derivatives, N_Vector residuals,
                              void *userData);

  // 中文：经 IDASetJacFn 绑定的雅可比回调。
  /// IDALsJacFn user-defined Jacobian approximation function, passed to
  /// IDA through IDASetJacFn. It contains how to compute the Jacobian
  /// Matrix of the system, starting from the provided UserData struct,
  /// iterating through every equation and variable. The matrix is
  /// represented in CSR format.
  static int jacobianMatrix(realtype time, realtype alpha, N_Vector variables,
                            N_Vector derivatives, N_Vector residuals,
                            SUNMatrix jacobianMatrix, void *userData,
                            N_Vector tempv1, N_Vector tempv2, N_Vector tempv3);

private:
  friend class PublicationAffineExecution;
  AlgebraicExecution *getAlgebraicExecution() const;
  bool fixedTimeTrialActive() const;
  bool hasFixedStatePointContract() const;
  bool bindOutputStep(realtype left, realtype right);
  bool observeInterior(realtype time);
  bool canDeferLocalRecovery(realtype time) const;
  bool prepareDirectedOutput(realtype time);
  bool makePublishedPointConsistent(realtype time);
  // 中文：发表、事件初猜与率输出共享点布局，但各自承担不同的原行核验责任。
  // English: Publication, event guesses and rate output share a point layout but have distinct row validation obligations.
  enum class FixedPointPurpose { Publication, EventInitialGuess, StableRateOutput };
  bool prepareFixedStatePoint(realtype time, FixedPointPurpose purpose);
  enum class JacobianPurpose { Integration, FixedStatePoint };
  static int assembleJacobian(JacobianPurpose purpose, realtype time,
      realtype alpha, N_Vector variables, N_Vector derivatives,
      N_Vector residuals, SUNMatrix matrix, void *userData);
  int evaluatePointJacobianEntry(Equation equation, const JacobianColumn &column,
      const int64_t *equationIndices, realtype time,
      const uint64_t *seeds, uint64_t seedCount, double &result) const;
  bool validateJacobianSeedRegistrations();
  bool chargeBatchAnalysis(uint64_t work, uint64_t storage = 0);
  bool chargeRequiredPreparation(uint64_t work, uint64_t storage = 0);
  bool chargeRequiredControl(uint64_t work, uint64_t storage = 0);
  template <class Descriptor> int32_t registerPublication(const Descriptor &);
public:
  int32_t registerPublicationAffineV1(const MarcoIDAPublicationAffineV1 &);
  int32_t registerPublicationAffineV2(const MarcoIDAPublicationAffineV2 &);
  int32_t registerPublicationAffineV3(const MarcoIDAPublicationAffineV3 &);
  int32_t bindPublicationPartials(uint32_t, uint32_t, uint64_t,
                                  const MarcoIDAPublicationPartialV1 *);
  int32_t registerPublicationInput(uint64_t,uint64_t,MarcoIDAPublicationAccess,MarcoIDAPublicationInputValue);
  bool registerC2KernelV1(const MarcoC2KernelV1 &descriptor);
  int32_t setConstraintEquationMatchingV1(uint64_t domain, uint64_t epoch,
      uint64_t group, Equation equation, Variable variable,
      MarcoC2CoordinateMapV2 matching);
  int32_t setConstraintEquationMatchingV2(uint64_t domain, uint64_t epoch,
      uint64_t group, Equation equation, Variable variable,
      MarcoC2CoordinateMapV2 matching, uint32_t protectedRow);
  int32_t registerC2KernelV2(const MarcoC2KernelV2 &descriptor);
  int32_t registerC2KernelV3(const MarcoC2KernelV3 &descriptor);
  int32_t registerC2KernelV4(const MarcoC2KernelV4 &descriptor);
  int32_t registerStructuredKernel(uint64_t domain,uint64_t epoch,uint64_t group,
      uint64_t count,const uint64_t *bindings,MarcoRangeKernelFn residual,
      MarcoRangeKernelFn recover);
  int32_t registerC2StableBlock(uint64_t domain, uint64_t epoch, uint64_t group,
      uint64_t rowCount, const uint64_t *rows, uint64_t entryBytes,
      uint64_t partialCount, const MarcoC2StablePartialV1 *partials);
  int32_t registerC2FixedExterior(uint64_t domain,uint64_t epoch,uint64_t group,
      uint64_t rowBytes,uint64_t count,const MarcoC2FixedExteriorRowV1 *);
  int32_t registerC2RowTransport(uint64_t domain, uint64_t epoch, uint64_t group,
      Equation equation, Variable representative, Equation outerEquation,
      MarcoC2CoordinateMapV2 map, uint64_t count);
private:
  int32_t registerC2Reconstruction(const MarcoC2KernelV2 &descriptor,
                                   bool partialDefinitions,
                                   const MarcoC2KernelV4 *hierarchical=nullptr);
  struct C2KernelRegistration;
  struct C2ReconstructionRegistration;
  // 中文：保留实际配对回调，布局重建时按原行坐标重新绑定，不能只凭变量句柄推断目标。
  // English: Retain the actual matching callback. Rebind by row coordinate on layout changes instead of inferring a target from its handle.
  struct C2EquationMatching {
    Variable variable;
    MarcoC2CoordinateMapV2 mapping;
    std::optional<bool> protectedRow;
  };
  int32_t storeConstraintEquationMatching(uint64_t domain,uint64_t epoch,
      uint64_t group,Equation equation,Variable variable,
      MarcoC2CoordinateMapV2 matching,std::optional<bool> protectedRow);
  std::map<std::tuple<uint64_t, uint64_t, uint64_t, Equation>, C2EquationMatching>
      c2EquationMatching;
  std::map<std::tuple<uint64_t, uint64_t, uint64_t>,
           std::unique_ptr<C2ReconstructionRegistration>> c2Reconstructions;
  std::map<std::tuple<uint64_t, uint64_t, uint64_t>,
           std::unique_ptr<C2KernelRegistration>> c2Kernels;
  uint64_t c2KernelRows{0};
  bool prepareBatchJacobianPlans();
  int evaluateBatchJacobian(Equation equation, double time, double alpha);

  [[nodiscard]] uint64_t getNumOfArrayVariables() const;

  [[nodiscard]] uint64_t getNumOfScalarVariables() const;

  [[nodiscard]] VariableKind getVariableKind(Variable variable) const;

  [[nodiscard]] uint64_t getVariableFlatSize(Variable variable) const;

  [[nodiscard]] uint64_t getNumOfVectorizedEquations() const;

  [[nodiscard]] uint64_t getNumOfScalarEquations() const;

  [[nodiscard]] uint64_t getEquationRank(Equation equation) const;

  [[nodiscard]] uint64_t getEquationFlatSize(Equation equation) const;
  [[nodiscard]] uint64_t getDeclaredEquationFlatSize(Equation equation) const;

  [[nodiscard]] uint64_t getVariableRank(Variable variable) const;

  void
  iterateAccessedArrayVariables(Equation equation,
                                std::function<void(Variable)> callback) const;

  std::vector<JacobianColumn>
  computeJacobianColumns(Equation eq, const int64_t *equationIndices) const;

  std::vector<JacobianColumn>
  computeAccessedJacobianColumns(Equation eq, const int64_t *equationIndices,
                                 bool includeLocalVariables) const;

  bool prepareStreamedColors();

  void rebuildJacobianMatrixStorage();

  bool prepareDirectFamilies();
  bool prepareStructuredFrame();
  uint64_t frameElements = 0;
  std::shared_ptr<structured::Frame> structuredFrame;
  std::shared_ptr<CallbackFrames> callbackFrames;

  void copyVariablesFromMARCO(N_Vector algebraicAndStateVariablesVector,
                              N_Vector derivativeVariablesVector);

  void copyVariablesIntoMARCO(N_Vector algebraicAndStateVariablesVector,
                              N_Vector derivativeVariablesVector);

  using DirectSeeds = std::map<Variable, std::vector<uint64_t>>;
  struct DirectFamily {
    Equation equation;
    uint64_t rows;
    std::vector<int64_t> begin, end;
    DirectSeeds seeds;
  };
  using DirectVisitor = std::function<void(Equation, const std::vector<int64_t> &,
                                           const DirectSeeds &, bool)>;
  void visitDirectFamilies(EquationsParallelIterationKind kind,
                           bool combined, double time, double alpha,
                           double *output, const int &failure, const DirectVisitor &visit);

  void getVariableBeginIndices(Variable variable,
                               std::vector<uint64_t> &indices) const;

  void getVariableEndIndices(Variable variable,
                             std::vector<uint64_t> &indices) const;

  void getEquationBeginIndices(Equation equation,
                               std::vector<int64_t> &indices) const;

  void getEquationEndIndices(Equation equation,
                             std::vector<int64_t> &indices) const;

  /// 中文：constraint runtime 子系统分为证书验证、local solve/Schur、accepted
  /// checkpoint 和 basis-switch transaction；这些 helper 不改变公开 ABI。
  /// English: The constraint runtime subsystem is divided into certificate
  /// validation, local solve/Schur, accepted checkpoints, and the basis-switch
  /// transaction. These helpers do not alter the public ABI.
  bool recordConstraintProbeSample(const char *sampleKind, realtype time,
                                   N_Vector variables,
                                   N_Vector derivatives);
  void printConstraintProbeSummary() const;
  void printConstraintExecutionStatistics(const char *prefix) const;

  struct ConstraintComponentExecutionRuntime;
  struct AcceptedConstraintCheckpoint;
  struct C2ReconstructionExecution;
  struct C2ReconstructionSourceScope;
  struct ConstraintPreparationSnapshot;
  bool validateConstraintStateSetRegistrations();
  bool isStaticSupportClosure(
      const SolverExecutionGroupDescriptor &group,
      const ConstraintComponentExecutionRuntime &execution) const;
  bool prepareConstraintComponentExecutions();
  bool buildConstraintComponentExecutions();
  bool prepareC2Reconstruction(ConstraintComponentExecutionRuntime &,
      const std::tuple<uint64_t,uint64_t,uint64_t> &);
  bool finalizeC2ReconstructionInputs(ConstraintComponentExecutionRuntime &);
  struct C2StableResponseAssembly;
  bool stableBlockResponses(ConstraintComponentExecutionRuntime &, realtype,
                            bool ratePass, C2StableResponseAssembly &);
  bool bindC2RowTransports(ConstraintComponentExecutionRuntime &,
      const std::tuple<uint64_t,uint64_t,uint64_t> &);
  int32_t orderTransportedDefinitions(C2ReconstructionExecution &);
  bool validateTransportedSourceRows(realtype time);
  bool hasC2ReconstructionSourceGroup(const std::tuple<uint64_t,uint64_t,uint64_t> &) const;
  int32_t readC2ReconstructionSourceScope(const std::tuple<uint64_t,uint64_t,uint64_t> &,
      C2ReconstructionSourceScope &);
  int solveC2Reconstruction(ConstraintComponentExecutionRuntime &, realtype time);
  int verifyDenseReconstruction(ConstraintComponentExecutionRuntime &, realtype time);
  int32_t prepareC2FixedExterior(ConstraintComponentExecutionRuntime &,C2ReconstructionExecution &,
      const std::function<std::optional<uint64_t>(uint64_t)> &matchedColumn);
  int evaluateC2DirectedRows(ConstraintComponentExecutionRuntime &,realtype);
  int solveC2AffineRows(ConstraintComponentExecutionRuntime &);
  bool checkC2FixedExterior(C2ReconstructionExecution &);
  int prepareC2ConditionalStart(ConstraintComponentExecutionRuntime &,
                                const std::vector<double> &, bool &applied);
  bool factorizeC2Reconstruction(ConstraintComponentExecutionRuntime &, realtype time);
  bool solveC2ReconstructionResponse(ConstraintComponentExecutionRuntime &,
      const std::vector<double> &, std::vector<double> &);
  void requestConstraintBasisSwitch(ConstraintComponentExecutionRuntime &, realtype time,
      const char *phase,const ConstraintConditionEstimate &,const char *reason);
  std::unique_ptr<ConstraintPreparationSnapshot> captureConstraintPreparation();
  void restoreConstraintPreparation(ConstraintPreparationSnapshot &snapshot);
  void invalidateConstraintPreparationTrials(bool lendEndpoint = false);
  void releaseAcceptedPreparation();
  enum class CouplingSeedStatus { Ready, MissingCallback, ResourceFailure };
  CouplingSeedStatus attachCouplingSeeds(
      ConstraintComponentExecutionRuntime &execution, Equation equation,
      Variable variable);
  int solveConstraintComponents(realtype time);
  template <bool Generated> int solveConstraintComponentsBody(realtype time);
  using ConstraintSolveEntry = int (IDAInstance::*)(realtype);
  ConstraintSolveEntry constraintSolveEntry =
      &IDAInstance::solveConstraintComponentsBody<false>;
  bool refreshConstraintComponents(realtype time);
  bool evaluateConstraintJacobian(
      ConstraintComponentExecutionRuntime &execution, Equation equation,
      const std::vector<int64_t> &equationIndices,
      const JacobianColumn &column, realtype time, realtype alpha,
      double &result);
  bool evaluateConstraintJacobian(
      ConstraintComponentExecutionRuntime &execution, Equation equation,
      const std::vector<int64_t> &equationIndices,
      const JacobianColumn &column, realtype time, realtype alpha,
      double &result, JacobianPurpose purpose);
  bool applyConstraintSchur(realtype time, realtype alpha);
  bool applyConstraintSchur(realtype time, realtype alpha,
      JacobianPurpose purpose);
  bool applyConstraintSchur(realtype time, realtype alpha,
      JacobianPurpose purpose, const std::function<bool()> &advancePointDirection);
  bool isLocalVariable(Variable variable) const;
  bool isLocalEquation(Equation equation) const;
  bool saveAcceptedConstraintCheckpoint(realtype time);
  bool restoreAcceptedConstraintCheckpoint();
  bool captureConstraintCheckpoint(realtype time, AcceptedConstraintCheckpoint &checkpoint);
  bool restoreConstraintCheckpoint(const AcceptedConstraintCheckpoint &checkpoint);
  bool loadConstraintValues(const AcceptedConstraintCheckpoint &checkpoint);
  bool verifyAcceptedConstraintCheckpointRestored(
      ConstraintSwitchScope scope, uint64_t expectedStateSet,
      double &maximumDifference);
  bool rollbackConstraintStateSetSwitch(ConstraintSwitchScope scope,
                                        uint64_t previousStateSet);
  std::string getConstraintConfigurationSignature() const;
  bool performPendingBasisSwitch();
  bool rebuildIDAAfterBasisSwitch(realtype time);
  bool advanceIDAReInitRecovery(realtype time);
  bool setModelEventRoots();
  bool performModelEvents(realtype time, const std::vector<int> &crossings);
  bool makeModelEventConsistent(realtype time);
  bool captureModelEventEntry(realtype time);
  bool solveAlgebraicAt(realtype time);
  bool installAlgebraicPredictor(realtype time);
  bool projectPhysicalEventCoordinates(ConstraintSwitchScope scope,
                                        uint64_t stateSet);
  static int modelEventRoots(realtype time, N_Vector variables,
                              N_Vector derivatives, realtype *roots, void *data);
  static void idaErrorHandler(int errorCode, const char *module,
                              const char *function, char *message,
                              void *userData);

private:
  /// @name Forwarded methods
  /// {

  bool idaInit();
  bool idaSVTolerances();
  bool idaSetLinearSolver();
  bool createIntegrationLinearSolver();
  bool writeIntegrationJacobian(SUNMatrix matrix);
  bool idaSetUserData();
  bool idaSetMaxNumSteps();
  bool idaSetInitialStepSize();
  bool idaSetMinStepSize();
  bool idaSetMaxStepSize();
  bool idaSetMaxErrTestFails();
  bool idaSetSuppressAlg();
  bool idaSetId();
  bool idaSetJacobianFunction();
  bool idaSetMaxNonlinIters();
  bool idaSetMaxConvFails();
  bool idaSetNonlinConvCoef();
  bool idaSetNonlinConvCoefIC();
  bool idaSetMaxNumStepsIC();
  bool idaSetMaxNumJacsIC();
  bool idaSetMaxNumItersIC();
  bool idaSetLineSearchOffIC();

  /// }
  /// @name Debug functions
  /// {
  void printVariablesVector(N_Vector variables) const;

  void printDerivativesVector(N_Vector derivatives) const;

  void printResidualsVector(N_Vector residuals) const;

  void printJacobianMatrix(SUNMatrix jacobianMatrix) const;

  /// }

private:
#if SUNDIALS_VERSION_MAJOR >= 7
  SUNComm comm{0};
#endif

#if SUNDIALS_VERSION_MAJOR >= 6
  // SUNDIALS context.
  SUNContext ctx{nullptr};
#endif

  // Whether the instance has been inizialized or not.
  bool initialized{false};
  // Distinct fixed-time scopes share this original pointer-sized slot.
  // A mixed point never activates the pure-algebraic integration bypass.
  // 中文：原指针槽区分两种固定时刻职责，混合点不触发纯代数积分分流。
  std::unique_ptr<FixedTimeExecution> fixedTimeExecution;
  static_assert(sizeof(decltype(fixedTimeExecution)) == sizeof(std::unique_ptr<AlgebraicExecution>));
  static_assert(alignof(decltype(fixedTimeExecution)) == alignof(std::unique_ptr<AlgebraicExecution>));

  // 中文：模型级默认只在 CLI 未显式指定时生效，最终值和来源一并保留供 probe。
  // English: The model-level default applies only without an explicit CLI
  // choice; retain both the effective value and its source for diagnostics.
  std::optional<booleantype> modelSuppressAlgebraicErrorTest;
  booleantype effectiveSuppressAlgebraicErrorTest{SUNFALSE};
  std::string effectiveSuppressAlgebraicErrorTestSource{"legacy"};

  // 中文：注册期容器保存不可变的语义与执行描述；initialize() 认证完成后，
  // constraintComponentExecutions 才持有可变 KINSOL/KLU runtime 状态。
  // English: Registration containers hold immutable semantic and execution
  // descriptors. Mutable KINSOL/KLU state is created in
  // constraintComponentExecutions only after initialize() certifies them.
  std::map<uint64_t, ConstraintComponentDescriptor> constraintComponents;
  std::vector<ConstraintEquationDescriptor> constraintEquations;
  std::vector<ConstraintVariableDescriptor> constraintVariables;
  std::map<uint64_t, SolverExecutionGroupDescriptor> solverExecutionGroups;
  std::set<uint64_t> executableConstraintComponents;
  std::vector<ConstraintVariableExecutionDescriptor>
      constraintVariableExecutions;
  std::vector<ConstraintEquationExecutionDescriptor>
      constraintEquationExecutions;
  std::vector<ConstraintStateSetDescriptor> constraintStateSets;
  std::vector<ConstraintStateSetVariableDescriptor>
      constraintStateSetVariables;
  std::vector<ConstraintStateSetEquationDescriptor>
      constraintStateSetEquations;
  std::map<std::pair<uint64_t, uint64_t>, ConstraintExecutionEpochDescriptor>
      constraintExecutionEpochs;
  std::map<std::pair<uint64_t, uint64_t>, ConstraintResidualRoleCounts>
      constraintExecutionEpochResidualCertificates;
  std::map<std::tuple<uint64_t, uint64_t, uint64_t>,
           ConstraintExecutionEpochGroupDescriptor>
      constraintExecutionEpochGroups;
  std::vector<ConstraintExecutionEpochVariableDescriptor>
      constraintExecutionEpochVariables;
  std::vector<ConstraintExecutionEpochEquationDescriptor>
      constraintExecutionEpochEquations;
  std::vector<bool> localConstraintVariables;
  std::vector<bool> localConstraintEquations;
  std::vector<std::unique_ptr<ConstraintComponentExecutionRuntime>>
      constraintComponentExecutions;
  // 中文：仅事务期间保有旧准备资源；布局绑定真实配置，数值由原checkpoint恢复。
  // Retain accepted resources only during a transaction. The layout is bound
  // to the actual configuration; the original checkpoint restores values.
  std::unique_ptr<ConstraintPreparationSnapshot> acceptedPreparationBackup;
  std::map<uint64_t, uint64_t> preparedConstraintConfiguration;
  bool constraintPreparationValid{false};
  PreparationAccounting requiredPreparation;
  uint64_t preparationBuilds{0}, preparationReuses{0};
  uint64_t preparationSkippedFamilies{0}, preparationVisitedRows{0};
  struct CouplingSeedStorage {
    std::vector<uint64_t> sizes, ids;
  };
  // 中文：不同执行组不可共享可写seed；同一实例／组／回调仅复用容量。
  // Different groups never share writable seeds. Reuse capacity only within
  // the same instance/group/callback, checking the exact declared sizes.
  std::map<std::pair<uint64_t, uint64_t>,
           std::map<JacobianFunction, CouplingSeedStorage>>
      constraintSeedStorage;
  std::map<uint64_t, uint64_t> activeConstraintStateSets;
  std::map<std::tuple<uint64_t, uint64_t, uint64_t>, uint64_t>
      epochRuntimeExecutionGroupIds;
  std::set<uint64_t> activeEpochRuntimeExecutionGroupIds;
  bool constraintStateSetRegistrationsCertified{false};

  // 中文：切换请求来自失败 trial，但事务只能从最近 accepted checkpoint
  // 开始；pending、checkpoint 和 recovery 分别保存触发、回滚及重启阶段状态。
  // English: A failed trial may request a switch, but the transaction starts
  // only from the latest accepted checkpoint. Pending, checkpoint, and recovery
  // objects respectively hold trigger, rollback, and restart state.
  struct PendingBasisSwitch {
    ConstraintSwitchScope scope;
    uint64_t stateSetId{0};
    realtype trialTime{0};
    double condition{0};
    std::string phase;
  };

  // 中文：切基失败必须回到同一已接受物理点，不能从失败试探继续推进。
  // English: A failed switch must restore the same accepted physical point before integration can resume.
  struct AcceptedConstraintCheckpoint {
    bool valid{false};
    realtype time{0};
    std::vector<realtype> variables;
    std::vector<realtype> derivatives;
    std::vector<std::vector<realtype>> modelVariables;
    realtype stepSize{0};
    int order{1};
    ModelEventsRegistryV1::State relations;
    std::vector<uint8_t> eventModelState;
  };

  std::optional<PendingBasisSwitch> pendingBasisSwitch;
  AcceptedConstraintCheckpoint acceptedConstraintCheckpoint;
  // Immutable for the entire physical event. The ordinary checkpoint is the
  // private iteration/candidate recovery point until that event is committed.
  // 中文：同刻事件入口独立于可变的迭代恢复点；指针仅在事件调用栈内有效。
  const AcceptedConstraintCheckpoint *physicalEventEntry{nullptr};
  bool evaluatingBasisCandidate{false};
  bool expectedConstraintFailure{false};
  uint64_t basisEpoch{0};
  uint64_t basisSwitchCount{0};
  uint64_t idaReInitCount{0};
  uint64_t statisticsEpoch{0};
  uint64_t epochSolveCalls{0}, epochResidualCalls{0}, epochJacobianCalls{0};
  std::atomic<uint64_t> epochScalarResidualCalls{0};
  uint64_t epochBatchResidualCalls{0};
  uint64_t epochBatchJacobianCalls{0};
  uint64_t epochBatchJacobianBaselines{0};
  uint64_t epochPreparedPrimalValues{0};
  std::atomic<uint64_t> epochScalarJacobianCalls{0};
  uint64_t epochSchurJacobianCalls{0};
  uint64_t epochCandidateResidualCalls{0};
  uint64_t epochProbeResidualCalls{0};
  bool verifyFirstOrderAfterReInit{false};
  IDARestartRecoveryState restartRecovery;
  SolverDiscontinuityCoordinator discontinuityCoordinator;
  ModelEventsRegistryV1 modelEvents;
  bool modelEventsRegistrationValid{true};
  bool modelEventsFailed{false};
  bool modelEventConsistencyActive{false};
  bool continuousEventSideEntered{false};
  struct PendingModelEvent {
    realtype time;
    std::vector<int> crossings;
    std::vector<std::pair<JacobianColumn, double>> outputWarmStart;
  };
  // 中文：超出当前输出请求的根暂不发表。较早的输出仍使用积分历史和事件前检查点。
  // A root beyond the current output request remains private. IDA history and
  // the pre-event checkpoint serve earlier output requests before publication.
  std::optional<PendingModelEvent> pendingModelEvent;

  // 中文：probe 汇总与求解控制解耦，关闭 probe 时不改变 IDA stepping 模式或
  // constraint 数学路径。
  // English: Probe summaries are decoupled from solver control; disabling the
  // probe does not alter IDA stepping or constraint mathematics.
  struct ConstraintProbeSummary {
    uint64_t acceptedSamples{0};
    uint64_t outputSamples{0};
    double maximumPositionResidual{0};
    double maximumTangentResidual{0};
    double maximumHighestResidual{0};
    double maximumSupportResidual{0};
    double maximumCondition{0};
    realtype maximumPositionTime{0};
    realtype maximumTangentTime{0};
    realtype maximumConditionTime{0};
  };

  std::map<uint64_t, ConstraintProbeSummary> constraintProbeSummaries;
  std::optional<realtype> constraintProbeInternalTime;
  long int constraintProbePreviousNonlinearIterations{0};
  long int constraintProbePreviousErrorTestFailures{0};
  long int constraintProbePreviousConvergenceFailures{0};

  // Model size.
  uint64_t scalarVariablesNumber{0};
  uint64_t scalarEquationsNumber{0};
  uint64_t nonZeroValuesNumber{0};

  // 中文：数组方程的实际迭代域。
  // The iteration ranges of the vectorized equations.
  std::vector<MultidimensionalRange> equationRanges;

  // 中文：按方程登记顺序保存残差入口。
  // The residual functions associated with the equations.
  // The i-th position contains the pointer to the residual function of the
  // i-th equation.
  std::vector<ResidualFunction> residualFunctions;

  struct BatchResidualDescriptorV1 {
    BatchResidualFunctionV1 function{nullptr};
    uint64_t count{0};
  };
  std::vector<BatchResidualDescriptorV1> batchResidualFunctions;
  bool batchResidualRegistrationValid{true};

  struct BatchJacobianDescriptorV1 {
    BatchJacobianFunctionV1 function{nullptr};
    bool pureTangent{false};
    BatchPreparedTangentFunctionV3 preparedFunction{nullptr};
    const void *preparedIdentity{nullptr};
    uint64_t preparedSlots{0};
    size_t preparedGroup{static_cast<size_t>(-1)};
    uint64_t count{0};
    std::vector<Variable> variables;
    std::vector<uint64_t> offsets;
    std::vector<std::vector<uint64_t>> colors;
    // 中文：记录原物理行及条目索引，不改变矩阵布局。
    // Original physical row and entry index; no matrix layout changes.
    std::vector<std::vector<std::pair<uint64_t, uint64_t>>> scatter;
    struct Support {
      Variable variable;
      JacobianSupportFunctionV1 function;
      uint64_t queryWork;
    };
    std::vector<Support> supports;
    std::vector<std::pair<uint64_t, uint64_t>> structuralZeros;
    bool rowMetadataComplete{true};
    bool enabled{false};
  };
  std::vector<BatchJacobianDescriptorV1> batchJacobianFunctions;
  void invalidateBatchJacobian(Equation equation);
  bool validateBatchRegistration() const;
  struct ScalarPolynomialDescriptorV1 {
    Variable matched;
    std::vector<Variable> variables;
    std::vector<kinsol::ScalarBlockPlan::Term> terms;
    ResidualFunction explicitValue{nullptr};
  };
  std::map<Equation, ScalarPolynomialDescriptorV1> scalarPolynomials;
  void invalidateScalarPolynomial(Equation equation);
  kinsol::ScalarBlockPlan::Budget scalarPolynomialBudget;
  bool scalarPolynomialLimitRead{false};
  bool scalarPolynomialRegistrationValid{true};
  // 中文：登记有效性覆盖雅可比回调、可选批量元数据与必需的独立种子。
  // Shared validity of the Jacobian callback registry, including optional
  // batch metadata and required independent-seed bindings.
  bool jacobianRegistrationValid{true};
  uint64_t batchAnalysisWork{1000000}, batchAnalysisStorage{16000000};
  bool batchAnalysisLimitRead{false};
  std::set<Equation> declinedBatchJacobians;
  std::vector<double> batchDirection, batchValues, batchBaseline;
  // 中文：准备值只在同一雅可比遍历的已证纯族之间共享。
  // English: Share prepared values only across certified pure families in one Jacobian sweep.
  struct BatchPreparedGroup {
    const void *identity;
    std::vector<double> values;
    std::vector<uint8_t> ready;
  };
  std::vector<BatchPreparedGroup> batchPreparedGroups;
  bool batchPreparedScopeActive{false};
  // 中文：仅在私有预测试探期间启用worker回调异常转换；不跨调用保存数值。
  // Translate worker exceptions during a private predictor trial only.
  bool preparingInitialAlgebraicPredictor{false};
  bool batchPreparedAcrossFamilies{false};
  bool prepareBatchPrimalStorage();

  // 中文：按方程组织偏导回调，每个条目对应实际参与的一列变量。
  // The jacobian functions associated with the equations.
  // The i-th position contains the list of partial derivative functions of
  // the i-th equation. The j-th function represents the function to
  // compute the derivative with respect to the j-th variable.
  struct JacobianEquationCallbacks : std::vector<JacobianFunctionDescriptor> {
    using std::vector<JacobianFunctionDescriptor>::vector;
    std::map<Variable, MarcoIDAJacobianSeedsV1> independentSeeds;
    bool independentSeedsFrozen{false};
  };
  // Metadata belongs to its existing equation/legacy-callback directory.
  // Extend heap-owned rows, not the public C++ instance object's layout.
  // 中文：扩展原目录行的私有堆载荷，保留旧实例尺寸及所有旧成员偏移。
  std::vector<JacobianEquationCallbacks> jacobianFunctions;
  static_assert(sizeof(decltype(jacobianFunctions)) ==
                sizeof(std::vector<std::vector<JacobianFunctionDescriptor>>));
  static_assert(alignof(decltype(jacobianFunctions)) ==
                alignof(std::vector<std::vector<JacobianFunctionDescriptor>>));

  // 中文：标记实例是否获知变量访问信息。
  // Whether the IDA instance is informed about the accesses to the
  // variables.
  bool precomputedAccesses{false};

  std::vector<VarAccessList> variableAccesses;

  using VariableRangeAccess =
      std::pair<Variable, MultidimensionalRange>;
  std::vector<std::vector<VariableRangeAccess>> variableRangeAccesses;

  // 中文：各数组变量在扁平变量向量中的起点。
  // The offset of each array variable inside the flattened variables
  // vector.
  std::vector<uint64_t> variableOffsets;

  // 中文：各数组变量的维度。
  // The dimensions list of each array variable.
  std::vector<VariableDimensions> variablesDimensions;

  // 中文：各数组方程在扁平方程向量中的起点。
  // The offset of each array equation inside the flattened equations
  // vector.
  std::vector<uint64_t> equationOffsets;

  // Simulation times.
  int64_t stepsNumber{0};
  realtype startTime;
  realtype endTime;
  realtype timeStep;
  realtype currentTime = 0;

  // Variables vectors and values.
  N_Vector variablesVector{nullptr};
  N_Vector derivativesVector{nullptr};

  // 中文：逐标量标记角色，零为代数变量，一为状态。
  // The vector stores whether each scalar variable is an algebraic or a
  // state one.
  // 0 = algebraic
  // 1 = state
  N_Vector idVector{nullptr};

  // 中文：每个标量变量实际使用的容差。
  // The tolerance for each scalar variable.
  N_Vector tolerancesVector{nullptr};

  // IDA classes.
  void *idaMemory{nullptr};

  SUNMatrix sparseMatrix{nullptr};

  // 中文：雅可比按标量方程存行，每项由独立变量的列号及对应偏导值组成。
  // Support structure for the computation of the jacobian matrix.
  // The outer vector has a number of elements equal to the scalar number
  // of equations. Each of them represents a row of the matrix and consists
  // in a vector of paired elements. The first element of each pair
  // represents the index of the column (that is, the independent scalar
  // variable for the partial derivative) while the second one is the
  // value of the partial derivative.
  std::vector<std::vector<std::pair<sunindextype, double>>> jacobianMatrixData;

  SUNLinearSolver linearSolver{nullptr};

  std::vector<BoundRead> algebraicAndStateVariablesGetters;
  std::vector<BoundWrite> algebraicAndStateVariablesSetters;
  std::vector<VariableGetter> variableNominalGetters;

  std::vector<BoundRead> derivativeVariablesGetters;
  std::vector<BoundWrite> derivativeVariablesSetters;

  // 中文：从 IDA 变量位置映射到状态位置。
  // Mapping from the IDA variable position to state variables position.
  std::map<Variable, size_t> stateVariablesMapping;

  // Thread pool.
  ThreadPool threadPool;

  // Memory pool ID.
  uint64_t memoryPoolId;

  // One caller binding per nonlocal family. A tile never aliases AD scratch.
  // 每个当前外层族只有一份调用者工作区，区间任务不写方向缓冲。
  std::vector<DirectFamily> directFamilies;

};
} // namespace marco::runtime::sundials::ida

//===---------------------------------------------------------------------===//
// 中文：以下 additive C ABI 由 IDAToLLVM 生成代码调用；现有构造/step ABI
// 保持兼容，constraint/state-set 注册只增加可选描述能力。
// English: The additive C ABI below is called by IDAToLLVM-generated code.
// Existing construction/step ABI remains compatible; constraint/state-set
// registrations only add optional descriptor capabilities.
//===---------------------------------------------------------------------===//

RUNTIME_FUNC_DECL(idaCreate, PTR(void))

RUNTIME_FUNC_DECL(idaCalcIC, void, PTR(void))

RUNTIME_FUNC_DECL(idaStep, void, PTR(void))

RUNTIME_FUNC_DECL(idaFree, void, PTR(void))

RUNTIME_FUNC_DECL(idaSetModelEventsV1, void, PTR(void), PTR(void))
RUNTIME_FUNC_DECL(idaModelEventTruthV1, bool, PTR(void), uint64_t, uint64_t, bool)

RUNTIME_FUNC_DECL(idaSetStartTime, void, PTR(void), double)

RUNTIME_FUNC_DECL(idaSetEndTime, void, PTR(void), double)

RUNTIME_FUNC_DECL(idaSetSuppressAlgebraicErrorTest, void, PTR(void), bool)

RUNTIME_FUNC_DECL(idaRegisterConstraintComponent, void, PTR(void), uint64_t)
RUNTIME_FUNC_DECL(idaRegisterConstraintComponentRoleOwnership, void,
                  PTR(void), uint64_t, PTR(void), uint64_t, uint64_t)

RUNTIME_FUNC_DECL(idaRegisterConstraintEquation, void, PTR(void), uint64_t,
                  uint64_t, PTR(void), uint64_t, PTR(void))

RUNTIME_FUNC_DECL(idaRegisterConstraintVariable, void, PTR(void), uint64_t,
                  uint64_t, PTR(void), PTR(void))

RUNTIME_FUNC_DECL(idaEnableConstraintComponentExecution, void, PTR(void),
                  uint64_t)

RUNTIME_FUNC_DECL(idaRegisterSolverExecutionGroup, void, PTR(void), uint64_t,
                  PTR(void), PTR(void), uint64_t)

RUNTIME_FUNC_DECL(idaRegisterSolverExecutionGroupCertificate, void, PTR(void),
                  uint64_t, uint64_t, uint64_t, uint64_t, uint64_t)

RUNTIME_FUNC_DECL(idaRegisterSolverExecutionGroupMember, void, PTR(void),
                  uint64_t, uint64_t)

RUNTIME_FUNC_DECL(idaRegisterSolverExecutionGroupDependency, void, PTR(void),
                  uint64_t, uint64_t)

RUNTIME_FUNC_DECL(idaRegisterConstraintVariableExecution, void, PTR(void),
                  uint64_t, uint64_t, PTR(void))

RUNTIME_FUNC_DECL(idaRegisterConstraintEquationExecution, void, PTR(void),
                  uint64_t, uint64_t, PTR(void))

RUNTIME_FUNC_DECL(idaRegisterConstraintStateSet, void, PTR(void), uint64_t,
                  uint64_t, uint64_t, PTR(void))

RUNTIME_FUNC_DECL(idaRegisterConstraintStateSetVariable, void, PTR(void),
                  uint64_t, uint64_t, uint64_t, PTR(void), PTR(void))

RUNTIME_FUNC_DECL(idaRegisterConstraintStateSetEquation, void, PTR(void),
                  uint64_t, uint64_t, uint64_t, PTR(void), PTR(void),
                  uint64_t, PTR(void))

RUNTIME_FUNC_DECL(idaRegisterConstraintExecutionEpoch, void, PTR(void),
                  uint64_t, uint64_t, uint64_t, PTR(void), uint64_t,
                  uint64_t, uint64_t)

RUNTIME_FUNC_DECL(idaRegisterConstraintExecutionEpochTransition, void,
                  PTR(void), uint64_t, uint64_t, uint64_t)

RUNTIME_FUNC_DECL(idaRegisterConstraintExecutionEpochGroup, void, PTR(void),
                  uint64_t, uint64_t, uint64_t, PTR(void), PTR(void), uint64_t)

RUNTIME_FUNC_DECL(idaRegisterConstraintExecutionEpochGroupCertificate, void,
                  PTR(void), uint64_t, uint64_t, uint64_t, uint64_t,
                  uint64_t, uint64_t, uint64_t)

RUNTIME_FUNC_DECL(idaRegisterConstraintExecutionEpochGroupMember, void,
                  PTR(void), uint64_t, uint64_t, uint64_t, uint64_t)

RUNTIME_FUNC_DECL(idaRegisterConstraintExecutionEpochGroupDependency, void,
                  PTR(void), uint64_t, uint64_t, uint64_t, uint64_t)

RUNTIME_FUNC_DECL(idaRegisterConstraintExecutionEpochVariable, void,
                  PTR(void), uint64_t, uint64_t, uint64_t, uint64_t,
                  PTR(void), PTR(void))

RUNTIME_FUNC_DECL(idaRegisterConstraintExecutionEpochEquation, void,
                  PTR(void), uint64_t, uint64_t, uint64_t, uint64_t,
                  PTR(void))

RUNTIME_FUNC_DECL(idaRegisterConstraintExecutionEpochEquationMetadata, void,
                  PTR(void), uint64_t, uint64_t, uint64_t, PTR(void),
                  uint64_t, PTR(void))

RUNTIME_FUNC_DECL(idaSetTimeStep, void, PTR(void), double)

RUNTIME_FUNC_DECL(idaGetCurrentTime, double, PTR(void))

RUNTIME_FUNC_DECL(idaAddAlgebraicVariable, uint64_t, PTR(void), uint64_t,
                  PTR(uint64_t), PTR(void), PTR(void), PTR(void))

RUNTIME_FUNC_DECL(idaAddStateVariable, uint64_t, PTR(void), uint64_t,
                  PTR(uint64_t), PTR(void), PTR(void), PTR(void), PTR(void),
                  PTR(void))

RUNTIME_FUNC_DECL(idaSetVariableNominal, void, PTR(void), uint64_t, PTR(void))

RUNTIME_FUNC_DECL(idaAddVariableAccess, void, PTR(void), uint64_t, uint64_t,
                  PTR(void))

RUNTIME_FUNC_DECL(idaAddVariableRangeAccess, void, PTR(void), uint64_t,
                  uint64_t, PTR(int64_t), uint64_t)

RUNTIME_FUNC_DECL(idaAddEquation, uint64_t, PTR(void), PTR(int64_t), uint64_t,
                  PTR(void))

RUNTIME_FUNC_DECL(idaSetResidual, void, PTR(void), uint64_t, PTR(void))

RUNTIME_FUNC_DECL(idaSetBatchResidualV1, void, PTR(void), uint64_t, uint64_t,
                  PTR(void))

RUNTIME_FUNC_DECL(idaSetBatchJacobianV1, void, PTR(void), uint64_t, uint64_t,
                  PTR(void), uint64_t, PTR(uint64_t))

RUNTIME_FUNC_DECL(idaSetScalarPolynomialV1, void, PTR(void), uint64_t, uint64_t,
                  uint64_t, PTR(uint64_t), uint64_t, PTR(uint64_t), PTR(uint64_t))

RUNTIME_FUNC_DECL(idaSetScalarExplicitV1, void, PTR(void), uint64_t, uint64_t,
                  PTR(void))

RUNTIME_FUNC_DECL(idaSetBatchJacobianSupportV1, void, PTR(void), uint64_t, uint64_t,
                  PTR(void), uint64_t)

RUNTIME_FUNC_DECL(idaSetBatchTangentV2, void, PTR(void), uint64_t, uint64_t,
                  PTR(void), uint64_t, PTR(uint64_t))

RUNTIME_FUNC_DECL(idaSetBatchPreparedTangentV3, void, PTR(void), uint64_t,
                  uint64_t, PTR(void), PTR(void), uint64_t)

RUNTIME_FUNC_DECL(idaAddJacobian, void, PTR(void), uint64_t, uint64_t,
                  PTR(void), uint64_t, PTR(uint64_t))

RUNTIME_FUNC_DECL(printStatistics, void, PTR(void))

#endif // SUNDIALS_ENABLE

#endif // MARCO_RUNTIME_SOLVERS_IDA_INSTANCE_H
