// 中文：以登记目录为依据构造代次专用工作区，试探数据和结构索引具有不同的有效期。
// English: Build epoch-specific workspaces from registrations. Trial data and structural indices have distinct lifetimes.
#ifndef MARCO_RUNTIME_IDA_C2RECONSTRUCTIONRUNTIME_H
#define MARCO_RUNTIME_IDA_C2RECONSTRUCTIONRUNTIME_H
#include "marco/Runtime/Solvers/IDA/Instance.h"
#include "marco/Runtime/Solvers/KINSOL/ReconstructedNonlinearSystem.h"
#include "../KINSOL/ReconstructedResponseBatch.h"
#include "StructuredKernelRegistry.h"
#include "CallbackFrames.h"
#include "ActiveBlockResponses.h"
#include <optional>

namespace marco::runtime::sundials::ida {
class PublicationAffineExecution;

// 中文：瞬时投影既有普通或epoch注册。角色只汇总“任一来源要求保留”这个
// 布尔义务，不重新选择primary role。指针只在本次注册/准备调用中借用。
// Ephemeral projection of ordinary/epoch registration facts. protectedRow is
// the union of existing keep obligations, never a new primary-role choice.
// Borrowed metadata pointers cannot escape this registration/preparation call.
struct IDAInstance::C2ReconstructionSourceScope {
  struct Row {
    const std::string *matchedVariableName{nullptr};
    bool protectedRow{false};
    std::optional<std::pair<uint32_t,uint64_t>> condition;
  };
  const SolverExecutionGroupDescriptor *group{nullptr};
  std::map<Variable,const std::string *> variables;
  std::map<Equation,Row> equations;
};

// 中文：不可变注册描述与活动数值trial分开；目录只引用原实例ID/回调。
// 每个新epoch重建局部绑定，不从点态J、名字或端点重建M。
// Immutable registration is distinct from a numerical trial. This directory
// borrows original instance IDs/callbacks. Rebind each new epoch, never derive
// actual M from a sampled Jacobian, names, or endpoint cardinalities.
struct IDAInstance::C2ReconstructionRegistration {
  struct Transport {
    Equation equation;
    Variable representative;
    Equation outer;
    MarcoC2CoordinateMapV2 map;
    uint64_t count;
  };
  MarcoC2KernelV2 descriptor{};
  std::vector<MarcoC2VariableV2> variables;
  std::vector<MarcoC2EquationV2> equations;
  std::vector<MarcoC2JacobianV2> jacobians;
  std::vector<MarcoC2DefinitionV2> definitions;
  std::vector<MarcoC2ConditionV4> conditions;
  std::vector<Transport> transports;
  std::map<Equation,structured::Family> families;
  bool hasFixedExterior{false};
  std::map<Equation,MarcoC2FixedExteriorRowV1> exteriorRows;
  bool hasStableBlock{false};
};

struct IDAInstance::C2ReconstructionExecution {
  using Core=kinsol::ReconstructedNonlinearSystem;
  struct Jacobian {
    MarcoC2PrivateJacobianV2 evaluate;
    const std::vector<int64_t> *rows;
    const std::vector<uint64_t> *columns;
    const uint64_t *seeds;
    double unitCoefficient{0};
    double value(void *context, double time, const double *point, uint64_t pool) const {
      return evaluate ? evaluate(context,time,point,rows->data(),columns->data(),0,pool,seeds)
                      : unitCoefficient;
    }
  };
  struct Definition {
    uint64_t column;
    MarcoC2PrivateDefinitionV2 evaluate;
    const std::vector<uint64_t> *coordinates;
    uint64_t representative{UINT64_MAX};
    double value(void *context,double time,const double *point) const {
      return representative==UINT64_MAX ? evaluate(context,time,point,coordinates->data())
                                        : point[representative];
    }
  };
  const C2ReconstructionRegistration *registration{nullptr};
  Core::Layout layout;
  std::vector<Core::ConditionBlock> conditionBlocks;
  std::vector<ConstraintConditionEstimate> conditionHealth;
  std::vector<uint64_t> retainedResponseColumns;
  // The chart directory borrows the already certified position/tangent M.
  // Keep its row-compatible order for conditioning and a mask for O(1)
  // response membership. Neither is inferred from numerical sensitivities.
  // 中文：图列来自已认证position/tangent与M；原顺序供条件估计，
  // 掩码供响应判定，不从数值或反馈列推导角色。
  std::vector<uint64_t> chartColumns;
  // 中文：索引采用执行组的局部顺序，与总响应列一致。
  // Indexed by the execution group's local order (the order of totalResponses).
  static constexpr uint8_t ChartRole=1, FeedbackRole=2;
  std::vector<uint8_t> responseRoles;
  std::unique_ptr<Core> core;
  // 中文：容量归本次重建布局所有，不随单次试探释放。
  // Capacity is owned by this reconstruction, never by a particular trial.
  std::unique_ptr<kinsol::ReconstructedResponseBatch> responsePanel;
  Core::Trial trial{};
  uint64_t generation{0};
  bool current{false};
  // 中文：坐标单位由登记布局确定，每次新试探使旧数值失效。
  // Coordinate units belong to this registered numerical layout. A new
  // trial invalidates values and factors, an epoch rebuilds the layout.
  bool feedbackAnchorAssessed{false};
  std::vector<uint64_t> localForPrivate, privateForLocal;
  std::vector<MarcoC2PrivateResidualV2> residuals;
  std::vector<Jacobian> jacobians;
  CallbackFrames::Terms columnWork;
  std::vector<Definition> definitions;
  std::vector<structured::Run> residualRuns,definitionRuns;
  struct Equality { uint64_t target, representative; double diagonal; };
  std::vector<Equality> rowEqualities;
  double rowValue(uint64_t row,double time,const double *point,const int64_t *indices) const {
    if(!rowEqualities.empty() && rowEqualities[row].target!=UINT64_MAX) {
      const auto &e=rowEqualities[row];
      return e.diagonal*(point[e.target]-point[e.representative]);
    }
    return residuals[row](registration->descriptor.context,time,point,indices);
  }
  std::vector<double> warm, candidate, response;
  struct FixedExterior {
    struct DirectedRow {
      uint64_t row,column,definition,jacobianEntry;
      double diagonal;
      MarcoC2PrivateResidualV2 evaluate;
    };
    const PublicationAffineExecution *source{nullptr};
    std::vector<DirectedRow> directed;
    std::vector<uint64_t> rows,columns,offsets,entries;
    std::vector<double> coefficients,rhs;
    uint64_t workPerTrial{0},completions{0};
  } fixedExterior;
  struct ConditionalStart {
    const PublicationAffineExecution *proof{nullptr};
    std::vector<uint64_t> rows, columns;
    std::vector<double> rhs;
    uint64_t workPerStart{0}, attempts{0};
  } conditionalStart;
  std::vector<double> externalValues, externalDerivatives;
  bool matchesExterior(const IDAInstance &,const ConstraintComponentExecutionRuntime &) const;
  ConstraintReconstructionHealthCertificate health;
  std::optional<double> chartResponseAmplification;
  // 中文：按本代实际外部读边建立转置，位置只代表结构。
  // Exact transpose of direct exterior reads in this bound execution epoch.
  // These are structural slots. RHS data and response validity belong to
  // one invocation of the original two-direction point assembly.
  std::vector<uint64_t> stableColumnOffsets, stableRows;
  std::vector<double> exteriorRhs;
  uint64_t stableAssemblies{0}, stableRepeatedDirections{0};
  // 中文：容量随源绑定布局存续，就绪位仅对同步遍历有效。
  // Capacity belongs to this source-bound layout. Ready bits belong only to
  // the synchronous solve with one fixed exterior and unchanged event side.
  struct OriginalRows {
    std::vector<double> saved;
    std::vector<double> point, residual, jacobian;
    std::vector<uint8_t> ready;
    bool active{false}, observed{false}, resourceFailure{false};
  } originalRows;
  uint64_t completedPointGeneration{0};
  // The core owns immutable original CSR, original scales and chart order.
  // The only changing input to the full sensitivity estimate is the whole J.
  // 中文：只记原矩阵这一项纯计算，不存放因子、接受决定或图的健康判定。
  std::vector<double> sensitivityMatrix;
  kinsol::SparseNonlinearSystem::ConditionEstimate sensitivityValue{};
  bool sensitivityReady{false};
  bool hierarchical() const {return registration && !registration->conditions.empty();}
  ConstraintBasisHealthAction classifyHealth(bool failed,bool hasChart) const;
  ConstraintConditionEstimate worstApplicableCondition(bool hasChart) const;
  void invalidate() {
    sensitivityReady=false;
    completedPointGeneration=0;
    originalRows.active=originalRows.observed=false;
    current=false; health={}; chartResponseAmplification.reset();
    for (auto &condition:conditionHealth) condition={};
    if (core) core->invalidate();
  }
};
struct IDAInstance::C2StableResponseAssembly {
  C2ReconstructionExecution::Core::Trial trial{};
  std::vector<double> direct;
  // 中文：只在积分遍历中启用，点运算与独立率种子均不得沿用。
  // Engaged only for an integration traversal. No point arithmetic or
  // independent rate seed may be borrowed by that traversal.
  std::optional<double> integrationAlpha;
  ActiveBlockResponses blocks;
};
} // namespace marco::runtime::sundials::ida
#endif
