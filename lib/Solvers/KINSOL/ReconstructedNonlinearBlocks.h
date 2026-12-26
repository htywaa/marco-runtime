#ifndef MARCO_RUNTIME_KINSOL_RECONSTRUCTEDNONLINEARBLOCKS_H
#define MARCO_RUNTIME_KINSOL_RECONSTRUCTEDNONLINEARBLOCKS_H
#include "marco/Runtime/Solvers/KINSOL/ReconstructedNonlinearSystem.h"
#include "ExternalResponseSchedule.h"
#include "MonolithicClosure.h"
#ifdef SUNDIALS_ENABLE
namespace marco::runtime::sundials::kinsol {
class ReconstructedConditionalStart;

// Numerical blocks of an already bound reconstruction, not a structural
// matcher. One private value buffer is shared in the supplied layer order;
// only capacity/layout survives invalidate(). No model setters live here.
// 中文：只执行已绑定的层序，不选择结构；失效后仅保留布局／容量，无模型发布权。
struct ReconstructedNonlinearSystem::ImplicitState {
  struct Block {
    ConditionBlock layout;
    std::vector<uint64_t> definitions, rows, indices;
    std::vector<uint64_t> affectedDefinitions;
    std::vector<double> matrix, rhs, solution, nominals, residualScale;
    std::unique_ptr<SparseNonlinearSystem> solver;
    SparseNonlinearSystem::ConditionEstimate condition{};
    bool anchor{false}, ready{false}, independent{false};
  };
  ReconstructedNonlinearSystem &owner;
  HierarchicalCallbacks callbacks;
  std::vector<Block> blocks;
  // 中文：两份逆向索引缓冲区在初始化时复用于记录反馈支撑，种子碰撞至多增加工作量。
  // Initialization reuses both inverse-index buffers for the structural
  // feedback support. Colliding seeds can only cause extra work.
  std::vector<uint64_t> feedbackSupport[2];
  std::vector<uint64_t> allDefinitions;
  std::vector<double> directions, beforeDefinitions, beforePolish;
  std::vector<bool> writable;
  bool ready{false};
  uint64_t iterations{0};
  const ReconstructedConditionalStart *conditionalStart{nullptr};

  ImplicitState(ReconstructedNonlinearSystem &,const HierarchicalCallbacks &);
  bool initialize(const HierarchicalLayoutView &);
  void invalidate();
  bool applyDefinitions(const std::vector<uint64_t> &);
  bool refresh(const std::vector<uint64_t> &,bool);
  bool propagate(double *,const std::vector<uint64_t> &,
                 const uint64_t *support=nullptr,uint64_t bit=0);
  bool evaluate(uint64_t,N_Vector,bool);
  bool factor(uint64_t);
  bool polish(uint64_t);
  bool reconstruct();
  bool compose();
  bool solveBlockDirection(Block &);
  bool propagateDefinition(uint64_t,double *);
  bool linearRhs(const std::vector<double> &, bool back);
  bool solveRhsBlock(Block &, const std::vector<double> &);
  bool fail(Failure value) {owner.failure=value;ready=false;return false;}
  // 中文：调度表归因子布局所有，右端只借用一个已验证方向；精修用独立右端和完整调度表。
  // Owned by this factor layout. The borrowed RHS lives inside one verified
  // outer direction only. Refinement uses its own RHS and the full schedule.
  std::unique_ptr<ExternalResponseSchedule> externalSchedule;
  const std::vector<double> *exteriorRhs{nullptr};
  size_t exteriorColumn{0};
  bool triedExternalSchedule{false};
  std::unique_ptr<MonolithicClosure> local;
};
} // namespace marco::runtime::sundials::kinsol
#endif
#endif
