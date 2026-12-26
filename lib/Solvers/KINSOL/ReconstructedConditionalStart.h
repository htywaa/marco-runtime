#ifndef MARCO_RUNTIME_KINSOL_RECONSTRUCTEDCONDITIONALSTART_H
#define MARCO_RUNTIME_KINSOL_RECONSTRUCTEDCONDITIONALSTART_H
#include "marco/Runtime/Solvers/KINSOL/ReconstructedNonlinearSystem.h"
#ifdef SUNDIALS_ENABLE
namespace marco::runtime::sundials::kinsol {
// Private borrowing seam. The ordinary solver still owns its only nonlinear
// call, stopping rules and candidate. No callback survives this invocation.
// 仅在本次原生求解中借用源初值准备，不持有跨trial状态或提交权限。
class ReconstructedConditionalStart {
public:
  using Status = SparseNonlinearSystem::SolveStatus;
  using Prepare = Status (*)(void *, const std::vector<double> &);
  ReconstructedConditionalStart(ReconstructedNonlinearSystem &,void *,Prepare);
  ~ReconstructedConditionalStart();
  ReconstructedConditionalStart(const ReconstructedConditionalStart &)=delete;
  ReconstructedConditionalStart &operator=(const ReconstructedConditionalStart &)=delete;
  // 中文：只有绑定成功的作用域才能用借入的上下文准备本次起点。
  // English: Only a bound scope may pass the borrowed context to the starting-point callback.
  bool bound() const {return owner!=nullptr;}
  Status prepare(const std::vector<double> &point) const {return callback(context,point);}
private:
  ReconstructedNonlinearSystem *owner{nullptr};
  void *context;
  Prepare callback;
};
} // namespace marco::runtime::sundials::kinsol
#endif
#endif
