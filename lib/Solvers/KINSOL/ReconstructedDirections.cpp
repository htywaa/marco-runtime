#include "marco/Runtime/Solvers/KINSOL/ReconstructedNonlinearSystem.h"
#include "ReconstructedNonlinearBlocks.h"
#ifdef SUNDIALS_ENABLE
#include <algorithm>

namespace marco::runtime::sundials::kinsol {

// 中文：反馈指令按预定顺序写入精确的 CSR 槽，角色决定计算规则，不允许借用其他方向的数值或主元。
// The pattern producer has assigned an exact CSR destination to every
// feedback instruction. Execute the same order for source-affine closure
// and for a closure with implicit blocks. A role selects the arithmetic
// of its original consumer, never another direction's values or pivots.
bool ReconstructedNonlinearSystem::composeDirections() {
  const uint64_t blockBase=layout.definitions.size();
  const uint64_t rowBase=blockBase+(implicit ? implicit->blocks.size() : 0);
  auto &x=reconstructionJacobian;
  std::fill(x.begin(),x.end(),0.0);
  for (size_t j=0;j<layout.feedbackColumns.size();++j) {
    const auto first=directionStarts[j],last=directionStarts[j+1];
    const auto seed=layout.feedbackColumns[j];
    x[seed]=1;
    for (auto ix=first;ix<last;++ix) {
      const auto step=directionSteps[ix];
      if (step<blockBase) {
        if (!(implicit ? implicit->propagateDefinition(step,x.data())
                       : composeDirectDefinition(step))) return false;
      } else if (step<rowBase) {
        auto &block=implicit->blocks[step-blockBase];
        if (!implicit->solveBlockDirection(block) ||
            !implicit->propagate(x.data(),block.affectedDefinitions)) return false;
      } else {
        const auto slot=step-rowBase;
        if (!storeFeedbackRow(feedbackSlots[slot],slot)) return false;
      }
    }
    // 中文：可达集覆盖隐式块的所有下游写入；失败可能留下脏值，因此入口也要清空工作区。
    // Reachability includes every writer downstream of an implicit block.
    // x may be dirty after failure: clear it once on entry above as well.
    x[seed]=0;
    for (auto ix=first;ix<last;++ix) {
      const auto step=directionSteps[ix];
      if (step<blockBase) x[layout.definitions[step].column]=0;
      else if (step<rowBase)
        for (auto col:implicit->blocks[step-blockBase].layout.columns) x[col]=0;
      else break;
    }
  }
  return true;
}
} // namespace marco::runtime::sundials::kinsol
#endif
