#ifndef MARCO_RUNTIME_IDA_DIRECTTRAVERSAL_H
#define MARCO_RUNTIME_IDA_DIRECTTRAVERSAL_H

#ifdef SUNDIALS_ENABLE
#include "marco/Runtime/Solvers/IDA/Instance.h"
#include "FixedTimeExecution.h"
#include <optional>

namespace marco::runtime::sundials::ida {

// One lease per direct residual or column sweep. Construct after private
// closure and event synchronization. No value from an incomplete sweep
// survives the lease, including when a child frame masks its parent.
// 中文：局部回代及事件同步完成后才打开。失败不会留下可复用数值。
// 没有方向参数表示原残差。雅可比两次方向调用均绑定外层试探目的。
class IDAInstance::DirectTraversal {
  struct Binding {
    StablePointValues *values = nullptr;
    uint64_t generation = 0;
  };

  // 中文：闭包和临时槽的寿命必须覆盖借用它们的整个遍历。
  // The closure and ephemeral slots outlive the lease that borrows them.
  StablePointLease::Reserve reserve;
  StablePointValues ephemeral;
  Binding binding;
  StablePointLease lease;

  static Binding select(IDAInstance &owner, realtype time,
                        std::optional<JacobianPurpose> purpose,
                        StablePointValues &temporary) {
    if (owner.evaluatingBasisCandidate || owner.pendingBasisSwitch)
      return {};

    auto *fixed = owner.fixedTimeExecution.get();
    if (fixed && fixed->publication && fixed->point &&
        !fixed->eventExterior && !fixed->checkingReturnedExterior &&
        !owner.physicalEventEntry && !owner.modelEventConsistencyActive &&
        fixed->pointEpoch == owner.basisEpoch) {
      const bool active = fixed->point->isActive();
      const bool admissible =
          purpose == JacobianPurpose::FixedStatePoint
              ? active
              : (!purpose || !active) && owner.continuousEventSideEntered &&
                    owner.modelEvents.isInitialized();
      if (admissible)
        return {&fixed->directPointValues,
                active ? fixed->publication->arithmeticGeneration(time) : 0};
    }

    // The coordinator has published a specific side for this private
    // evaluation, not a new continuous state. Lend capacity only; generation
    // zero revokes ALL numbers before and after each original F or J.
    // 中文：初猜与一致化仅共用已付费容量；试探、事件侧和方向均不共享值。
    if (fixed && fixed->point && fixed->pointEpoch == owner.basisEpoch &&
        owner.modelEventConsistencyActive && owner.physicalEventEntry &&
        !fixed->checkingReturnedExterior && owner.modelEvents.isInitialized() &&
        !owner.modelEvents.proposalActive() && fixed->holdsEventPointScope(
            time, owner.basisEpoch, owner.modelEvents.state()))
      return {&fixed->directPointValues, 0};

    // At initialization even a residual traversal sees a single set of
    // post-recovery arguments. The generated cache compares their bits.
    // A generation-zero lease cannot transport values to the next pass.
    // 初点尚未进入连续区间；不跨遍、跨事件或跨导数方向传递任何数值。
    if (!owner.continuousEventSideEntered && owner.modelEvents.isInitialized() &&
        !owner.physicalEventEntry && !owner.modelEventConsistencyActive &&
        (!fixed || (!fixed->eventExterior && !fixed->checkingReturnedExterior)))
      return {fixed ? &fixed->directPointValues : &temporary, 0};

    // During IC or restart, a direct integration column sweep has immutable
    // post-recovery arguments, but no certificate to share across sweeps.
    // 中文：初值或重启的直接列只用本遍临时空间，不跨侧、点或方向。
    if (purpose == JacobianPurpose::Integration)
      return {&temporary, 0};
    return {};
  }

public:
  DirectTraversal(IDAInstance &owner, realtype time,
                  std::optional<JacobianPurpose> purpose = std::nullopt)
      : reserve([&owner](uint64_t work, uint64_t bytes) {
          return owner.chargeBatchAnalysis(work, bytes);
        }),
        binding(select(owner, time, purpose, ephemeral)),
        lease(binding.values, reserve, binding.generation) {}

  void selectEquation(uint64_t equation) { lease.selectEquation(equation); }
  uint64_t generation() const { return binding.generation; }
  void finish() { lease.finish(); }
};

} // namespace marco::runtime::sundials::ida
#endif
#endif
