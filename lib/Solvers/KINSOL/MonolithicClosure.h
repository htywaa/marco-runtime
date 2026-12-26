#pragma once
#ifdef SUNDIALS_ENABLE
#include "../BalancedKLU.h"
#include "marco/Runtime/Solvers/KINSOL/ReconstructedNonlinearSystem.h"

namespace marco::runtime::sundials::kinsol {
// One closure, one immutable CSR and one uncommitted right-hand side.
// The direct solve cannot grant a health receipt or publish a private value.
// 中文：只在已有局部布局中提供一个线性解，健康与资格仍归原消费者。
class MonolithicClosure final : private detail::BalancedKLU {
public:
  using Core = ReconstructedNonlinearSystem;
  using Status = SparseNonlinearSystem::FactorizationStatus;
  static bool attach(Core &, bool force, bool observe, const Core::Charge &);
  static void select(Core &, bool enabled, const Core::Trial &);
  ~MonolithicClosure();
  bool solve(const Vector &, Vector &, const Core::LinearAcceptance &);
  bool composeForHealth();
  Status factorBlock(size_t);
  bool factorFeedback();
  // 中文：只有持有者仍位于发出请求的试探点，才可使用已选整体解法。
  // English: The selected monolithic solve remains available only while its owner matches the requesting trial.
  bool enabled() const { return active && owner.matches(request); }

private:
  explicit MonolithicClosure(Core &s) : owner(s) {}
  bool prepare();
  bool color();
  bool assemble();
  bool sweep();
  Core &owner;
  Core::Trial request{};
  std::vector<Index> slots;
  std::vector<uint8_t> group;
  Vector previous, lastJacobian, lastFeedback, lastScaled;
  bool composed = false, prepared = false;
  uint64_t sameComposition = 0, sameFeedback = 0;
  size_t width = 0;
  bool active = false, observing = false, factored = false;
  uint32_t refreshed = 0;
  uint64_t compositions = 0, columns = 0, backsolves = 0, declined = 0;
  uint64_t factors = 0, reuses = 0, solves = 0, failures = 0, sameBlock = 0;
};
} // namespace marco::runtime::sundials::kinsol
#endif
