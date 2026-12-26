#ifndef MARCO_RUNTIME_KINSOL_FEEDBACKBLOCKANCHOR_H
#define MARCO_RUNTIME_KINSOL_FEEDBACKBLOCKANCHOR_H
#ifdef SUNDIALS_ENABLE
#include "marco/Runtime/Solvers/KINSOL/ReconstructedNonlinearSystem.h"

namespace marco::runtime::sundials::kinsol {
// Private numerical preparation. The ordering below never supplies a semantic
// pairing. Both acceptance decisions about the complete operator stay with IDA.
// 中文：只准备参考坐标；整个反馈、物理图和原式的验收仍由既有消费者负责。
class FeedbackBlockAnchor {
public:
  using Estimate = SparseNonlinearSystem::ConditionEstimate;
  enum class Result { Unchanged, Applied, Budget, Allocation, Invalid, Numerical };
  static Result prepare(ReconstructedNonlinearSystem &core,
                        const ReconstructedNonlinearSystem::Trial &trial,
                        const ReconstructedNonlinearSystem::Charge &charge,
                        const std::function<bool(const Estimate &)> &admit,
                        Estimate &actual);
};

// 中文：小块共用同一 LU 工作区求全部逆列，保持原秩判定和求和顺序。
// The existing small-block LU returns all inverse columns in one workspace.
// Sharing that implementation also preserves its rank test and summation order.
constexpr uint64_t smallInverseColumnLimit = 16;
struct SmallInverseWorkspace {
  std::vector<double> lu, rhs, forward, inverse;
  std::vector<uint64_t> permutation;
};
bool smallBlockInverse(const std::vector<double> &matrix, uint64_t size,
                       SmallInverseWorkspace &workspace);
} // namespace marco::runtime::sundials::kinsol
#endif
#endif
