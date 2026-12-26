#ifndef MARCO_RUNTIME_RECONSTRUCTED_RESPONSE_BATCH_H
#define MARCO_RUNTIME_RECONSTRUCTED_RESPONSE_BATCH_H
#include "marco/Runtime/Solvers/KINSOL/ReconstructedNonlinearSystem.h"
#ifdef SUNDIALS_ENABLE
namespace marco::runtime { class ThreadPool; }
namespace marco::runtime::sundials::kinsol {
// Already assembled columns only. The owner retains ordered effectful callbacks.
// 中文：仅接受原回调已完成的方向；容量绑定实例，数值只属于本次调用。
class ReconstructedResponseBatch {
public:
  using Core = ReconstructedNonlinearSystem;
  using Vector = std::vector<double>;
  static constexpr unsigned maxWidth = 16;
  static std::unique_ptr<ReconstructedResponseBatch>
  prepare(Core &, unsigned capacity, const Core::Charge &);
  bool solve(const Core::Trial &, const Vector *const *rhs,
             Vector *const *output, unsigned width, ThreadPool *pool=nullptr);
  static bool solveExterior(Core &, const Core::Trial &, const std::vector<uint64_t> &offsets,
                            const std::vector<uint64_t> &rows, size_t column,
                            const Vector &rhs, Vector &out, const Core::Charge &reserve);
private:
  explicit ReconstructedResponseBatch(Core &owner, unsigned capacity);
  struct Tile;
  unsigned workers(ThreadPool *, unsigned) const;
  bool fail(Core::Failure reason);
  Core &owner;
  unsigned capacity;
  Vector state, panel;
  // 中文：工作区归实例所有，求解事务结束即不再沿用任何列值。
  // Per-instance scratch only. No column survives the solve transaction.
  Vector solution[maxWidth], defect[maxWidth];
};
}
#endif
#endif
