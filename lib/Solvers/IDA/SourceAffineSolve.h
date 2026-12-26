#ifndef MARCO_RUNTIME_IDA_SOURCEAFFINESOLVE_H
#define MARCO_RUNTIME_IDA_SOURCEAFFINESOLVE_H
#ifdef SUNDIALS_ENABLE
#include "marco/Runtime/Solvers/KINSOL/ReconstructedNonlinearSystem.h"
#include <memory>
#include <string>

namespace marco::runtime::sundials::ida {
/// Numeric consumer of an already bound source-affine block. This class does
/// not infer affinity, select M, or publish model state. Its owner validates
/// exact domains/roles/epoch, supplies source A/b, and owns full F/J, recovery
/// and rollback. Values outside columns are fixed inputs, not solver unknowns.
/// 中文：只消费源证书，不以J采样授证；完整原式和原子发布仍由原owner负责。
class SourceAffineSolve {
public:
  using Kernel = kinsol::SparseNonlinearSystem;
  using Reconstruction = kinsol::ReconstructedNonlinearSystem;
  struct Layout {
    uint64_t pointSize, epoch;
    std::vector<uint64_t> columns;
    std::vector<sunindextype> rowPointers, columnIndices;
    uint64_t sourceWork;
    std::vector<Reconstruction::Definition> definitions;
    // Source-proved role-independent CSR entries. Keep the original callback
    // and require exact zero on every trial; never infer these from samples.
    // 中文：源角色证据排除项，每次仍核验原J；不是按数值零删边。
    std::vector<uint64_t> independentEntries;
  };
  struct Trial {
    double time;
    uint64_t epoch, generation, side;
  };
  // 中文：由原表达式填充预分配的 CSR 系数及右端，禁止用残差与雅可比反推；回调失败时整份数据失效。
  // Fill preallocated CSR coefficients and RHS from the original expression.
  // G-J*r is not a permitted producer. Callback failure invalidates all data.
  using Source = std::function<int(double, const double *, double *, double *)>;
  using Charge = std::function<bool(uint64_t, uint64_t)>;
  static std::unique_ptr<SourceAffineSolve> create(
      const Layout &layout, Source source, Charge charge, std::string &error);
  bool solve(const Trial &, N_Vector point);
  // Recheck the actual values AFTER the owner's complete recovery/F/J. Fixed
  // inputs and trial identity must be unchanged. This does not solve again.
  // 中文：回代后重新核验实际解与原A/b；不复用旧成功标记，不重复求解。
  bool validateRecovered(const Trial &, N_Vector point);
  bool isCurrent(const Trial &, N_Vector point) const;
  bool readSourceCoefficient(const Trial &trial, size_t slot, double &value) const {
    if (!valid || active || !matchesTrial(trial) || slot >= coefficients.size())
      return false;
    value = coefficients[slot];
    return true;
  }
  const std::vector<uint64_t> &getColumns() const { return layout.columns; }
  const std::string &error() const { return failure; }
  double getBackwardErrorBound() const { return backwardErrorBound; }

private:
  SourceAffineSolve(Layout, Source, Charge);
  bool initializeKernel();
  bool checkStoredSolution();
  bool matchesTrial(const Trial &) const;
  Layout layout;
  Source source;
  Charge charge;
  std::unique_ptr<Reconstruction> kernel;
  std::vector<double> coefficients, rhs, solution, entry, accepted;
  std::vector<uint8_t> selected;
  std::vector<uint64_t> numericEntries;
  std::string failure;
  Trial currentTrial{};
  double backwardErrorBound{0};
  bool active{false}, valid{false}, reentered{false};
};
} // namespace marco::runtime::sundials::ida
#endif
#endif
