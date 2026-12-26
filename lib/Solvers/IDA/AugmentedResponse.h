#pragma once
#ifdef SUNDIALS_ENABLE

#include <cstdint>
#include <sunlinsol/sunlinsol_klu.h>
#include <vector>

namespace marco::runtime::sundials::ida {

// One comparison operator for a fixed Jzz, never a saved health decision.
// 中文：只保留同一 Jzz 的代数界。每个试探重新代入外部种子和实际权重。
class AugmentedResponse {
public:
  using Index = sunindextype;
  using Vector = std::vector<double>;
  using Indices = std::vector<uint64_t>;
  using Bound = std::vector<long double>;
  // 中文：行列目录随执行代次冻结，调用者须将本对象与该布局一起丢弃。
  // rows/columns are immutable and belong to the solver's execution epoch.
  // The caller must discard this object together with that layout.
  bool enclose(const Indices &rows, const Indices &columns,
               const Vector &values, const Bound &rhs, Bound &result);
  void reset() { source.clear(); }

private:
  struct Matrix {
    std::vector<Index> ptr, row;
    Vector value;
    void resize(Index n, Index count);
  } lower, upper, off, error;
  std::vector<Index> p, q, blocks;
  Indices originalRows, originalColumns;
  Vector source, pivots;
  Bound work, trial;
  bool build(const Indices &, const Indices &, const Vector &);
  bool compare(const Bound &rhs, const Bound *input);
};
} // namespace marco::runtime::sundials::ida
#endif
