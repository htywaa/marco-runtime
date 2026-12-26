#pragma once
#ifdef SUNDIALS_ENABLE

#include "marco/Runtime/Solvers/IDA/LinearOptions.h"
#include "marco/Runtime/Multithreading/ThreadPool.h"
#include <sundials/sundials_types.h>
#include <cstdint>
#include <utility>
#include <vector>

namespace marco::runtime::sundials::ida {
// Left preconditioners for the current SUNDIALS linearization only. A row
// permutation changes neither F nor Jv. No LU entry escapes this object.
// 预条件器只调整线性系统左侧。换行不改原 F/J，也不改变模型坐标。
class KrylovFactor {
public:
  using Entry = std::pair<sunindextype, double>;
  using Rows = std::vector<std::vector<Entry>>;
  void allocate(Conditioning mode, uint64_t n, uint64_t entries, uint64_t line);
  bool factor(const Rows &rows);
  bool factorDiagonal(const std::vector<double> &values);
  int solve(ThreadPool &, const double *r, double *out, bool vectorTeam=false);
  uint64_t moved() const { return movedRows; }

private:
  bool order(const Rows &rows);
  bool blockFactors(const Rows &rows);
  bool incomplete(const Rows &rows);

  // 中文：排列与数值因子分别记录有效性，重用排列不能替代数值更新。
  // English: Track ordering and numerical readiness independently. Reusing a permutation does not refresh factors.
  Conditioning method = Conditioning::None;
  bool ready = false, ordered = false;
  uint64_t count = 0, width = 1, movedRows = 0;
  std::vector<uint64_t> row, starts, diagonal;
  std::vector<double> inverse, input, block;
  std::vector<Entry> sparse;
};
} // namespace marco::runtime::sundials::ida
#endif
