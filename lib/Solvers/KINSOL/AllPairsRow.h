#ifndef MARCO_RUNTIME_KINSOL_ALL_PAIRS_ROW_H
#define MARCO_RUNTIME_KINSOL_ALL_PAIRS_ROW_H

#include "marco/Runtime/Solvers/KINSOL/Instance.h"
#include <vector>

namespace marco::runtime::sundials::kinsol {

// Construct one derivative binding per variable, never a set of scalar
// columns. Column order equals (Variable, index tuple) in lexicographic
// order. Empty variables contribute no columns. No values cross rows.
// 中文：无访问登记时，列就是按变量、坐标字典序的完整区间。
// 每个变量只查一次实际回调和种子，不推断数值零或省略方向。
template <class Bind>
void fillAllPairsRow(const std::vector<VariableDimensions> &dimensions,
                     const std::vector<uint64_t> &offsets, Bind bind,
                     sunindextype *columns, realtype *data) {
  std::vector<uint64_t> index;
  for (Variable v = 0; v < dimensions.size(); ++v) {
    const auto begin = offsets[v], end = offsets[v + 1];
    if (begin == end)
      continue;
    const auto &shape = dimensions[v];
    index.assign(shape.rank(), 0);
    // 中文：同一变量的各坐标共享绑定；每个坐标仍须单独调用偏导函数。
    // English: Coordinates of one variable share a binding, but each coordinate still requires a derivative evaluation.
    auto evaluate = bind(v);
    for (uint64_t i = begin; i < end; ++i) {
      columns[i] = static_cast<sunindextype>(i);
      data[i] = evaluate(index.data());
      if (i + 1 < end)
        advanceVariableIndices(index, shape);
    }
  }
}
} // namespace marco::runtime::sundials::kinsol
#endif
