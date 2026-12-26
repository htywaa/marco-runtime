#ifndef MARCO_RUNTIME_KINSOL_INDEPENDENT_BLOCK_H
#define MARCO_RUNTIME_KINSOL_INDEPENDENT_BLOCK_H

#include <algorithm>
#include <cstdint>
#include <vector>

namespace marco::runtime::sundials::kinsol {

// The supplied private layout and definition order have already been verified.
// Source 0 means "independent of this block". A row may read its own direction
// more than once, but never a different one, even through a definition chain.
// 仅传播当前条件块的坐标来源，任何交叉读取均保留原稠密局部路径。
// 不读取数值矩阵，不猜测零元，不改变块归属、求解顺序或健康估计。
template<class Layout, class Block>
bool independentBlock(const Layout &l, const Block &block,
                      std::vector<uint64_t> &origin) {
  const auto n = block.layout.columns.size();
  if (n < 2 || n != block.layout.rows.size()) return false;
  std::fill(origin.begin(), origin.end(), 0);
  for (size_t j = 0; j < n; ++j) origin[block.layout.columns[j]] = j + 1;
  auto source = [&](uint64_t row) {
    uint64_t index = 0;
    for (uint64_t p = l.rowPointers[row]; p < l.rowPointers[row+1]; ++p) {
      const uint64_t next = origin[l.columnIndices[p]];
      if (!next) continue;
      if (index && index != next) return UINT64_MAX;
      index = next;
    }
    return index;
  };
  // 中文：按定义序传递来源；不同来源一旦汇合，后续行便不能再按单一方向求解。
  // English: Propagate origins in definition order. A merge of distinct origins rules out an independent direction downstream.
  for (auto id : block.definitions) {
    const auto &d = l.definitions[id];
    const uint64_t index = source(d.row);
    if (index == UINT64_MAX) return false;
    origin[d.column] = index;
  }
  for (size_t i = 0; i < n; ++i)
    if (source(block.layout.rows[i]) != i + 1) return false;
  return true;
}

} // namespace marco::runtime::sundials::kinsol
#endif
