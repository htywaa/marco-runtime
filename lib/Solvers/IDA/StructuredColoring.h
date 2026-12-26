// 中文：坐标余数给出候选颜色，所需的无冲突条件由雅可比消费者决定。
// English: Coordinate residues propose colors. The Jacobian consumer determines which collisions must be excluded.
#pragma once

#include <array>
#include <cstdint>
#include <utility>
#include <vector>

namespace marco::runtime::sundials::ida::structured {

// Construction hint only. Interior residues separate a centre and its
// neighbours. Two additional digits separate both terminal planes. In Z/31
// the three sets { +/-1,...,+/-4 } times 1, 5 and 6 are disjoint. Thus
// offsets on different axes cannot collide for this stencil. The CSR, not
// this observation, decides validity for the actual equation.
// 内部三色区分中心及两邻点，另两色留给端面。不同轴上 1..4 的正负差
// 乘权后模 31 互斥。该性质只提供猜测，实际每行逐项验证，绝不丢弃孔洞。
struct Coloring {
  static constexpr unsigned span = 31;
  std::array<uint64_t, 3> extent{};
  unsigned rank = 0;
  bool valid(uint64_t columns) const {
    if (!columns || !rank || rank > extent.size()) return false;
    for (unsigned j = 0; j < rank; ++j) {
      if (!extent[j] || columns % extent[j]) return false;
      columns /= extent[j];
    }
    return columns == 1;
  }
  unsigned group(uint64_t col) const {
    constexpr unsigned w[] = {1, 5, 6};
    unsigned code = 0;
    for (auto j = rank; j-- > 0;) {
      const auto x = col % extent[j];
      col /= extent[j];
      unsigned digit = x == 0 ? 0 : x + 1 == extent[j] ? 4 : 1 + x % 3;
      code += w[j] * digit;
    }
    return code % span;
  }

  enum Result { Invalid, Miss, Ready };
  // A diagonal projection only needs each diagonal to be isolated from
  // the *other* entries of its row. The other entries may share a colour.
  // 对角投影只需主元不与同行其他项同色。端面单列，内部轴向交错。
  template <typename Rows>
  Result isolate(const Rows &rows, std::vector<uint8_t> &groups) const {
    if (!valid(rows.size())) return Miss;
    std::vector<uint8_t> ids(rows.size());
    for (uint64_t i=0;i<rows.size();++i) {
      unsigned color=0;
      uint64_t k=i;
      for (unsigned j=rank;j-- > 0;) {
        const auto x=k%extent[j];
        k/=extent[j];
        color += !x ? 0 : x+1==extent[j] ? 3 : 1+(x&1);
      }
      ids[i]=color%4;
    }
    for (uint64_t i=0;i<rows.size();++i) {
      bool seen=false;
      for (const auto &entry:rows[i]) {
        const auto col=uint64_t(entry.first);
        if (col>=rows.size()) return Invalid;
        if (col==i) {
          if (seen) return Invalid;
          seen=true;
        } else if (ids[col]==ids[i]) return Miss;
      }
      if (!seen) return Miss;
    }
    groups.swap(ids);
    return Ready;
  }
  // A single certified field spanning the actual row/column space. Pay
  // before traversing. All original CSR entries retain their own slots.
  // 仅处理同一变量覆盖全部标量列的单族。预付行目录和各次遍历；
  // 计入 vector 扩容峰值，验证失败时原计划完全不变。
  template <typename Rows, typename Plan, typename Pay>
  Result prepare(const Rows &rows, Plan &plan, Pay pay, const uint64_t &work,
                 const uint64_t &storage) const {
    const uint64_t n = rows.size();
    if (!valid(n) || n > UINT32_MAX || !pay(n, 0)) return Miss;
    uint64_t items = 0;
    for (const auto &row : rows) {
      if (row.empty() || row.size() > span) return Miss;
      items += row.size();
    }
    // 中文：有效性由实际行掩码决定，不能从预估建图成本推断。
    // The real row masks decide validity, not an estimate of graph cost.
    using List = std::vector<uint64_t>;
    using Locations = std::vector<std::pair<uint64_t, uint64_t>>;
    const auto bytes = span * (sizeof(List) + sizeof(Locations)) +
                       n * (1 + 3 * sizeof(uint64_t)) +
                       (2 * items + n) * sizeof(Locations::value_type);
    // 中文：采用候选前先留出原方向计算的工作区。
    // Reserve the original tangent workspace before activating the hint.
    if (work < n * (1 + rank) + items + 2 + span ||
        storage < bytes + 24 * n ||
        !pay(n * (1 + rank) + items + span, bytes))
      return Miss;
    std::vector<List> colors(span);
    std::vector<Locations> scatter(span);
    std::vector<uint8_t> ids(n);
    for (uint64_t c = 0; c < n; ++c)
      colors[ids[c] = group(c)].push_back(c);
    for (uint64_t r = 0; r < n; ++r) {
      uint32_t mask = 0;
      for (uint64_t i = 0; i < rows[r].size(); ++i) {
        const uint64_t col = rows[r][i].first;
        if (col >= n) return Invalid;
        auto bit = uint32_t(1) << ids[col];
        if (mask & bit) return Miss;
        mask |= bit;
        scatter[ids[col]].emplace_back(r, i);
      }
    }
    plan.colors = std::move(colors);
    plan.scatter = std::move(scatter);
    return Ready;
  }
};

} // namespace marco::runtime::sundials::ida::structured
