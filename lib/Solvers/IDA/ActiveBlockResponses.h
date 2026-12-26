#pragma once
#include "../KINSOL/ComponentPartitionedClosure.h"
#include <algorithm>
#include <cstdint>
#include <vector>

namespace marco::runtime::sundials::ida {

// Owned by one invocation of the active layout. No numeric result is
// transported across a step, trial, rollback or change of basis.
// 本次装配内保留每个外部方向真正到达的连通分量，未达分量是齐次可逆块。
struct ActiveBlockResponses {
  struct Column {
    std::vector<std::pair<uint32_t, double>> entries;
    double at(uint64_t i) const {
      for (const auto &p : entries)
        if (p.first == i) return p.second;
      return 0;
    }
  };
  kinsol::ComponentPartitionedClosure factor;
  std::vector<Column> columns;
  bool eligible = false;
  bool active() const { return !columns.empty(); }

  // 中文：方向缺失表示绑定失败，不能与某个已绑定方向在未触及分量上的零响应混淆。
  // English: A missing direction is a binding error. Only a bound direction can have zero response in an untouched component.
  template<class Group, class Key>
  const Column *find(const Group &g, const Key &key) const {
    const auto &keys = g.outerCouplingColumns;
    auto it = std::lower_bound(keys.begin(), keys.end(), key);
    if (it == keys.end() || *it != key || keys.size() != columns.size())
      return nullptr;
    return &columns[it - keys.begin()];
  }
};
} // namespace marco::runtime::sundials::ida
