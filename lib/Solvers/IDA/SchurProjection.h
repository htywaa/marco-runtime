#ifndef MARCO_RUNTIME_IDA_SCHURPROJECTION_H
#define MARCO_RUNTIME_IDA_SCHURPROJECTION_H
#include "ActiveBlockResponses.h"
#include <cstdint>
#include <set>
#include <vector>
#include <type_traits>

namespace marco::runtime::sundials::ida {

// 中文：只在本组当前方向遍历内借用已完成的总响应。涉及不同分量的行必须按原键序重建列并集。
// Lives inside ONE group's ONE direction pass, after totalResponses has
// been completed. No coefficient, derivative or numeric Jacobian is cached.
// Columns of a component already include the true upstream closure. A row
// touching a different set must build its own union in original key order.
template<class Index> class SchurProjection {
public:
  struct Slot {
    Index column;
    const std::vector<double> *response;
    const ActiveBlockResponses::Column *block = nullptr;
  };
  std::vector<Slot> slots;
  template<class Group,class Flatten,class Blocks=std::nullptr_t>
  bool bind(const Group &group,std::set<uint64_t> &components,Flatten flatten,
            Blocks blocks=nullptr) {
    if (components.empty()) return false;
    if (components==previous) return true;
    previous.clear();
    slots.clear();
    auto append=[&](const auto &column) {
      if constexpr (!std::is_same_v<Blocks,std::nullptr_t>) if (blocks) {
        auto *sparse=blocks->find(group,column);
        if (!sparse) return false;
        slots.push_back({flatten(column),nullptr,sparse});
        return true;
      }
      auto it=group.totalResponses.find(column);
      if (it==group.totalResponses.end() || it->second.size()!=group.localScalars) return false;
      slots.push_back({flatten(column),&it->second});
      return true;
    };
    if (components.size()==1) {
      const auto it=group.componentOuterCouplingColumns.find(*components.begin());
      if (it==group.componentOuterCouplingColumns.end()) return false;
      // 中文：依赖传播已通过有序集合固定这里的列顺序。
      // This directory comes from an ordered set in dependency propagation.
      for (const auto &column:it->second) if (!append(column)) return false;
    } else {
      using Key=typename std::decay_t<decltype(group.totalResponses)>::key_type;
      std::set<Key> merged;
      for (auto component:components) {
        auto it=group.componentOuterCouplingColumns.find(component);
        if (it==group.componentOuterCouplingColumns.end()) return false;
        merged.insert(it->second.begin(),it->second.end());
      }
      for (const auto &column:merged) if (!append(column)) return false;
    }
    previous.swap(components);
    return true;
  }
private:
  std::set<uint64_t> previous;
};

} // namespace marco::runtime::sundials::ida
#endif
