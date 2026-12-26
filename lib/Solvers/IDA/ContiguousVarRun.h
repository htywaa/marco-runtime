#pragma once
#include "marco/Runtime/Solvers/SUNDIALS/BoundVariable.h"

namespace marco::runtime::sundials::ida {
// DirectStorageV1 is validated on registration. Consume the current slot
// each time, never retain an address across instance or epoch changes.
// 已验证的逻辑盒仅在最外非单点轴以内各轴均满幅时才连续。
struct ContiguousVarRun {

  static double *origin(const DirectStorageV1 *slot, uint64_t count) {
    if (!slot || count < 2) return nullptr;
    uint64_t length = 1, first = 0;
    bool full = true;
    for (auto j = slot->rank; j-- > 0;) {
      auto &axis = slot->axis[j];
      if (!full && axis[2] != 1) return nullptr;
      full &= axis[2] == axis[0];
      length *= axis[2];
    }
    for (unsigned j = 0; j < slot->rank; ++j)
      first = first * slot->axis[j][0] + slot->axis[j][1];
    return length == count ? slot->base + first : nullptr;
  }
  // 中文：状态值与率必须同时通过连续性和不重叠检查，避免只更新其中一侧。
  // English: Check both state and rate runs for contiguity and disjointness before either side is updated.
  template<bool Into, class T>
  static bool transfer(T *y,T *yp,uint64_t n,const DirectStorageV1 *value,
                       bool state,const DirectStorageV1 *rate) {
    if constexpr (!std::is_same_v<double,T>) return false;
    auto *a=origin(value,n);
    auto *b=state ? origin(rate,n) : nullptr;
    if (!a || (state && !b)) return false;
    if (state) {
      const auto x=reinterpret_cast<uintptr_t>(a), z=reinterpret_cast<uintptr_t>(b);
      if ((x>z ? x-z : z-x)<n*sizeof(double)) return false;
    }
    if constexpr (Into) {
      std::copy_n(y,n,a);
      if (state) std::copy_n(yp,n,b);
    } else {
      std::copy_n(a,n,y);
      if (state) std::copy_n(b,n,yp);
    }
    return true;
  }
};
} // namespace marco::runtime::sundials::ida
