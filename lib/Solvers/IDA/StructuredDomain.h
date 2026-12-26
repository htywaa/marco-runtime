#pragma once
#include "marco/Runtime/Solvers/IDA/StructuredKernelABI.h"
#include <array>
#include <cstdint>

namespace marco::runtime::sundials::ida::structured {
// Non-owning metadata. The existing descriptor is the only source of box
// coordinates. Standard flattened arrays do not imply a physical location.
// 维度来自真实核域。普通数组默认未知场位置，不由形状或变量名猜物理角色。
enum class Placement : uint8_t { Unspecified, Node, Cell, Face };

struct FieldSite {
  Placement location = Placement::Unspecified;
  uint8_t axis = 0;
  uint8_t low = 0, high = 0;  // axis masks of touched boundary faces
  uint32_t interfaceId = 0;
  int8_t orientation = 0;

  bool valid(uint32_t rank) const noexcept {
    if (rank < 1 || rank > 3 || ((low | high) >> rank)) return false;
    if (location != Placement::Node && location != Placement::Cell &&
        location != Placement::Face && location != Placement::Unspecified) return false;
    if (location == Placement::Face ? axis >= rank : axis != 0) return false;
    if (!interfaceId) return orientation == 0;
    return location != Placement::Unspecified && (low || high) &&
           (orientation == -1 || orientation == 1);
  }
  // Orientation only. Never use this test to infer coincident coordinates
  // or to merge unknowns. The actual gather owns the interface map.
  // 同一界面号和反向只说明方向，不能借此合并坐标或跳过真实接头映射。
  bool opposed(const FieldSite &other) const noexcept {
    return interfaceId && interfaceId == other.interfaceId && orientation &&
           orientation == -other.orientation;
  }
};

// 中文：逻辑轴长度取自带步长的区间，只有完整体积可表示时才能安全切片。
// English: Derive axis lengths from strided intervals. Tiling requires a representable full volume.
struct StructuredDomain {
  const MarcoRangeKernelDesc &descriptor;
  bool extents(int64_t &count, std::array<int64_t,3> *axes = nullptr) const noexcept {
    const auto &d=descriptor;
    if (!d.rank || d.rank>3) return false;
    count=1;
    for (unsigned i=0;i<d.rank;++i) {
      const __int128 n=__int128(d.upper[i])-d.lower[i];
      if (n<=0 || d.step[i]<=0) return false;
      const __int128 size=1+(n-1)/d.step[i];
      if (size>INT64_MAX/count) return false;
      if (axes) (*axes)[i]=int64_t(size);
      count*=int64_t(size);
    }
    return true;
  }
};
} // namespace marco::runtime::sundials::ida::structured
