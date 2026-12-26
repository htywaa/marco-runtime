#ifndef MARCO_RUNTIME_IDA_STOREDAFFINEROW_H
#define MARCO_RUNTIME_IDA_STOREDAFFINEROW_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace marco::runtime::sundials::ida {
// One square stored system, one candidate. Do not include fixed exterior
// coordinates, old warm starts or a previous defect-correction candidate.
// 只在当前候选的求解子空间内取范数。每次候选、方向或恢复变化后重建。
struct StoredAffineScale {
  double x = 0, b = 0;

  bool include(double value, double rhs) {
    if (!std::isfinite(value) || !std::isfinite(rhs))
      return false;
    x = std::max(x, std::abs(value));
    b = std::max(b, std::abs(rhs));
    return true;
  }
};

// Keep the ordinary-double evaluation order. The floor enters the scale,
// not the tolerance. In particular it is multiplied by gamma, not added to F.
// 保留原双精度求和顺序。只给行尺度设精度相关下限，原 F 和物理门不变。
template <class Entry>
const char *checkStoredAffineRow(double rhs, uint64_t count, Entry entry,
                                 const StoredAffineScale &scale, double &errorBound) {
  constexpr double unit = std::numeric_limits<double>::epsilon() / 2;
  constexpr double normal = std::numeric_limits<double>::min();
  constexpr double floorFactor = 64 * unit;
  const double operations = 2 * double(count) + 2;
  const double ku = operations * unit;
  if (!(ku < 0.5) || !std::isfinite(rhs) || !std::isfinite(scale.x) ||
      !std::isfinite(scale.b) || !(scale.b >= std::abs(rhs)) || !(scale.x >= 0))
    return "source-affine error bound unavailable";

  double sum = 0, magnitude = std::abs(rhs), maxA = 0;
  bool tiny = magnitude > 0 && magnitude < normal;
  // 中文：用与存储行相同的列顺序核验解，同时记录舍入到零的非零乘积。
  // English: Validate in stored column order and detect nonzero products that round to zero.
  for (uint64_t i = 0; i < count; ++i) {
    const auto [a, x] = entry(i);
    const double product = a * x;
    if (!std::isfinite(product) || !(std::abs(x) <= scale.x))
      return "nonfinite or unbound source-affine product";
    maxA = std::max(maxA, std::abs(a));
    tiny |= (product == 0 && a != 0 && x != 0) ||
            (product != 0 && std::abs(product) < normal);
    sum += product;
    magnitude += std::abs(product);
    tiny |= sum != 0 && std::abs(sum) < normal;
  }
  const double residual = std::abs(sum - rhs);
  if (!std::isfinite(magnitude) || !std::isfinite(residual))
    return "source-affine error bound unavailable";
  tiny |= residual != 0 && residual < normal;

  // Scale the larger operand first to avoid avoidable over/underflow.
  // 先缩放大因子。尺度仍溢出时拒绝，绝不把无穷大当作可用的界。
  const double axFloor = (std::max(maxA, scale.x) * floorFactor) *
                         std::min(maxA, scale.x);
  const double gamma = ku / (1 - ku);
  const double bound = gamma * std::max({magnitude, axFloor, scale.b * floorFactor});
  if (!std::isfinite(bound))
    return "source-affine error bound unavailable";
  if (tiny) {
    // Cover rounding even when a nonzero product rounded to zero. If the
    // entire system is subnormal there is no independent scale to justify it.
    // 包含舍入到零的乘积误差。若整块都是次正规数，则没有独立尺度可用。
    const double loss = operations * std::numeric_limits<double>::denorm_min();
    if (!(magnitude < normal / unit && bound >= loss && residual <= bound - loss))
      return "source-affine underflow bound unavailable";
  }
  if (residual > bound)
    return "source-affine backward error not met";
  if (magnitude > 0 || tiny)
    errorBound = std::max(errorBound, 2 * gamma / (1 - gamma));
  return nullptr;
}
} // namespace marco::runtime::sundials::ida
#endif
