#pragma once
#include <algorithm>
#include <cmath>
#include <limits>

namespace marco::runtime::sundials::scaling {
// Weighted infinity operator norm of one physical row. Inactive structural
// zeros carry no scale. Never use a failing scale to accept a residual.
// 行尺度随整条方程同倍变化；零行无可逆尺度，保留原残差检查。
inline double inverseRowNorm(double norm) {
  if (norm == 0) return 1.;
  if (!(norm > 0) || !std::isfinite(norm)) return 0.;
  return 1. / std::max(norm, std::numeric_limits<double>::min());
}
// 中文：即使关闭缩放也须检查标称量，换算后再施加调用者指定的上限。
// English: Validate the nominal value even when scaling is off, then cap the resulting tolerance.
inline bool tolerance(double absolute, double nominal, bool enabled,
                      double &result, double ceiling = std::numeric_limits<double>::infinity()) {
  if (!(nominal > 0) || !std::isfinite(nominal)) return false;
  result = enabled ? absolute * nominal : absolute;
  if (!std::isfinite(result) || !(result > 0) || !(ceiling > 0)) return false;
  result = std::min(result, ceiling);
  return true;
}
} // namespace marco::runtime::sundials::scaling
