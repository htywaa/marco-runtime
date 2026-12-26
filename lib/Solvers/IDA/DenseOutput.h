#ifndef MARCO_RUNTIME_IDA_DENSEOUTPUT_H
#define MARCO_RUNTIME_IDA_DENSEOUTPUT_H

#include <cfenv>
#include <cmath>
#include <cstdint>
#include <vector>

namespace marco::runtime::sundials::ida {
// 中文：仅记录本实例的一段平滑步。事件侧归端点检查点所有，区间本身不授予发表资格。
// Belongs to one instance and at most one accepted, smooth IDA interval.
// The endpoint checkpoint owns the event-side identity. A stored interval
// alone never authorizes a trial, a publication, or a nonlinear solve.
struct DenseOutputStep {
  double left = 0, right = 0;
  uint64_t basis = 0;
  bool ready = false;
  bool preparing = false;
  bool retry = false;

  // 中文：仅显式插值模式分配这两组值，位置由本代的联合代数布局决定。
  // Only explicit interpolated observers allocate these two arrays. Their
  // positions belong to the epoch's joint algebraic observation layout.
  std::vector<double> prior, current;
  bool observed = false;
  bool localChart = false;

  void reset() {
    ready = preparing = retry = observed = localChart = false;
    prior.clear();
    current.clear();
  }
  void advance(double time, uint64_t epoch) {
    if (ready && time == right && basis == epoch && !observed)
      prior.swap(current);
    else
      prior.clear();
    current.clear();
    ready = preparing = retry = localChart = false;
  }
  bool brackets(double time) const {
    return contains(time, right, basis) && !prior.empty() &&
           prior.size() == current.size();
  }
  static double blend(double a, double b, double theta) {
    if (theta == 0) return a;
    if (theta == 1) return b;
    // 中文：异号大数先加权再相加，避免差值溢出。
    // Do not overflow a difference between large opposite-signed values.
    if (std::signbit(a) != std::signbit(b))
      return (1 - theta) * a + theta * b;
    return theta <= 0.5 ? a + theta * (b - a)
                        : b + (1 - theta) * (a - b);
  }
  bool numericalMiss() { retry = true; return false; }
  void bind(double a, double b, uint64_t epoch) {
    if (a != right || basis != epoch || ready || observed) reset();
    current.clear();
    if (!(a < b) || !std::isfinite(a) || !std::isfinite(b) ||
        !std::isfinite(b - a) || std::fegetround() != FE_TONEAREST)
      return;
    left = a;
    right = b;
    basis = epoch;
    ready = true;
  }
  // 中文：只允许同一基和舍入模式下的开区间，避免端点绕过完整恢复。
  // English: Limit interpolation to the open interval in the same basis and rounding mode so endpoints keep their full recovery.
  bool contains(double t, double endpoint, uint64_t epoch) const {
    return ready && left < t && t < right && right == endpoint &&
           basis == epoch && std::fegetround() == FE_TONEAREST;
  }
};
} // namespace marco::runtime::sundials::ida

#endif
