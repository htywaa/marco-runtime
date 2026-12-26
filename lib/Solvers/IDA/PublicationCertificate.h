#ifndef MARCO_RUNTIME_IDA_PUBLICATIONCERTIFICATE_H
#define MARCO_RUNTIME_IDA_PUBLICATIONCERTIFICATE_H

#include "marco/Runtime/Solvers/IDA/ModelEventsV1.h"
#include "marco/Runtime/Solvers/IDA/Options.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace marco::runtime::sundials::ida {

// 中文：只有入口权重可以跨事务复用。残差、因子、补全结果与健康结论均须重新取得。
// Only entry weights outlive a transaction. Never cache F, a factor, a
// completion or a health verdict. Event-side equality is the registry's.
class PublicationCertificate {
  using Side = ModelEventsRegistryV1::State;
  uint64_t epoch = 0;
  Side side;
  std::vector<double> weights;
  bool valid = false;
  // 中文：尺度有效并不表示允许发表，调用者还须核对当前平滑区间与事件侧。
  // A certified scale is not itself permission to publish. Only the owner
  // can admit the current interior interpolation on the certified side.
  bool admitted = false;
public:
  void reset() { valid = admitted = false; }
  static double smoothLimit(double strict, double relative) {
    if (!(strict > 0) || !std::isfinite(strict) ||
        !(relative > 0) || !std::isfinite(relative))
      return 0;
    // 中文：先限制乘数再限制结果，不改积分或牛顿容差。
    // Bound the multiply as well as its result. No IDA or Newton option changes.
    return std::min(1e-6, std::max(strict, 4 * std::min(relative, 2.5e-7)));
  }
  void reserve(size_t rows, const Side &input) {
    weights.reserve(rows);
    side.truth.reserve(input.truth.size());
    side.active.reserve(input.active.size());
  }
  void certify(uint64_t version, const Side &input, const std::vector<double> &rows) {
    reset();
    if (rows.empty() || rows.size() > weights.capacity() ||
        input.truth.size() > side.truth.capacity() || input.active.size() > side.active.capacity() ||
        input.truth.size() != input.active.size() ||
        !std::all_of(rows.begin(), rows.end(), [](double s) {return s > 0 && std::isfinite(s);}))
      return;
    epoch = version;
    side.truth = input.truth;
    side.active = input.active;
    weights = rows;
    valid = true;
  }
  bool accepts(uint64_t version, const Side &input) const {
    return valid && epoch == version && input == side;
  }
  bool enter(double time, double start, uint64_t version, const Side &input,
             bool ordinary, bool force) {
    if (!ordinary || force || !(time > start) || time == 0 || !accepts(version, input))
      reset();
    admitted = valid;
    return admitted;
  }

  // 中文：再次解包可能覆盖变化的分量，必须先对实际送入残差的数组逐项核验。
  // All vectors have the point's frozen layout. Check the actual arrays passed
  // to the residual before any second unpack can overwrite a changed element.
  bool check(const std::vector<uint8_t> &states, const std::vector<uint8_t> &mask,
             const double *initial, const double *rates, const double *packed,
             const double *y, const double *yp, const double *f, double limit,
             double &norm) const {
    if (!admitted || !valid || states.size() != weights.size() || mask.size() != states.size() ||
        !(limit > 0) || !(limit <= 1e-6))
      return false;
    norm = 0;
    for (size_t i = 0; i < states.size(); ++i) {
      if (states[i] > 1 || mask[i] > 1 || (mask[i] && !states[i]) ||
          !std::isfinite(packed[i]) || !std::isfinite(y[i]) || !std::isfinite(yp[i]) ||
          !std::isfinite(f[i]) ||
          std::memcmp(states[i] ? y+i : yp+i, states[i] ? initial+i : rates+i, sizeof(double)) ||
          std::memcmp(states[i] ? yp+i : y+i, packed+i, sizeof(double)))
        return false;
      norm = std::max(norm, std::abs(f[i]) * weights[i]);
    }
    return norm <= limit;
  }
};
} // namespace marco::runtime::sundials::ida

#endif
