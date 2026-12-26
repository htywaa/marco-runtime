// 中文：由注册阶段给出的上界约束准备成本，算术溢出不能解释为零开销。
// English: Bound preparation by registration estimates. Overflow must never turn a large request into a free one.
#ifndef MARCO_RUNTIME_SOLVERS_IDA_PREPARATIONACCOUNTING_H
#define MARCO_RUNTIME_SOLVERS_IDA_PREPARATIONACCOUNTING_H

#include <cstddef>
#include <cstdint>
#include <limits>

namespace marco::runtime::sundials::ida {

/// 中文：必需准备的实例累计账本。请求界限来自注册的范围／尺寸／候选，
/// 不是可选优化额度。失败不退费，epoch改变不清零；真实分配失败单独传播。
/// English: Instance-cumulative accounting for required preparation. Bounds
/// come from registered ranges, sizes and candidates, never optional budgets.
/// Failed work is not refunded; epochs do not reset the owner. Allocation
/// failure remains a separate resource result.
class PreparationAccounting {
public:
  static bool multiply(uint64_t a, uint64_t b, uint64_t &result) {
    if (b && a > std::numeric_limits<uint64_t>::max() / b)
      return false;
    result = a * b;
    return true;
  }

  bool charge(uint64_t work, uint64_t bytes) {
    if (overflow || bytes > std::numeric_limits<size_t>::max() ||
        work > std::numeric_limits<uint64_t>::max() - totalWork ||
        bytes > std::numeric_limits<uint64_t>::max() - totalBytes) {
      overflow = true;
      return false;
    }
    totalWork += work;
    totalBytes += bytes;
    return true;
  }

  // 中文：事件配置搜索／推进保护保留原有有限控制界限，但它们不是可选
  // batch预算，也不随epoch或回滚重置。C2注册准备由实际闭包上界管理。
  // English: Preserve the existing finite control limits for event searches
  // and progress guards. They are not optional batch credits and never reset
  // on an epoch or rollback. C2 registration preparation uses closure bounds.
  bool chargeControl(uint64_t work, uint64_t bytes) {
    if (work > controlWork || bytes > controlBytes || !charge(work, bytes))
      return false;
    controlWork -= work;
    controlBytes -= bytes;
    return true;
  }

  uint64_t work() const { return totalWork; }
  uint64_t bytes() const { return totalBytes; }

private:
  uint64_t totalWork{0};
  uint64_t totalBytes{0};
  bool overflow{false};
  uint64_t controlWork{1000000}, controlBytes{16000000};
};

} // namespace marco::runtime::sundials::ida

#endif
