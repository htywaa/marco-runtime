// 中文：预算随实际稀疏工作量增长并设上限，避免大稀疏系统因固定配额失去基础计划。
// English: Scale bounded planning credits with actual sparse work so a fixed allowance does not rule out a base plan.
#pragma once
#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <cstdint>

namespace marco::runtime::sundials::ida::structured {
// 本次布局的保守计划和可选细化分账。实际行和 CSR 槽各计一次规模。
// Independent bounded allowances for the current layout, never per family.
struct BatchPlanQuota {
  uint64_t work, storage;
  static uint64_t limit(uint64_t normal) {
    const char *s = std::getenv("MARCO_IDA_BATCH_WORK_LIMIT");
    if (!s) return normal;
    const auto *end = s + std::strlen(s);
    uint64_t n = 0;
    auto result = std::from_chars(s, end, n);
    if (result.ec != std::errc{} || result.ptr != end) return 0;
    return std::min(n, uint64_t{1} << 30);
  }
  BatchPlanQuota(uint64_t rows, uint64_t entries, bool refine) {
    constexpr uint64_t cap = 1ULL << 23;
    auto scale = std::min(rows, cap) + std::min(entries, cap);
    work = limit(std::max<uint64_t>(1000000, scale * (refine ? 48 : 32)));
    storage = std::clamp<uint64_t>(scale * 160, 16000000,
                                   (refine ? 64 : 128) * 1024 * 1024);
  }
  // 中文：两个维度都能支付才扣账，拒绝一次申请不能耗尽后续族的额度。
  // English: Debit only when both costs fit. A rejected request must leave credits available to later families.
  bool pay(uint64_t w, uint64_t bytes = 0) {
    if (w > work || bytes > storage) return false;
    work -= w;
    storage -= bytes;
    return true;
  }
};
} // namespace marco::runtime::sundials::ida::structured
