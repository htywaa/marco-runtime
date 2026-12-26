#ifndef MARCO_RUNTIME_KINSOL_SPARSE_CONDITION_FACTORS_H
#define MARCO_RUNTIME_KINSOL_SPARSE_CONDITION_FACTORS_H

#include "marco/Runtime/Solvers/KINSOL/SparseNonlinearSystem.h"
#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstring>
#include <limits>

namespace marco::runtime::sundials::kinsol {

// One estimator owns the storage. The entries describe algebraic maps from
// an entire ordered, scaled CSC matrix to KLU factors. No trial, health
// result, derivative or accepted state is stored here.
// 中文：实例内只保留完整缩放矩阵的数学分解，不携带试探或健康结论。
struct SparseNonlinearSystem::ConditionFactors {
  using Index = sunindextype;
  struct Entry {
    sun_klu_common common{};
    sun_klu_symbolic *symbolic = nullptr;
    sun_klu_numeric *numeric = nullptr;
    std::vector<Index> ptr, row;
    std::vector<double> values;
    int rounding = -1;

    Entry() = default;
    Entry(const Entry &) = delete;
    Entry &operator=(const Entry &) = delete;
    ~Entry() { clear(); }
    void clear() {
      if (numeric)
        sun_klu_free_numeric(&numeric, &common);
      if (symbolic)
        sun_klu_free_symbolic(&symbolic, &common);
      std::vector<Index>().swap(ptr);
      std::vector<Index>().swap(row);
      std::vector<double>().swap(values);
    }
    bool matches(const ConditionFactors &a) const {
      return symbolic && ptr == a.ptr && row == a.row;
    }

    // 中文：新因子采用与 CSC 上新建 KLU 求解器相同的设置；复用符号顺序不能授权沿用旧数值主元。
    // Fresh KLU settings match a new SUNLinSol_KLU on CSC. Reusing
    // a symbolic order cannot authorize a stale numeric pivot sequence.
    bool prepare(ConditionFactors &a, bool keep) {
      if (!symbolic) {
        if (!sun_klu_defaults(&common))
          return false;
        common.ordering = SUNKLU_ORDERING_DEFAULT;
        symbolic = sun_klu_analyze(a.ptr.size() - 1, a.ptr.data(), a.row.data(),
                                   &common);
        if (!symbolic)
          return false;
        if (keep) {
          ptr = a.ptr;
          row = a.row;
        }
      }
      int mode = std::fegetround();
      if (numeric && mode == FE_TONEAREST && mode == rounding &&
          values.size() == a.values.size() &&
          !std::memcmp(values.data(), a.values.data(),
                       a.values.size() * sizeof(double)))
        return true;

      if (numeric)
        sun_klu_free_numeric(&numeric, &common);
      values.clear();
      // 中文：模式相同不足以复用主元；包括尺度在内的数值有一位变化也须重选主元。
      // Same sparsity is insufficient for a refactor here. Re-pivot on
      // ANY change in value, including a one-bit change of scale.
      numeric = sun_klu_factor(a.ptr.data(), a.row.data(), a.values.data(),
                               symbolic, &common);
      if (!numeric)
        return false;
      if (keep)
        values = a.values;
      rounding = mode;
      return true;
    }
  };
  std::vector<Index> ptr, row, cursor;
  std::vector<double> values;

  // 中文：复制前限制可选缓存大小；超限矩阵仍用临时因子执行相同的完整数值检验。
  // Bound optional retention before copying. Oversize matrices still get
  // the same full numerical test with temporary factors.
  static constexpr size_t limit = 2 * 1024 * 1024;
  std::array<Entry, 4> entries;
  size_t next = 0;

  bool estimate(double infinityNorm, ConditionEstimate &out) {
    out.sparseEstimator = true;
    const uint64_t size = ptr.size() - 1;
    const auto keyBytes =
        __uint128_t(ptr.size()) * sizeof(Index) +
        __uint128_t(row.size()) * (sizeof(Index) + sizeof(double));
    const bool keep = keyBytes <= limit && std::fegetround() == FE_TONEAREST;
    Entry temporary;
    Entry *slot = &temporary;
    if (keep) {
      for (auto &e : entries)
        if (e.matches(*this)) {
          slot = &e;
          break;
        }
      if (slot == &temporary) {
        slot = &entries[next];
        next = (next + 1) % entries.size();
        slot->clear();
      }
    }
    auto &factor = *slot;
    auto &common = factor.common;
    if (!factor.prepare(*this, keep)) {
      bool singular = common.status == KLU_SINGULAR;
      if (singular) {
        out.rank = common.numerical_rank < 0
                       ? 0
                       : static_cast<uint64_t>(common.numerical_rank);
        out.rankDeficient = true;
        out.oneNormCondition = std::numeric_limits<double>::infinity();
      }
      factor.clear();
      return singular;
    }

    // Always recompute both health checks, including on an exact factor hit.
    // 中文：即使完整矩阵逐位命中，也逐次执行倒条件数、条件数与秩门。
    common.rcond = 0;
    common.condest = 0;
    int reciprocal = sun_klu_rcond(factor.symbolic, factor.numeric, &common);
    int condition = sun_klu_condest(ptr.data(), values.data(), factor.symbolic,
                                    factor.numeric, &common);
    out.rank = common.numerical_rank < 0
                   ? size
                   : static_cast<uint64_t>(common.numerical_rank);
    out.reciprocalCondition = reciprocal ? common.rcond : 0;
    out.oneNormCondition =
        condition && std::isfinite(common.condest)
            ? common.condest
            : (common.rcond > 0 ? 1.0 / common.rcond
                                : std::numeric_limits<double>::infinity());
    double tolerance = 100 * std::numeric_limits<double>::epsilon() *
                       std::max(1.0, infinityNorm);
    out.rankDeficient =
        out.rank < size || !(out.reciprocalCondition > tolerance);
    // A small reciprocal condition does not invalidate a symbolic order.
    // Preserve the rejection above. Only the caller can act on it.
    // 中文：条件差仍原样上报。勿因本次健康判定丢弃已证的图排序。
    if (!reciprocal || !condition || common.status != KLU_OK ||
        out.rank < size || common.memusage + keyBytes > limit) {
      if (factor.numeric)
        sun_klu_free_numeric(&factor.numeric, &common);
      std::vector<double>().swap(factor.values);
      // A large numeric factor need not evict the much smaller symbolic
      // ordering. Measure just what remains, without its value vector.
      // 中文：数值分解超额后释放其数值，再按现存的结构与排列核算上限。
      const auto structure = keyBytes - values.size() * sizeof(double);
      if (common.memusage + structure > limit)
        factor.clear();
    }
    return true;
  }
};
} // namespace marco::runtime::sundials::kinsol
#endif
