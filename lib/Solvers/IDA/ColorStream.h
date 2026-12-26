// 中文：根据各场在真实行中的共现关系构造种子，单场可在填充行时直接验证。
// English: Derive seeds from field co-occurrence in actual rows. A single field can be checked as each row is filled.
#pragma once
#include "StructuredColoring.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace marco::runtime::sundials::ida::structured {

// One immutable field, covering the actual outer coordinates at epoch zero.
// No incident list, colour-to-entry scatter or baseline for a pure tangent.
// 中文：只支持覆盖当前整域的唯一纯方向族，沿原 CSR 访问验证每个实际列，
// 不复制列关联、每色散射位置和零方向工作向量。出现冲突即整体丢弃。
struct ColorStream {
  static_assert(Coloring::span < 32);
  std::vector<uint8_t> labels;
  uint32_t active = 0;
  bool ready() const { return !labels.empty(); }
  static uint64_t work(uint64_t n) { return 3 * n + Coloring::span; }
  static uint64_t storage(uint64_t n) {
    return n * (2 * sizeof(double) + sizeof(uint8_t)) + 256;
  }
  template <class Pay>
  bool prime(const Coloring &shape, uint64_t n, Pay pay) {
    if (ready() || n > UINT32_MAX || !shape.valid(n) ||
        !pay(work(n), storage(n)))
      return false;
    labels.resize(n);
    active = 0;
    for (uint64_t i = 0; i < n; ++i) {
      unsigned c = shape.group(i);
      labels[i] = uint8_t(c);
      active |= uint32_t(1) << c;
    }
    return true;
  }
  // Stream a family directly from the physical CSR. Colours are independent
  // across fields. Only active columns are seeded, never a rectangular hull.
  // 每个域独立编码，实际行上的任何冲突均回到通用着色，绝不发布部分计划。
  template<class Rows, class Shapes, class Offsets, class Plan, class Budget>
  static Coloring::Result partition(const Rows &rows, const Shapes &shapes,
                                    const Offsets &offsets, uint64_t first,
                                    uint64_t columns, Plan &plan, Budget &budget) {
    const uint64_t fields = plan.variables.size();
    if (!fields || fields > 32 || columns > UINT32_MAX ||
        !budget.pay(fields + plan.count, fields * (sizeof(Coloring) + 8)))
      return Coloring::Miss;
    if (first > rows.size() || plan.count > rows.size()-first)
      return Coloring::Invalid;
    std::vector<Coloring> patterns(fields);
    for (size_t f=0; f<fields; ++f) {
      auto v = plan.variables[f];
      if (v >= shapes.size() || v+1 >= offsets.size()) return Coloring::Invalid;
      auto &pattern = patterns[f];
      pattern.rank = shapes[v].rank();
      if (!pattern.rank || pattern.rank>3) return Coloring::Miss;
      std::copy(shapes[v].begin(),shapes[v].end(),pattern.extent.begin());
    }
    uint64_t items=0, pairs=0;
    for (uint64_t r=0;r<plan.count;++r) {
      const auto width=rows[first+r].size();
      if (!width || width>fields*Coloring::span) return Coloring::Miss;
      items+=width;
      pairs+=width*width;
    }
    const auto slots=fields*Coloring::span;
    if (slots>128 || !budget.pay(2*slots*slots + pairs + (fields*2 + 11)*items,
                               slots*slots + slots*96 + items*64 + columns))
      return Coloring::Miss;
    std::vector<uint8_t> conflicts(slots*slots), seen(columns);
    std::vector<int> number(slots,-1);
    std::vector<int64_t> last(slots,-1);
    std::array<unsigned,128> rowCodes{};
    decltype(plan.scatter) scatter;
    decltype(plan.colors) colors;
    scatter.reserve(slots);
    colors.reserve(slots);
    for (uint64_t r=0;r<plan.count;++r) {
      const auto &row=rows[first+r];
      for (size_t j=0;j<row.size();++j) {
        uint64_t col=row[j].first;
        if (col>=columns) return Coloring::Invalid;
        unsigned f=0;
        for (;f<fields;++f) {
          auto v=plan.variables[f];
          if (col>=offsets[v] && col<offsets[v+1]) break;
        }
        if (f==fields) return Coloring::Miss;
        auto code=f*Coloring::span + patterns[f].group(col-offsets[plan.variables[f]]);
        if (last[code]==int64_t(r)) return Coloring::Miss;
        last[code]=r;
        rowCodes[j]=code;
        for (size_t k=0; k<j; ++k) {
          conflicts[rowCodes[k]*slots+code]=1;
          conflicts[code*slots+rowCodes[k]]=1;
        }
      }
    }
    // Coalesce only colours that never co-occurred on any actual row.
    // 实际行从未共现的模色才可合并，第二遍仅写入已证实的方向及散射。
    for (size_t code=0;code<slots;++code) {
      if (last[code]<0) continue;
      std::array<bool,128> used{};
      for (size_t k=0;k<code;++k)
        if (conflicts[code*slots+k]) used[number[k]]=true;
      number[code]=0;
      while (used[number[code]]) ++number[code];
      if (number[code]==int(colors.size())) {
          number[code]=colors.size();
          colors.emplace_back();
          scatter.emplace_back();
        }
    }
    for (uint64_t r=0;r<plan.count;++r) {
      const auto &row=rows[first+r];
      for (size_t j=0;j<row.size();++j) {
        uint64_t col=row[j].first;
        unsigned f=0;
        while (f<fields && !(col>=offsets[plan.variables[f]] &&
                             col<offsets[plan.variables[f]+1])) ++f;
        if (f==fields) return Coloring::Invalid;
        auto code=f*Coloring::span + patterns[f].group(col-offsets[plan.variables[f]]);
        if (!seen[col]) colors[number[code]].push_back(col);
        seen[col]=1;
        scatter[number[code]].emplace_back(r,j);
      }
    }
    plan.colors=std::move(colors);
    plan.scatter=std::move(scatter);
    return Coloring::Ready;
  }

  void reject() {
    labels.clear();
    active = 0;
  }

  // Consume the column as its mandatory physical slot is formed. Each
  // row occupies one mask, with at most span (31) successful bit inserts.
  // 中文：每行只需要一个掩码，命中同色或过宽立即放弃整族，不近似覆盖。
  bool insert(uint64_t column, uint32_t &mask) {
    if (column >= labels.size())
      return false;
    const uint32_t bit = uint32_t(1) << labels[column];
    if (mask & bit)
      reject();
    else
      mask |= bit;
    return true;
  }

  template <class Rows, class Eval>
  int apply(Rows &rows, std::vector<double> &direction,
            std::vector<double> &values, Eval evaluate) const {
    const auto n = labels.size();
    if (!n || rows.size() != n || direction.size() != n || values.size() != n)
      return -1;
    // Numerical application only. Every consumer sees the same sorted
    // physical CSR, including rows on which a direction contributes zero.
    // 中文：全 J 按需执行，方向槽在失败时也清零。Krylov Jv 直接用传入向量。
    struct Clear {
      std::vector<double> &d;
      ~Clear() { std::fill(d.begin(), d.end(), 0.); }
    } clear{direction};
    for (uint32_t mask = active; mask; mask &= mask - 1) {
      const unsigned c = unsigned(__builtin_ctz(mask));
      for (size_t i = 0; i < n; ++i)
        direction[i] = labels[i] == c;
      if (int result = evaluate(values.data(), false))
        return result;
      for (size_t i = 0; i < n; ++i) {
        for (auto &[col, value] : rows[i]) {
          if (uint64_t(col) >= n)
            return -1;
          if (labels[col] == c)
            value = values[i];
        }
      }
    }
    return 0;
  }
};
} // namespace marco::runtime::sundials::ida::structured
