#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>

namespace marco::runtime::sundials::ida::integration {
// Private CSC of a fixed system. Negative ordinals mean EXACT zeros on the
// last assembly, never a declaration of structural sparsity. Retest on EVERY
// fill, including refreshes with a different IDA alpha. The full row CSR
// (constraint checks, requested point Jacobians, diagnostics) is untouched.
// 私有积分矩阵的空槽只是数值事实。每次装配核对；首次长出非零就永久
// 回到本基的完整 CSC，并在 KLU 下次 setup 前销毁旧排列与数值因子。
enum class Fill { Ready, Expand, Invalid };

template<class Rows, class Map, class Index>
bool map(const Rows &rows, Map &starts, Map &slots, Index *scratch, bool compact) {
  const size_t n=rows.size();
  std::fill(starts.begin(),starts.end(),0);
  size_t k=0;
  for (const auto &row:rows) {
    const bool wide=compact && row.size()>n/2;
    for (const auto &[col,x]:row) {
      if (col<0 || uint64_t(col)>=n || k>=slots.size()) return false;
      if (wide && x==0.) {
        slots[k++]=-1-col;
      } else {
        ++starts[col+1];
        slots[k++]=col;
      }
    }
  }
  if (k!=slots.size()) return false;
  std::partial_sum(starts.begin(),starts.end(),starts.begin());
  std::copy(starts.begin(),starts.end(),scratch);
  for (auto &pos:slots)
    if (pos>=0) pos=scratch[pos]++;
  return true;
}

// 中文：只有完整遍历通过才可使用装配结果。遇到遗漏的非零项须先恢复完整结构。
// English: Use a fill only after the full traversal succeeds. A newly nonzero entry requires restoring the full pattern.
template<class Rows, class Map, class Index, class Real>
Fill fill(const Rows &rows, const Map &starts, const Map &slots,
          Index *pointers, Index *indices, Real *values) {
  std::copy(starts.begin(),starts.end(),pointers);
  size_t k=0;
  for (size_t i=0;i<rows.size();++i) {
    for (const auto &[col,value]:rows[i]) {
      if (k>=slots.size() || col<0 || uint64_t(col)>=rows.size() || !std::isfinite(value))
        return Fill::Invalid;
      const auto slot=slots[k++];
      if (slot<0) {
        if (slot!=-1-col) return Fill::Invalid;
        if (value!=0.) return Fill::Expand;
      } else {
        if (slot<starts[col] || slot>=starts[col+1]) return Fill::Invalid;
        indices[slot]=i;
        values[slot]=value;
      }
    }
  }
  return k==slots.size() ? Fill::Ready : Fill::Invalid;
}
} // namespace marco::runtime::sundials::ida::integration
