// 中文：预条件器只在私有存储上排列方程、分解并回代，完整雅可比继续定义线性算子。
// English: Permute, factor and solve in private preconditioner storage. The full Jacobian continues to define the linear operator.
#include "KrylovFactor.h"
#include "KrylovVectors.h"

#ifdef SUNDIALS_ENABLE
#include "../SolverTiles.h"
#include <algorithm>
#include <cmath>
#include <numeric>

namespace marco::runtime::sundials::ida {

void KrylovFactor::allocate(Conditioning mode, uint64_t n, uint64_t entries,
                            uint64_t line) {
  ready = ordered = false;
  method = mode;
  count = n;
  width = 1;
  movedRows = 0;
  if (method == Conditioning::None) return;
  row.resize(n);
  inverse.resize(n);
  input.resize(n);
  if (method == Conditioning::Block) {
    width = std::clamp<uint64_t>(line, 1, 32);
    block.resize(n * width);
  } else if (method == Conditioning::Incomplete) {
    starts.resize(n + 1);
    diagonal.resize(n);
    sparse.resize(entries);
  }
}

bool KrylovFactor::order(const Rows &rows) {
  // In a general DAE equation order need not be the state order. Freeze
  // the first dominant permutation, never numerical factors across setups.
  // Use the natural order only when dominant choices collide. Actual pivots
  // are checked in either case. There are no synthetic diagonal entries.
  // DAE 的方程与未知量顺序可能不同。首个最大项置换仅用于排列，后续
  // setup 仍取新值重分解。非置换时只尝试原序，禁止人为补主元。
  std::fill(row.begin(), row.end(), count);
  bool unique = true;
  for (uint64_t i = 0; i < count; ++i) {
    uint64_t candidate = count;
    double peak = 0;
    for (const auto &[col, v] : rows[i]) {
      if (col < 0 || uint64_t(col) >= count || !std::isfinite(v)) return false;
      if (std::abs(v) > peak) {
        candidate = col;
        peak = std::abs(v);
      }
    }
    if (candidate == count) return false;
    unique &= row[candidate] == count;
    row[candidate] = i;
  }
  if (!unique) std::iota(row.begin(), row.end(), uint64_t{0});
  movedRows = 0;
  for (uint64_t i = 0; i < count; ++i) movedRows += row[i] != i;
  return true;
}

static bool invert(double x, double &inv) {
  if (!x || !std::isfinite(x)) return false;
  inv = 1. / x;
  return std::isfinite(inv) && inv != 0;
}

bool KrylovFactor::factorDiagonal(const std::vector<double> &values) {
  ready = ordered = false;
  if (method != Conditioning::Diagonal || !count || values.size() != count)
    return false;
  for (uint64_t i = 0; i < count; ++i) {
    row[i] = i;
    if (!invert(values[i],inverse[i])) return false;
  }
  movedRows = 0;
  ready = true;
  return true;
}

bool KrylovFactor::blockFactors(const Rows &rows) {
  std::fill(block.begin(), block.end(), 0.);
  for (uint64_t b = 0; b < count; b += width) {
    const auto end = std::min(count, b + width);
    for (auto i = b; i < end; ++i) {
      auto *a = &block[i * width];
      for (const auto &[col, v] : rows[row[i]])
        if (uint64_t(col) >= b && uint64_t(col) < end) a[col-b] = v;
      for (auto j = b; j < i; ++j) {
        if (!a[j-b]) continue;
        double multiplier = (a[j-b] *= inverse[j]);
        if (!std::isfinite(multiplier)) return false;
        const auto *pivot = &block[j * width];
        for (auto k = j + 1; k < end; ++k)
          a[k-b] -= multiplier * pivot[k-b];
      }
      if (!invert(a[i-b], inverse[i])) return false;
    }
  }
  return true;
}

// ILU(0) in sorted CSR. Only existing physical entries are updated.
// 保留原稀疏图，不生成填充项，不把舍弃的项写回 Jacobian。
bool KrylovFactor::incomplete(const Rows &rows) {
  uint64_t mark = 0;
  starts.front() = 0;
  for (uint64_t i = 0; i < count; ++i) {
    const auto &source = rows[row[i]];
    if (source.size() > sparse.size() - mark) return false;
    auto begin = sparse.begin() + mark;
    auto end = std::copy(source.begin(), source.end(), begin);
    mark += source.size();
    starts[i+1] = mark;
    auto byColumn = [](const Entry &a, const Entry &b) { return a.first < b.first; };
    if (!std::is_sorted(begin, end, byColumn)) std::sort(begin, end, byColumn);
    auto lower = begin;
    for (; lower != end && uint64_t(lower->first) < i; ++lower) {
      const uint64_t j = lower->first;
      const double m = (lower->second *= inverse[j]);
      if (!std::isfinite(m)) return false;
      if (!m) continue;
      auto destination = lower+1;
      for (auto p = diagonal[j]+1; p < starts[j+1]; ++p) {
        while (destination != end && destination->first < sparse[p].first)
          ++destination;
        if (destination == end) break;
        if (destination->first == sparse[p].first)
          destination->second -= m * sparse[p].second;
      }
    }
    if (lower == end || uint64_t(lower->first) != i ||
        !invert(lower->second,inverse[i])) return false;
    diagonal[i] = lower - sparse.begin();
  }
  return mark == sparse.size();
}

bool KrylovFactor::factor(const Rows &rows) {
  ready = false;
  if (!count || rows.size() != count || method == Conditioning::None) return false;
  if (!ordered && !order(rows)) return false;
  // A failed first factorization publishes neither order nor factors.
  // 任一非有限项使本次预条件失效，不带旧数值继续。
  for (uint64_t i = 0; i < count; ++i) {
    double d = 0;
    for (const auto &[col, value] : rows[row[i]]) {
      if (col < 0 || uint64_t(col) >= count || !std::isfinite(value)) return false;
      if (uint64_t(col) == i) d = value;
    }
    if (method == Conditioning::Diagonal && !invert(d,inverse[i])) return false;
  }
  if (method == Conditioning::Block && !blockFactors(rows)) return false;
  if (method == Conditioning::Incomplete && !incomplete(rows)) return false;
  ready = ordered = true;
  return true;
}

int KrylovFactor::solve(ThreadPool &pool, const double *r, double *out, bool vectorTeam) {
  if (!ready || !r || !out) return -1;
  if (r == out) {
    std::copy_n(r, count, input.begin());
    r = input.data();
  }
  if (method == Conditioning::Incomplete) {
    for (uint64_t i = 0; i < count; ++i) {
      double value = r[row[i]];
      for (uint64_t k = starts[i]; k < diagonal[i]; ++k)
        value -= sparse[k].second * out[sparse[k].first];
      out[i] = value;
    }
    for (uint64_t i = count; i-- > 0;) {
      double value = out[i];
      for (auto k = diagonal[i]+1; k < starts[i+1]; ++k)
        value -= sparse[k].second * out[sparse[k].first];
      out[i] = value * inverse[i];
      if (!std::isfinite(out[i])) return 1;
    }
    return 0;
  }
  const auto blocks = (count + width - 1) / width;
  unsigned workers = std::max<uint64_t>(1, std::min<uint64_t>(tiles::capacity(&pool),
                                                               count*width / 131072));
  if (vectorTeam && method==Conditioning::Diagonal)
    workers=std::min<uint64_t>(blocks,tiles::capacity(&pool));
  return tiles::run(pool, workers, blocks,
      [&](unsigned, uint64_t lo, uint64_t hi) {
        if (method == Conditioning::Diagonal) {
          for (auto i = lo; i < hi; ++i) {
            out[i] = r[row[i]] * inverse[i];
            if (!std::isfinite(out[i])) return 1;
          }
          return 0;
        }
        for (auto b = lo * width; b < hi * width; b += width) {
          auto end = std::min(count, b+width);
          for (auto i = b; i < end; ++i) {
            double value = r[row[i]];
            for (auto j = b; j < i; ++j) value -= block[i*width+j-b] * out[j];
            out[i] = value;
          }
          for (auto i = end; i-- > b;) {
            double value = out[i];
            for (auto j = i+1; j < end; ++j) value -= block[i*width+j-b] * out[j];
            out[i] = value * inverse[i];
            if (!std::isfinite(out[i])) return 1;
          }
        }
        return 0;
      }, vectorTeam ? vectors::schedule : nullptr);
}
} // namespace marco::runtime::sundials::ida
#endif
