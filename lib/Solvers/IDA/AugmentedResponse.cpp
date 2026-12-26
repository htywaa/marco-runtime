// 中文：用实际稀疏分解约束隐式响应幅值，界无法成立时保留逐方向验证。
// English: Bound implicit responses using the actual sparse factors and retain per-direction checks if the bound cannot be established.
#include "AugmentedResponse.h"
#ifdef SUNDIALS_ENABLE
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>

namespace marco::runtime::sundials::ida {
namespace {
// The test uses the *actual* factors as an approximate inverse. It does
// not assume the KLU factorization is exact, or condest is an upper bound.
// 中文：显式包住分解误差，不能拿条件估计冒充上界。
using I = sunindextype;
struct Factors {
  sun_klu_symbolic *s = nullptr;
  sun_klu_numeric *n = nullptr;
  sun_klu_common control{};
  ~Factors() {
    if (n)
      sun_klu_free_numeric(&n, &control);
    if (s)
      sun_klu_free_symbolic(&s, &control);
  }
};

#if defined(SUNDIALS_INT64_T)
constexpr auto extract = klu_l_extract;
#else
constexpr auto extract = klu_extract;
#endif
} // namespace

void AugmentedResponse::Matrix::resize(Index n, Index count) {
  ptr.assign(n + 1, 0);
  row.resize(std::max<I>(1, count));
  value.resize(row.size());
}

bool AugmentedResponse::build(const Indices &rows, const Indices &columns,
                              const Vector &values) {
  reset();
  if (rows.size() < 2 || rows.size() > 1000001 || columns.size() > 8000000 ||
      rows[0] != 0 || rows.back() != columns.size() ||
      columns.size() != values.size())
    return false;
  const I n = rows.size() - 1, terms = columns.size();
  Matrix a;
  a.resize(n, terms);
  for (auto c : columns) {
    if (c >= uint64_t(n))
      return false;
    ++a.ptr[c + 1];
  }
  std::partial_sum(a.ptr.begin(), a.ptr.end(), a.ptr.begin());
  auto cursor = a.ptr;
  for (I i = 0; i < n; ++i) {
    if (rows[i + 1] < rows[i] || rows[i + 1] > columns.size())
      return false;
    for (auto k = rows[i]; k < rows[i + 1]; ++k) {
      if (!std::isfinite(values[k]))
        return false;
      auto pos = cursor[columns[k]]++;
      a.row[pos] = i;
      a.value[pos] = values[k];
    }
  }
  Factors f;
  if (!sun_klu_defaults(&f.control))
    return false;
  f.control.scale = 0;
  f.control.tol = 1.0;
  f.s = sun_klu_analyze(n, a.ptr.data(), a.row.data(), &f.control);
  if (!f.s)
    return false;
  f.n = sun_klu_factor(a.ptr.data(), a.row.data(), a.value.data(), f.s,
                       &f.control);
  const I limit = 24 * (n + terms);
  if (!f.n || f.control.status != KLU_OK || f.n->lnz > limit ||
      f.n->unz > limit || f.n->nzoff > terms || f.s->nblocks < 1 ||
      f.s->nblocks > n)
    return false;
  lower.resize(n, f.n->lnz);
  upper.resize(n, f.n->unz);
  off.resize(n, f.n->nzoff);
  p.resize(n);
  q.resize(n);
  blocks.resize(f.s->nblocks + 1);
  if (!extract(f.n, f.s, lower.ptr.data(), lower.row.data(), lower.value.data(),
               upper.ptr.data(), upper.row.data(), upper.value.data(),
               off.ptr.data(), off.row.data(), off.value.data(), p.data(),
               q.data(), nullptr, blocks.data(), &f.control))
    return false;
  if (blocks.front() != 0 || blocks.back() != n)
    return false;
  std::vector<I> inverse(n, -1), seen(n, -1);
  for (I j = 0; j < n; ++j) {
    if (p[j] < 0 || p[j] >= n || inverse[p[j]] >= 0 || q[j] < 0 || q[j] >= n ||
        seen[q[j]] >= 0)
      return false;
    inverse[p[j]] = j;
    seen[q[j]] = j;
  }

  // A(P,Q) = L U + F + E. Multiply sparse columns once, including every
  // fill term, and retain an outward bound on |E|. No dense inverse.
  // 中文：按真实置换检查每一列，保留误差的上包络，绝不形成稠密逆。
  error.resize(n, 0);
  error.row.clear();
  error.value.clear();
  pivots.assign(n, 0);
  Bound dot(n), magnitude(n);
  std::vector<I> touched;
  std::fill(seen.begin(), seen.end(), -1);
  I products = 0;
  constexpr auto eps = std::numeric_limits<long double>::epsilon();
  static_assert(std::numeric_limits<long double>::max_exponent >=
                std::numeric_limits<double>::max_exponent);
  for (I block = 0; block < f.s->nblocks; ++block) {
    const I first = blocks[block], end = blocks[block + 1];
    if (first < 0 || end <= first || end > n)
      return false;
    for (I j = first; j < end; ++j) {
      auto add = [&](I r, long double term) {
        if (seen[r] != j) {
          seen[r] = j;
          touched.push_back(r);
          dot[r] = magnitude[r] = 0;
        }
        dot[r] += term;
        magnitude[r] += std::abs(term);
      };
      for (I k = a.ptr[q[j]]; k < a.ptr[q[j] + 1]; ++k)
        add(inverse[a.row[k]], -a.value[k]);
      for (I k = off.ptr[j]; k < off.ptr[j + 1]; ++k) {
        if (off.row[k] < 0 || off.row[k] >= first)
          return false;
        add(off.row[k], off.value[k]);
      }
      unsigned units = 0;
      for (I k = lower.ptr[j]; k < lower.ptr[j + 1]; ++k) {
        if (lower.row[k] < j || lower.row[k] >= end)
          return false;
        if (lower.row[k] == j) {
          ++units;
          if (lower.value[k] != 1)
            return false;
        }
      }
      if (units != 1)
        return false;
      for (I k = upper.ptr[j]; k < upper.ptr[j + 1]; ++k) {
        I col = upper.row[k];
        if (col < first || col > j)
          return false;
        if (col == j)
          pivots[j] = std::abs(upper.value[k]);
        for (I z = lower.ptr[col]; z < lower.ptr[col + 1]; ++z) {
          if (++products > limit)
            return false;
          add(lower.row[z],
              static_cast<long double>(upper.value[k]) * lower.value[z]);
        }
      }
      if (!(pivots[j] > 0) || !std::isfinite(pivots[j]))
        return false;
      for (I i : touched) {
        if (error.row.size() >= size_t(limit))
          return false;
        // 中文：误差界计入至多 n 项乘积、两个附加项和一次转换。
        // At most n products, two further terms and one conversion.
        long double e = std::abs(dot[i]) + 8 * (n + 4) * eps * magnitude[i];
        if (!std::isfinite(e) || e >= std::numeric_limits<double>::max())
          return false;
        error.row.push_back(i);
        error.value.push_back(std::nextafter(double(e), INFINITY));
      }
      error.ptr[j + 1] = error.row.size();
      touched.clear();
    }
  }
  work.resize(n);
  trial.resize(n);
  originalRows = rows;
  originalColumns = columns;
  source = values;
  return true;
}

// Positive comparison solve B for M=LU+F. Use B(b + |E|h) < h to
// certify simultaneous enclosure for EVERY column with |rhs| <= b.
// 中文：按块反序传播，块内先 L 后 U。严格超解证明所有方向均在界内。
bool AugmentedResponse::compare(const Bound &rhs, const Bound *input) {
  const I n = p.size();
  const long double guard =
      1 + 16 * (n + 8) * std::numeric_limits<long double>::epsilon();
  for (I i = 0; i < n; ++i)
    work[i] = rhs[p[i]] + 1e-90L;
  auto scatter = [&](const Matrix &m, I j, long double value, bool skip) {
    for (I k = m.ptr[j]; k < m.ptr[j + 1]; ++k)
      if (!skip || m.row[k] != j)
        work[m.row[k]] += std::abs(m.value[k]) * value;
  };
  if (input)
    for (I j = 0; j < n; ++j)
      scatter(error, j, (*input)[j], false);
  for (I b = I(blocks.size()) - 1; b > 0; --b) {
    const I first = blocks[b - 1], last = blocks[b];
    for (I j = first; j < last; ++j) {
      work[j] *= guard;
      scatter(lower, j, work[j], true);
    }
    for (I j = last; j-- > first;) {
      work[j] = work[j] * guard / pivots[j];
      if (!std::isfinite(work[j]) || work[j] < 0)
        return false;
      scatter(upper, j, work[j], true);
      scatter(off, j, work[j], false);
    }
  }
  return true;
}

bool AugmentedResponse::enclose(const Indices &rows, const Indices &columns,
                                const Vector &values, const Bound &rhs,
                                Bound &result) {
  if (std::fegetround() != FE_TONEAREST || values.empty() ||
      rhs.size() + 1 != rows.size())
    return false;
  for (auto value : rhs)
    if (value < 0 || !std::isfinite(value))
      return false;
  if ((source.size() != values.size() || rows != originalRows ||
       columns != originalColumns ||
       std::memcmp(source.data(), values.data(),
                   values.size() * sizeof(double))) &&
      !build(rows, columns, values))
    return false;
  if (p.size() != rhs.size() || !compare(rhs, nullptr))
    return false;
  for (size_t i = 0; i < p.size(); ++i)
    trial[i] = 2 * work[i];
  for (unsigned pass = 0; pass < 4; ++pass) {
    if (!compare(rhs, &trial))
      return false;
    bool certified = true;
    for (size_t i = 0; i < p.size(); ++i)
      if (!(work[i] < trial[i])) {
        trial[i] = 2 * work[i];
        certified = false;
      }
    if (!certified)
      continue;
    result.resize(p.size());
    for (size_t i = 0; i < p.size(); ++i)
      result[q[i]] = trial[i];
    return true;
  }
  return false;
}
} // namespace marco::runtime::sundials::ida
#endif
