#pragma once
#ifdef SUNDIALS_ENABLE
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <sunlinsol/sunlinsol_klu.h>
#include <vector>

namespace marco::runtime::sundials::detail {
// Numerical mechanism shared by the integration border and a local closure.
// Matrix ownership and qualification stay with their respective callers.
// 中文：共享 CSC 数值算法，不共享试探、健康凭据或提交权限。
class BalancedKLU {
public:
  BalancedKLU() = default;
  BalancedKLU(const BalancedKLU &) = delete;
  BalancedKLU &operator=(const BalancedKLU &) = delete;
  ~BalancedKLU() {
    if (numeric)
      sun_klu_free_numeric(&numeric, &common);
    if (symbolic)
      sun_klu_free_symbolic(&symbolic, &common);
  }
  // 中文：均衡由本层负责，关闭库内二次缩放，遇到奇异主元立即停止。
  // English: Equilibration belongs to this layer. Disable library rescaling and stop on singular pivots.
  bool defaults() {
    if (!sun_klu_defaults(&common))
      return false;
    common.tol = 1.;
    common.ordering = 1; // COLAMD
    common.scale = 0;
    common.halt_if_singular = 1;
    return true;
  }
  static bool checkCorrection(const std::vector<sunindextype> &start,
                              const std::vector<sunindextype> &row,
                              const std::vector<double> &matrix,
                              const double *rhs, size_t outer,
                              const std::vector<double> &delta,
                              std::vector<long double> &residual,
                              std::vector<long double> &scale);

protected:
  using Index = sunindextype;
  using Vector = std::vector<double>;
  using Bound = std::vector<long double>;
  std::vector<Index> starts, row;
  Vector matrix, solution, scaled, rowscale, colscale, update;
  Bound residual, scale;
  sun_klu_common common{};
  sun_klu_symbolic *symbolic = nullptr;
  sun_klu_numeric *numeric = nullptr;
  uint64_t refine = 0;
  Index order() const { return static_cast<Index>(colscale.size()); }
  bool factor();
  bool equilibrate();
  template <class Accept>
  bool correct(const double *, Index, Accept);
#if defined(SUNDIALS_INT64_T)
  static constexpr auto solveKLU = klu_l_solve;
#else
  static constexpr auto solveKLU = klu_solve;
#endif
};
// Powers of two are exact. A column may combine tiny displacements and
// very large stiffnesses. Equilibrating rows first can suppress that column.
// 中文：先列后行，以 2 的幂缩放，不能静默剪掉任何非零或下溢项。
inline bool BalancedKLU::equilibrate() {
  std::fill(rowscale.begin(), rowscale.end(), 0);
  auto power = [](double x) {
    return std::ldexp(1., std::clamp(-std::ilogb(x), -1022, 1022));
  };
  for (Index j = 0; j < order(); ++j) {
    double peak = 0;
    for (Index k = starts[j]; k < starts[j + 1]; ++k)
      peak = std::max(peak, std::abs(matrix[k]));
    if (!(peak > 0) || !std::isfinite(peak))
      return false;
    colscale[j] = power(peak);
    for (Index k = starts[j]; k < starts[j + 1]; ++k) {
      auto &s = rowscale[row[k]];
      scaled[k] = matrix[k] * colscale[j];
      if (scaled[k] / colscale[j] != matrix[k])
        return false;
      s = std::max(s, std::abs(scaled[k]));
    }
  }
  for (double &s : rowscale) {
    if (!(s > 0) || !std::isfinite(s))
      return false;
    s = power(s);
  }
  for (size_t k = 0; k < scaled.size(); ++k) {
    auto v = scaled[k] * rowscale[row[k]];
    if (v / rowscale[row[k]] != scaled[k] || !std::isfinite(v))
      return false;
    scaled[k] = v;
  }
  return true;
}

inline bool BalancedKLU::factor() {
  if (!equilibrate())
    return false;
  if (!symbolic) {
    symbolic = sun_klu_analyze(order(), starts.data(), row.data(), &common);
    if (!symbolic)
      return false;
  }
  if (numeric)
    sun_klu_free_numeric(&numeric, &common);
  // Pivot on the actual trial. No reused numeric order when cj or the
  // physical matrix changes. A failed trial has not touched the Schur solver.
  // 中文：统一 CSC 一次分解，主元由当前完整系数选择。
  numeric = sun_klu_factor(starts.data(), row.data(), scaled.data(), symbolic,
                           &common);
  return numeric && common.status == KLU_OK &&
         sun_klu_rcond(symbolic, numeric, &common) && common.rcond > 0 &&
         std::isfinite(common.rcond) &&
         sun_klu_condest(starts.data(), scaled.data(), symbolic, numeric,
                         &common) &&
         common.condest > 0 && std::isfinite(common.condest) &&
         common.status == KLU_OK;
}

inline bool BalancedKLU::checkCorrection(const std::vector<Index> &start,
                                         const std::vector<Index> &rows,
                                         const Vector &values,
                                         const double *rhs, size_t outer,
                                         const Vector &delta, Bound &error,
                                         Bound &norm) {
  const size_t size = delta.size();
  if (!rhs || outer > size || start.size() != size + 1 ||
      rows.size() != values.size() || start.front() != 0 ||
      size_t(start.back()) != values.size() || error.size() != size ||
      norm.size() != size)
    return false;
  for (size_t i = 0; i < size; ++i) {
    error[i] = i < outer ? rhs[i] : 0;
    norm[i] = std::abs(error[i]);
  }
  for (size_t c = 0; c < size; ++c) {
    if (!std::isfinite(delta[c]) || start[c + 1] < start[c] ||
        size_t(start[c + 1]) > values.size())
      return false;
    for (Index k = start[c]; k < start[c + 1]; ++k) {
      if (size_t(rows[k]) >= size)
        return false;
      long double term = static_cast<long double>(values[k]) * delta[c];
      error[rows[k]] -= term;
      norm[rows[k]] += std::abs(term);
    }
  }
  // This is an additional linear residual test, not the nonlinear gate.
  // 中文：验证每条增广线性原行。原有非线性、发表、健康及回滚检查不变。
  constexpr auto eps = std::numeric_limits<double>::epsilon();
  constexpr auto tol = 4096 * eps;
  // A component whose entire dot product is below the floating-point
  // noise of the RHS cannot support an unscaled componentwise test.
  // 中文：仅线性修正的极微量行使用 eps 乘全局点积幅值作分母下限。
  const auto floor =
      size ? eps * (*std::max_element(norm.begin(), norm.end())) : 0;
  for (size_t i = 0; i < size; ++i)
    if (!std::isfinite(error[i]) || !std::isfinite(norm[i]) ||
        std::abs(error[i]) >
            tol * std::max(norm[i], floor) + std::numeric_limits<double>::min())
      return false;
  return true;
}

template <class Accept>
inline bool BalancedKLU::correct(const double *rhs, Index n, Accept accept) {
  std::fill(solution.begin(), solution.end(), 0);
  for (Index i = 0; i < order(); ++i)
    residual[i] = i < n ? rhs[i] : 0;
  for (unsigned pass = 0; pass < 4; ++pass) {
    if (pass)
      ++refine;
    for (Index i = 0; i < order(); ++i) {
      update[i] = double(residual[i] * rowscale[i]);
      if (!std::isfinite(update[i]))
        return false;
    }
    if (!solveKLU(symbolic, numeric, order(), 1, update.data(), &common) ||
        common.status != KLU_OK)
      return false;
    for (Index i = 0; i < order(); ++i) {
      solution[i] += update[i] * colscale[i];
      if (!std::isfinite(solution[i]))
        return false;
    }
    // Re-evaluate the original (unscaled) augmented rows after each solve.
    // 中文：每次回代均在原矩阵上核算残差。迭代改进不另作分解。
    if (checkCorrection(starts, row, matrix, rhs, n, solution, residual,
                        scale) &&
        accept(solution, pass))
      return true;
  }
  return false;
}

} // namespace marco::runtime::sundials::detail
#endif
