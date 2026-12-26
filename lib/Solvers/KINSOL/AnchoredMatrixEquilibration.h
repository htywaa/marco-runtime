#ifndef MARCO_RUNTIME_KINSOL_ANCHOREDMATRIXEQUILIBRATION_H
#define MARCO_RUNTIME_KINSOL_ANCHOREDMATRIXEQUILIBRATION_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace marco::runtime::sundials::kinsol {

// 中文：只建立固定参考坐标，不修改原矩阵、NLS停止范数或结构事实。
// 调用方先计费并分配尺度与列最大值；矩阵使用已认证的反馈CSR。
// 零行／列不补值，交由原秩检查；不可表示尺度直接失败，不裁切。
// Build reference coordinates only, without changing F/J, stopping norms or
// structural facts. The caller precharges the CSR traversals/scales/scratch.
// Zero rows/columns remain zero for the existing rank check. Unrepresentable
// scales fail rather than being clipped. No numeric factorization is cached.
template <typename Index>
inline bool equilibrateReferenceMatrix(
    uint64_t n, const std::vector<Index> &rows,
    const std::vector<Index> &columns, const std::vector<double> &matrix,
    std::vector<double> &variableScale, std::vector<double> &residualScale,
    std::vector<long double> &columnMaxima) {
  if (!n || rows.size()!=n+1 || rows.front()!=0 || rows.back()<0 ||
      static_cast<uint64_t>(rows.back())!=matrix.size() ||
      columns.size()!=matrix.size() || columnMaxima.size()!=n ||
      variableScale.size()!=n || residualScale.size()!=n)
    return false;
  // 中文：缩放与还原都要在双精度内可表示，扩展精度下的有限性不足以保证这一点。
  // English: Both scaling and its inverse must fit in double precision. Finiteness in extended precision alone is insufficient.
  auto representable = [](long double value) {
    double converted = static_cast<double>(value);
    return value > 0 && std::isfinite(value) && converted > 0 &&
           std::isfinite(converted) && std::isfinite(1.0 / converted);
  };
  for (uint64_t i=0;i<n;++i)
    if (!representable(variableScale[i]) || !representable(residualScale[i]))
      return false;
  std::fill(columnMaxima.begin(),columnMaxima.end(),0);
  // All column maxima use the original scales. Updating after this traversal
  // is identical to updating independent columns one at a time; max is not a
  // reassociated sum. Missing entries are proven zero by the caller.
  // 中文：列最大值均用更新前尺度，列间独立；不是重排归约，模式外零由调用方验证。
  for (uint64_t row=0;row<n;++row) {
    if (rows[row]<0 || rows[row]>rows[row+1] ||
        static_cast<uint64_t>(rows[row+1])>matrix.size()) return false;
    for (auto p=rows[row];p<rows[row+1];++p) {
      auto column=columns[p];
      if (column<0 || static_cast<uint64_t>(column)>=n ||
          (p>rows[row] && columns[p-1]>=column) || !std::isfinite(matrix[p]))
        return false;
      columnMaxima[column]=std::max(columnMaxima[column],
          std::abs(static_cast<long double>(matrix[p]))*
          residualScale[row]/variableScale[column]);
    }
  }
  for (uint64_t column = 0; column < n; ++column) {
    const auto maximum=columnMaxima[column];
    if (maximum == 0) continue;
    long double scale = variableScale[column] * maximum;
    if (!representable(scale)) return false;
    variableScale[column] = static_cast<double>(scale);
  }
  for (uint64_t row = 0; row < n; ++row) {
    long double maximum = 0;
    for (auto p=rows[row];p<rows[row+1];++p)
      maximum = std::max(maximum,
          std::abs(static_cast<long double>(matrix[p])) *
          residualScale[row] / variableScale[columns[p]]);
    if (maximum == 0) continue;
    long double scale = residualScale[row] / maximum;
    if (!representable(scale)) return false;
    residualScale[row] = static_cast<double>(scale);
  }
  return true;
}
} // namespace marco::runtime::sundials::kinsol
#endif
