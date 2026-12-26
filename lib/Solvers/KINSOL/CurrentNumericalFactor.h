#ifndef MARCO_RUNTIME_CURRENT_NUMERICAL_FACTOR_H
#define MARCO_RUNTIME_CURRENT_NUMERICAL_FACTOR_H
#include "marco/Runtime/Solvers/KINSOL/SparseNonlinearSystem.h"
#include <cmath>

namespace marco::runtime::sundials::kinsol::current_factor {

// Every requested entry must be produced before the setup. Give KLU
// only the nonzero entries of this numerical matrix. No structural zeros
// are inferred. KINSOL keeps the original CSR for all other operations.
// 中文：临时数值矩阵只供本次分解。每次 setup 重读完整原矩阵、重做
// 符号分析，绝不把上一次的零当作结构事实或跳过回调。
// A sectioned all-callback block must retain the same numerical CSR order.
// 已限域的原全回调组同样去掉本次精确零，保留原有分解顺序及失败回退。
inline int setup(SUNLinearSolver solver, SUNMatrix matrix) {
  if (!matrix || SUNSparseMatrix_SparseType(matrix) != CSR_MAT)
    return SUNLS_ILL_INPUT;
  const auto n = SUNSparseMatrix_Rows(matrix);
  const auto count = SUNSparseMatrix_NNZ(matrix);
  if (n <= 0 || SUNSparseMatrix_Columns(matrix) != n ||
      count <= 0 || __uint128_t(n) * n < __uint128_t(count))
    return SUNLS_ILL_INPUT;
  auto fresh = [solver](SUNMatrix a) {
    int rc = SUNLinSol_KLUReInit(solver, a, SUNSparseMatrix_NNZ(a),
                                 SUNKLU_REINIT_PARTIAL);
    return rc == SUNLS_SUCCESS ? SUNLinSolSetup_KLU(solver, a) : rc;
  };
  auto *row = SUNSparseMatrix_IndexPointers(matrix);
  auto *col = SUNSparseMatrix_IndexValues(matrix);
  auto *value = SUNSparseMatrix_Data(matrix);
  if (!row || !col || !value) return SUNLS_ILL_INPUT;
  const bool dense = __uint128_t(n) * n == __uint128_t(count);
  if (row[0] || row[n] != count) return SUNLS_ILL_INPUT;
  for (sunindextype i = 0; i < n; ++i) {
    if (row[i] > row[i + 1] || row[i + 1] > count) return SUNLS_ILL_INPUT;
    if (dense && row[i] != i * n) return fresh(matrix);
  }
  sunindextype kept = 0;
  for (sunindextype i = 0; i < n; ++i) {
    for (auto p = row[i]; p < row[i+1]; ++p) {
      if (!std::isfinite(value[p])) return SUNLS_ILL_INPUT;
      if (col[p] < 0 || col[p] >= n) return SUNLS_ILL_INPUT;
      if ((dense && col[p] != p - row[i]) ||
          (p != row[i] && col[p - 1] >= col[p]))
        return fresh(matrix);
      kept += value[p] != 0;
    }
  }
  const __uint128_t bytes = __uint128_t(n+1) * sizeof(sunindextype) +
      __uint128_t(kept) * (sizeof(sunindextype) + sizeof(realtype));
  if (!kept || __uint128_t(kept) * 8 > __uint128_t(n) * n ||
      bytes > 16*1024*1024 || kept == count) return fresh(matrix);
#if SUNDIALS_VERSION_MAJOR >= 6
  auto view = SUNSparseMatrix(n, n, kept, CSR_MAT, matrix->sunctx);
#else
  auto view = SUNSparseMatrix(n, n, kept, CSR_MAT);
#endif
  if (!view) return fresh(matrix);
  auto *offsets = SUNSparseMatrix_IndexPointers(view);
  auto *indices = SUNSparseMatrix_IndexValues(view);
  auto *data = SUNSparseMatrix_Data(view);
  offsets[0] = 0;
  sunindextype q = 0;
  for (sunindextype i = 0; i < n; ++i) {
    for (auto p = row[i]; p < row[i+1]; ++p) {
      if (value[p] == 0) continue;
      indices[q] = col[p];
      data[q++] = value[p];
    }
    offsets[i+1] = q;
  }
  int status = fresh(view);
  SUNMatDestroy(view);
  // 中文：回退时恢复完整排序流程，并保留奇异矩阵的失败语义。
  // Preserve the complete ordering fallback, including singular failure.
  return status == SUNLS_SUCCESS ? status : fresh(matrix);
}

inline void attach(SUNLinearSolver solver, uint64_t n, uint64_t count,
                   bool sectioned = false) {
  if (n >= 512 && (__uint128_t(n) * n == count || sectioned) &&
      solver && solver->ops &&
      solver->ops->setup == SUNLinSolSetup_KLU)
    solver->ops->setup = setup;
}
} // namespace marco::runtime::sundials::kinsol::current_factor
#endif
