// 中文：积分器使用私有的列压缩布局，原行目录仍供点求解和诊断使用。
// English: Keep a private column layout for integration, leaving the original row directory available for point solves and diagnostics.
#ifdef SUNDIALS_ENABLE

#include "marco/Runtime/Solvers/IDA/Instance.h"
#include "FixedTimeExecution.h"
#include "IntegrationPivot.h"
#include "AugmentedLinearSolver.h"
#include "IntegrationKrylov.h"
#include "IntegrationScatter.h"
#include <algorithm>
#include <limits>
#include <numeric>

namespace marco::runtime::sundials::ida {

bool writeJacobianRows(SUNMatrix matrix,
    const std::vector<std::vector<std::pair<sunindextype, double>>> &rows,
    uint64_t entries) {
  if (!matrix || SM_SPARSETYPE_S(matrix) != CSR_MAT ||
      SM_ROWS_S(matrix) < 0 || uint64_t(SM_ROWS_S(matrix)) != rows.size() ||
      SM_NNZ_S(matrix) < 0 || entries > uint64_t(SM_NNZ_S(matrix)))
    return false;
  auto *starts = SUNSparseMatrix_IndexPointers(matrix);
  auto *columns = SUNSparseMatrix_IndexValues(matrix);
  auto *values = SUNSparseMatrix_Data(matrix);
  uint64_t slot = 0;
  *starts++ = 0;
  for (const auto &row : rows) {
    if (row.size() > entries - slot) return false;
    for (const auto &[column, value] : row) {
      if (column < 0 || column >= SM_COLUMNS_S(matrix)) return false;
      columns[slot] = column;
      values[slot++] = value;
    }
    *starts++ = static_cast<sunindextype>(slot);
  }
  return slot == entries;
}

bool IDAInstance::createIntegrationLinearSolver() {
  if (!fixedTimeExecution) {
    if (!chargeRequiredPreparation(1, sizeof(FixedTimeExecution)))
      return false;
    fixedTimeExecution = std::make_unique<FixedTimeExecution>();
  }
  fixedTimeExecution->integrationColumnStarts.clear();
  fixedTimeExecution->integrationColumnSlots.clear();
  if (scalarEquationsNumber != scalarVariablesNumber ||
      scalarEquationsNumber >= std::numeric_limits<sunindextype>::max() ||
      nonZeroValuesNumber > std::numeric_limits<sunindextype>::max())
    return false;
  if (!IntegrationKrylov::configure(*this)) return false;
  if (fixedTimeExecution->krylov) return true;
  const auto size = static_cast<sunindextype>(scalarEquationsNumber);
  const auto nnz = static_cast<sunindextype>(nonZeroValuesNumber);
  // 中文：用列压缩矩阵直接分解原系统，避免转置分解的主元增长破坏牛顿修正。
  // KLU natively factors a column-compressed A. Supplying CSR makes its
  // adapter factor A-transpose and solve a transposed system. For strongly
  // coupled DAEs the resulting pivot growth can destroy the Newton update.
#if SUNDIALS_VERSION_MAJOR >= 6
  sparseMatrix = SUNSparseMatrix(size, size, nnz, CSC_MAT, ctx);
#else
  sparseMatrix = SUNSparseMatrix(size, size, nnz, CSC_MAT);
#endif
  if (!checkAllocation(static_cast<void *>(sparseMatrix), "SUNSparseMatrix"))
    return false;
#if SUNDIALS_VERSION_MAJOR >= 6
  linearSolver = SUNLinSol_KLU(variablesVector, sparseMatrix, ctx);
#else
  linearSolver = SUNLinSol_KLU(variablesVector, sparseMatrix);
#endif
  return checkAllocation(static_cast<void *>(linearSolver), "SUNLinSol_KLU") &&
         (constraintComponentExecutions.empty() ||
          (chargeRequiredPreparation(constraintComponentExecutions.size()) &&
           selectIntegrationPivot(linearSolver, constraintComponentExecutions))) &&
         AugmentedLinearSolver::attach(*this);
}

bool IDAInstance::writeIntegrationJacobian(SUNMatrix matrix) {
  if (!fixedTimeExecution || matrix != sparseMatrix ||
      SM_NNZ_S(matrix) < static_cast<sunindextype>(nonZeroValuesNumber))
    return false;
  const auto size = static_cast<sunindextype>(jacobianMatrixData.size());
  auto *pointers = SUNSparseMatrix_IndexPointers(matrix);
  auto *indices = SUNSparseMatrix_IndexValues(matrix);
  auto *values = SUNSparseMatrix_Data(matrix);
  auto &starts = fixedTimeExecution->integrationColumnStarts;
  auto &slots = fixedTimeExecution->integrationColumnSlots;
  if (starts.empty()) {
    const uint64_t length = uint64_t(size) + 1 + nonZeroValuesNumber;
    uint64_t bytes;
    if (!PreparationAccounting::multiply(length, sizeof(sunindextype), bytes) ||
        !chargeRequiredPreparation(length, bytes))
      return false;
    const bool compact = size>=1024 && nonZeroValuesNumber<uint64_t(size)*64 &&
        constraintComponents.empty() && constraintComponentExecutions.empty() &&
        constraintStateSets.empty() && !evaluatingBasisCandidate && !pendingBasisSwitch;
    std::vector<sunindextype> offsets(size + 1), positions(nonZeroValuesNumber);
    if (!integration::map(jacobianMatrixData,offsets,positions,pointers,compact))
      return false;
    starts.swap(offsets);
    slots.swap(positions);
  }
  auto refill=[&] {
    return integration::fill(jacobianMatrixData,starts,slots,pointers,indices,values);
  };
  auto status=refill();
  if (status!=integration::Fill::Expand)
    return status==integration::Fill::Ready;
  // Reuse the original full capacity. One bounded, charged promotion per
  // solver, never a symbolic refresh per trial or a retry on bad values.
  // 复用原分配。销毁旧因子并切回完整结构至多一次，不跳过非有限值。
  if (!chargeRequiredPreparation(uint64_t(size)+1+2*nonZeroValuesNumber) ||
      SUNLinSol_KLUReInit(linearSolver,matrix,nonZeroValuesNumber,SUNKLU_REINIT_PARTIAL)!=0 ||
      !integration::map(jacobianMatrixData,starts,slots,pointers,false))
    return false;
  return refill()==integration::Fill::Ready;
}

} // namespace marco::runtime::sundials::ida
#endif
