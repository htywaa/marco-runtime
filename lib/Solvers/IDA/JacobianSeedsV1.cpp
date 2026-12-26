// 中文：独立方向沿用原登记的行列身份，冻结后才能访问按索引排列的权重。
// English: Independent directions retain registered row and column identities. Indexed weight evaluation requires a frozen binding.
#include "marco/Runtime/Solvers/IDA/Instance.h"

#ifdef SUNDIALS_ENABLE
#include <cmath>
#include <iostream>
#include <new>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace marco::runtime::sundials::ida {
int IDAInstance::evaluatePointJacobianEntry(Equation equation,
    const JacobianColumn &column, const int64_t *indices, realtype time,
    const uint64_t *seeds, uint64_t seedCount, double &result) const {
  if (!jacobianRegistrationValid || equation >= jacobianFunctions.size() ||
      column.first >= jacobianFunctions[equation].size() ||
      isLocalVariable(column.first))
    return MARCO_IDA_SEEDS_V1_BINDING;
  const auto &original = jacobianFunctions[equation][column.first];
  if (!original.first || seedCount != original.second.size())
    return MARCO_IDA_SEEDS_V1_BINDING;
  // The actual registration owns the role. Missing state capability is an
  // error, never a zero rate or a numerical difference of two old callbacks.
  // 中文：真实注册决定角色；缺失状态能力不能置零或用两个旧回调相减。
  if (stateVariablesMapping.count(column.first)) {
    const double valueWeight = 0, rateWeight = 1;
    return evaluateJacobianSeedsV1(equation, column.first, time, 1,
        indices, equationRanges[equation].size(), column.second.data(),
        variablesDimensions[column.first].rank(), &valueWeight, &rateWeight, 1,
        memoryPoolId, seeds, seedCount, &result, 1);
  }
  try {
    result = original.first(time, indices, column.second.data(), 0,
                            memoryPoolId, seeds);
    return std::isfinite(result) ? MARCO_IDA_SEEDS_V1_SUCCESS
                                 : MARCO_IDA_SEEDS_V1_CALLBACK;
  } catch (...) { return MARCO_IDA_SEEDS_V1_CALLBACK; }
}

int32_t IDAInstance::bindJacobianSeedsV1(Equation equation, Variable variable,
    const void *legacy, MarcoIDASeededJacobianV1 evaluate,
    MarcoIDAIndexedJacobianV1 indexed) {
  if (equation >= equationRanges.size() || variable >= variablesDimensions.size() ||
      equation >= jacobianFunctions.size() || variable >= jacobianFunctions[equation].size()) {
    jacobianRegistrationValid = false;
    return MARCO_IDA_SEEDS_V1_BINDING;
  }
  MarcoIDAJacobianSeedsV1 description{1, sizeof(MarcoIDAJacobianSeedsV1),
      equationRanges[equation].size(), variablesDimensions[variable].rank(),
      jacobianFunctions[equation][variable].second.size(), legacy, evaluate, indexed};
  return registerJacobianSeedsV1(equation, variable, description);
}

int32_t IDAInstance::registerJacobianSeedsV1(
    Equation equation, Variable variable, const MarcoIDAJacobianSeedsV1 &d) {
  auto reject = [&](int32_t status) { jacobianRegistrationValid = false; return status; };
  if (d.version != 1 || d.descriptorBytes != sizeof(d))
    return reject(MARCO_IDA_SEEDS_V1_VERSION);
  if (initialized || !jacobianRegistrationValid ||
      equation >= equationRanges.size() || variable >= variablesDimensions.size() ||
      equation >= jacobianFunctions.size() || variable >= jacobianFunctions[equation].size() ||
      jacobianFunctions[equation].independentSeedsFrozen ||
      !d.evaluate || !d.evaluateIndexed || !d.legacyJacobian ||
      d.equationRank != equationRanges[equation].size() ||
      d.variableRank != variablesDimensions[variable].rank() ||
      d.legacyJacobian != reinterpret_cast<const void *>(jacobianFunctions[equation][variable].first) ||
      d.seedCount != jacobianFunctions[equation][variable].second.size() ||
      jacobianFunctions[equation].independentSeeds.count(variable))
    return reject(MARCO_IDA_SEEDS_V1_BINDING);
  auto &directory = jacobianFunctions[equation].independentSeeds;
  using Entry = std::remove_reference_t<decltype(directory)>::value_type;
  if (!chargeRequiredPreparation(1, sizeof(Entry) + 3 * sizeof(void *)))
    return reject(MARCO_IDA_SEEDS_V1_RESOURCE);
  try {
    directory.emplace(variable, d);
    return MARCO_IDA_SEEDS_V1_SUCCESS;
  } catch (const std::bad_alloc &) {
    return reject(MARCO_IDA_SEEDS_V1_RESOURCE);
  }
}

bool IDAInstance::validateJacobianSeedRegistrations() {
  for (Equation equation = 0; equation < jacobianFunctions.size(); ++equation) {
    auto &row = jacobianFunctions[equation];
    row.independentSeedsFrozen = true;
    for (const auto &[variable, d] : row.independentSeeds) {
      if (variable >= row.size() ||
          equation >= equationRanges.size() || variable >= variablesDimensions.size() ||
          d.equationRank != equationRanges[equation].size() ||
          d.variableRank != variablesDimensions[variable].rank() ||
          d.legacyJacobian != reinterpret_cast<const void *>(row[variable].first) ||
          d.seedCount != row[variable].second.size())
        jacobianRegistrationValid = false;
    }
  }
  if (!jacobianRegistrationValid)
    std::cerr << "[IDA] invalid or stale Jacobian registration\n";
  return jacobianRegistrationValid;
}

// 中文：先按登记秩验算索引表长度，再访问任何行，避免截断输入造成部分求值。
// English: Check index table lengths against registered ranks before visiting any row so truncated input cannot trigger a partial evaluation.
int32_t IDAInstance::evaluateJacobianSeedsV1(
    Equation equation, Variable variable, double time, uint64_t count,
    const int64_t *equationIndices, uint64_t equationIndexCount,
    const uint64_t *variableIndices, uint64_t variableIndexCount,
    const double *valueWeights, const double *rateWeights, uint64_t weightCount,
    uint64_t pool, const uint64_t *seeds, uint64_t seedCount,
    double *output, uint64_t outputCount) const {
  if (!jacobianRegistrationValid || equation >= jacobianFunctions.size() ||
      !jacobianFunctions[equation].independentSeedsFrozen || !std::isfinite(time))
    return MARCO_IDA_SEEDS_V1_BINDING;
  const auto &directory = jacobianFunctions[equation].independentSeeds;
  auto found = directory.find(variable);
  if (found == directory.end()) return MARCO_IDA_SEEDS_V1_BINDING;
  const auto &d = found->second;
  uint64_t eqCount, varCount, bytes;
  if (!PreparationAccounting::multiply(count, d.equationRank, eqCount) ||
      !PreparationAccounting::multiply(count, d.variableRank, varCount) ||
      !PreparationAccounting::multiply(count, sizeof(double), bytes) ||
      bytes > std::numeric_limits<size_t>::max() ||
      !PreparationAccounting::multiply(eqCount, sizeof(int64_t), bytes) ||
      bytes > std::numeric_limits<size_t>::max() ||
      !PreparationAccounting::multiply(varCount, sizeof(uint64_t), bytes) ||
      bytes > std::numeric_limits<size_t>::max())
    return MARCO_IDA_SEEDS_V1_RESOURCE;
  if (eqCount != equationIndexCount || varCount != variableIndexCount ||
      count != weightCount || count != outputCount || seedCount != d.seedCount ||
      (eqCount && !equationIndices) || (varCount && !variableIndices) ||
      (count && (!valueWeights || !rateWeights || !output)) || (count && seedCount && !seeds))
    return MARCO_IDA_SEEDS_V1_BINDING;
  for (uint64_t row = 0; row < count; ++row) {
    if (!std::isfinite(valueWeights[row]) || !std::isfinite(rateWeights[row]))
      return MARCO_IDA_SEEDS_V1_BINDING;
    for (uint64_t axis = 0; axis < d.equationRank; ++axis) {
      int64_t i = equationIndices[row * d.equationRank + axis];
      if (i < equationRanges[equation][axis].begin || i >= equationRanges[equation][axis].end)
        return MARCO_IDA_SEEDS_V1_BINDING;
    }
    for (uint64_t axis = 0; axis < d.variableRank; ++axis)
      if (variableIndices[row * d.variableRank + axis] >= variablesDimensions[variable][axis])
        return MARCO_IDA_SEEDS_V1_BINDING;
  }
  if (!count) return MARCO_IDA_SEEDS_V1_SUCCESS;
  try {
    int32_t status = d.evaluateIndexed(time, count, equationIndices, d.equationRank,
        variableIndices, d.variableRank, valueWeights, rateWeights, pool, seeds, output);
    if (status) return status;
    for (uint64_t i = 0; i < count; ++i)
      if (!std::isfinite(output[i])) return MARCO_IDA_SEEDS_V1_CALLBACK;
    return MARCO_IDA_SEEDS_V1_SUCCESS;
  } catch (...) {
    return MARCO_IDA_SEEDS_V1_CALLBACK;
  }
}
} // namespace marco::runtime::sundials::ida

extern "C" int32_t _MidaRegisterJacobianSeedsV1(
    void *owner, uint64_t equation, uint64_t variable, const MarcoIDAJacobianSeedsV1 *d) {
  if (!owner || !d) return MARCO_IDA_SEEDS_V1_BINDING;
  try {
    return static_cast<marco::runtime::sundials::ida::IDAInstance *>(owner)
        ->registerJacobianSeedsV1(equation, variable, *d);
  } catch (...) { return MARCO_IDA_SEEDS_V1_RESOURCE; }
}

extern "C" int32_t _MidaBindJacobianSeedsV1(void *owner, uint64_t equation,
    uint64_t variable, const void *legacy, MarcoIDASeededJacobianV1 evaluate,
    MarcoIDAIndexedJacobianV1 indexed) {
  if (!owner) return MARCO_IDA_SEEDS_V1_BINDING;
  try {
    return static_cast<marco::runtime::sundials::ida::IDAInstance *>(owner)
        ->bindJacobianSeedsV1(equation, variable, legacy, evaluate, indexed);
  } catch (...) { return MARCO_IDA_SEEDS_V1_RESOURCE; }
}

extern "C" void _MidaCheckJacobianSeedsStatusV1(int32_t status) {
  if (status != MARCO_IDA_SEEDS_V1_SUCCESS)
    throw std::runtime_error("independent Jacobian seed registration failed: " +
                             std::to_string(status));
}
#endif
