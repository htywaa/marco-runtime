// 中文：登记时复核方程和变量身份，执行前再检查本次绑定的切片边界与别名。
// English: Validate equation and variable identities at registration, then check slice bounds and aliasing at invocation.
#ifdef SUNDIALS_ENABLE

#include "marco/Runtime/Solvers/IDA/Instance.h"
#include "ConstraintExecutionRuntime.h"
#include "StructuredKernelRegistry.h"
#include "BatchPlanQuota.h"
#include "StructuredInvocation.h"
#include "StructuredDomain.h"
#include "SchurProjection.h"
#include "C2ReconstructionRuntime.h"
#include "marco/Runtime/Simulation/Options.h"
#include "marco/Runtime/Solvers/IDA/Options.h"
#include "marco/Runtime/Solvers/IDA/Profiler.h"
#include "marco/Runtime/Solvers/KINSOL/Instance.h"
#include "marco/Runtime/Support/MemoryManagement.h"
#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <functional>
#include <iostream>
#include <limits>
#include <numeric>
#include <set>
#include <sstream>
#include <thread>
using namespace ::marco::runtime;
using namespace ::marco::runtime::sundials;
using namespace ::marco::runtime::sundials::ida;

namespace marco::runtime::sundials::ida {
bool IDAInstance::registerC2KernelV1(const MarcoC2KernelV1 &d) {
  const auto key=std::make_tuple(d.domain,d.epoch,d.component);
  if (initialized || d.version!=1 || d.descriptorBytes!=sizeof(MarcoC2KernelV1) ||
      !d.rows || d.rows>16 || d.scratchBytes>65536 ||
      c2Kernels.size()>=8 || c2KernelRows+d.rows>64 || c2Kernels.count(key) || c2Reconstructions.count(key) ||
      !constraintExecutionEpochGroups.count(key) ||
      !d.residuals || !d.jacobians || !d.getters || !d.setters || !d.matchedColumns ||
      !d.residual || !d.jacobian || !d.install || !d.read || !d.health || !d.solve)
    return false;
  // 中文：这是已有 epoch 注册的有界只读视图，适配器不做匹配、support 传播或重新分组。
  // A bounded read-only view of the existing epoch registrations; no matching,
  // support propagation or grouping is performed by this adapter.
  std::vector<Variable> variables;
  std::vector<Equation> equations;
  for(const auto &v:constraintExecutionEpochVariables)
    if(std::make_tuple(v.domainId,v.epochId,v.executionGroupId)==key && v.owner=="local")
      variables.push_back(v.variable);
  for(const auto &e:constraintExecutionEpochEquations)
    if(std::make_tuple(e.domainId,e.epochId,e.executionGroupId)==key && e.owner=="local")
      equations.push_back(e.equation);
  std::sort(variables.begin(),variables.end());
  std::sort(equations.begin(),equations.end());
  const auto n=d.rows;
  if(variables.size()!=n || equations.size()!=n ||
      std::adjacent_find(variables.begin(),variables.end())!=variables.end() ||
      std::adjacent_find(equations.begin(),equations.end())!=equations.end()) return false;
  uint64_t matchedMask=0;
  for(uint64_t row=0;row<n;++row) {
    auto v=variables[row];auto e=equations[row];
    if(v>=algebraicAndStateVariablesGetters.size() || e>=residualFunctions.size() ||
       getVariableFlatSize(v)!=1 || getDeclaredEquationFlatSize(e)!=1 ||
       algebraicAndStateVariablesGetters[v].identity()!=d.getters[row] ||
       algebraicAndStateVariablesSetters[v].identity()!=d.setters[row] ||
       reinterpret_cast<const void *>(residualFunctions[e])!=d.residuals[row] ||
       d.matchedColumns[row]>=n || (matchedMask&(uint64_t(1)<<d.matchedColumns[row])))
      return false;
    auto proof=scalarPolynomials.find(e);
    if(proof==scalarPolynomials.end() ||
       proof->second.matched!=variables[d.matchedColumns[row]]) return false;
    matchedMask|=uint64_t(1)<<d.matchedColumns[row];
    for(uint64_t col=0;col<n;++col) {
      const bool accessed=e<variableAccesses.size() && std::any_of(
          variableAccesses[e].begin(),variableAccesses[e].end(),
          [&](const auto &access) { return access.first==variables[col]; });
      const void *callback=accessed && e<jacobianFunctions.size() && variables[col]<jacobianFunctions[e].size()
          ? reinterpret_cast<const void *>(jacobianFunctions[e][variables[col]].first):nullptr;
      if(callback!=d.jacobians[row*n+col]) return false;
    }
  }
  auto entry=std::make_unique<C2KernelRegistration>();
  entry->descriptor=d;
  entry->residuals.assign(d.residuals,d.residuals+n);
  entry->jacobians.assign(d.jacobians,d.jacobians+n*n);
  entry->getters.assign(d.getters,d.getters+n);
  entry->setters.assign(d.setters,d.setters+n);
  entry->matched.assign(d.matchedColumns,d.matchedColumns+n);
  entry->descriptor.residuals=entry->residuals.data();
  entry->descriptor.jacobians=entry->jacobians.data();
  entry->descriptor.getters=entry->getters.data();
  entry->descriptor.setters=entry->setters.data();
  entry->descriptor.matchedColumns=entry->matched.data();
  c2KernelRows+=n;
  c2Kernels.emplace(key,std::move(entry));
  return true;
}

extern "C" void _MidaRegisterC2KernelV1(void *owner,const MarcoC2KernelV1 *descriptor) {
  if (!owner || !descriptor ||
      !static_cast<IDAInstance *>(owner)->registerC2KernelV1(*descriptor)) {
    std::cerr << "[IDA] c2_kernel_v1_invalid_version_or_binding" << std::endl;
    std::abort();
  }
}

void IDAInstance::invalidateBatchJacobian(Equation equation) {
  if (equation >= batchJacobianFunctions.size()) return;
  if (initialized && batchJacobianFunctions[equation].function)
    jacobianRegistrationValid = false;
  batchJacobianFunctions[equation] = {};
}

// 中文：批量注册须与已有标量行、变量和回调一致；覆盖不完整不能发布半套加速布局。
// English: Batch registration must agree with existing scalar rows, variables and callbacks;
// incomplete coverage cannot publish a partial accelerated layout.
bool IDAInstance::validateBatchRegistration() const {
  if (batchResidualRegistrationValid && jacobianRegistrationValid)
    return true;
  std::cerr << "[IDA] Invalid or stale V1 batch callback registration\n";
  return false;
}

bool IDAInstance::setBatchResidualFunctionV1(
    Equation equation, uint64_t count, BatchResidualFunctionV1 function) {
  if (initialized || equation >= getNumOfVectorizedEquations() || !function ||
      !count ||
      count != getDeclaredEquationFlatSize(equation) ||
      (equation < batchResidualFunctions.size() &&
       batchResidualFunctions[equation].function)) {
    batchResidualRegistrationValid = false;
    return false;
  }
  if (batchResidualFunctions.size() <= equation)
    batchResidualFunctions.resize(equation + 1);
  batchResidualFunctions[equation] = {function, count};
  return true;
}

// 中文：额度不足只拒绝本次可选申请，保留其余准备工作的预算。
// English: Reject only this optional request on exhaustion, preserving the balance for other preparation work.
bool IDAInstance::chargeBatchAnalysis(uint64_t work, uint64_t storage) {
  if (!batchAnalysisLimitRead) {
    batchAnalysisLimitRead = true;
    batchAnalysisWork = structured::BatchPlanQuota::limit(batchAnalysisWork);
  }
  if (work > batchAnalysisWork || storage > batchAnalysisStorage) {
    if ((batchAnalysisWork || batchAnalysisStorage) &&
        marco::runtime::simulation::getOptions().profiling)
      std::cerr << "[ida-batch-budget] requested_work=" << work
                << " remaining_work=" << batchAnalysisWork
                << " requested_storage=" << storage
                << " remaining_storage=" << batchAnalysisStorage << "\n";
    return false;
  }
  batchAnalysisWork -= work;
  batchAnalysisStorage -= storage;
  return true;
}

bool IDAInstance::setBatchJacobianFunctionV1(
    Equation equation, uint64_t count, BatchJacobianFunctionV1 function,
    uint64_t numVariables, const uint64_t *variables) {
  if (initialized || equation >= getNumOfVectorizedEquations() || !function ||
      !count || count != getDeclaredEquationFlatSize(equation) ||
      declinedBatchJacobians.count(equation) ||
      !numVariables || numVariables > getNumOfArrayVariables() || !variables ||
      (equation < batchJacobianFunctions.size() &&
       batchJacobianFunctions[equation].function)) {
    jacobianRegistrationValid = false;
    return false;
  }
  std::set<Variable> unique;
  for (uint64_t i = 0; i < numVariables; ++i)
    if (variables[i] >= getNumOfArrayVariables() ||
        !unique.insert(variables[i]).second) {
      jacobianRegistrationValid = false;
      return false;
    }
  // 中文：契约校验为必需步骤；可选计划或存储分配失败不能拒绝标量 Jacobian 回调原本支持的模型。
  // Contract validation is mandatory. Optional plan/storage failure must not
  // reject a model already served by its scalar Jacobian callbacks.
  const uint64_t newDescriptors = equation < batchJacobianFunctions.size()
                                      ? 0
                                      : equation + 1 - batchJacobianFunctions.size();
  if (!chargeBatchAnalysis(numVariables + newDescriptors + 1,
                           newDescriptors * sizeof(BatchJacobianDescriptorV1) +
                               2 * numVariables * sizeof(uint64_t))) {
    declinedBatchJacobians.insert(equation);
    return true;
  }
  if (batchJacobianFunctions.size() <= equation)
    batchJacobianFunctions.resize(equation + 1);
  auto &descriptor = batchJacobianFunctions[equation];
  descriptor.function = function;
  descriptor.count = count;
  descriptor.variables.assign(variables, variables + numVariables);
  return true;
}

bool IDAInstance::setBatchTangentFunctionV2(
    Equation equation, uint64_t count, BatchJacobianFunctionV1 function,
    uint64_t numVariables, const uint64_t *variables) {
  if (!setBatchJacobianFunctionV1(equation, count, function,
                                 numVariables, variables))
    return false;
  // 中文：有效注册可以因可选存储不足而放弃，标量后备仍完整；两个版本使用相同身份及失效规则。
  // A valid registration may decline optional storage; scalar fallback is
  // still complete. Both versions retain identical identity/invalidation.
  if (equation < batchJacobianFunctions.size() &&
      batchJacobianFunctions[equation].function)
    batchJacobianFunctions[equation].pureTangent = true;
  return true;
}

bool IDAInstance::setBatchPreparedTangentV3(
    Equation equation, uint64_t count, BatchPreparedTangentFunctionV3 function,
    const void *layoutIdentity, uint64_t slots) {
  auto invalid = [&] { jacobianRegistrationValid = false; return false; };
  if (initialized || equation >= getNumOfVectorizedEquations() || !function ||
      !layoutIdentity || !slots || slots > 16000000 / (sizeof(double) + 1) ||
      count != getDeclaredEquationFlatSize(equation)) return invalid();
  // 中文：V2 可选存储缺失仅表示优化未命中，标量后备仍有效；上面的基础 ABI 校验仍必须执行。
  // Missing optional V2 storage is an optimization miss. Its scalar fallback
  // remains valid; basic ABI validation above is still mandatory.
  if (equation >= batchJacobianFunctions.size() ||
      !batchJacobianFunctions[equation].function) return true;
  auto &plan = batchJacobianFunctions[equation];
  if (!plan.pureTangent || plan.count != count || plan.preparedFunction)
    return invalid();
  for (const auto &other : batchJacobianFunctions)
    if (other.preparedIdentity == layoutIdentity && other.preparedSlots != slots)
      return invalid();
  if (!chargeBatchAnalysis(1)) return true;
  plan.preparedFunction = function;
  plan.preparedIdentity = layoutIdentity;
  plan.preparedSlots = slots;
  return true;
}

bool IDAInstance::setBatchJacobianSupportV1(
    Equation equation, Variable variable, JacobianSupportFunctionV1 function,
    uint64_t queryWork) {
  auto invalid = [&] { jacobianRegistrationValid = false; return false; };
  if (initialized || !function || !queryWork || queryWork > 1000000 ||
      equation >= getNumOfVectorizedEquations() ||
      variable >= getNumOfArrayVariables()) return invalid();
  // 中文：setBatchJacobianFunctionV1 可以合法地放弃描述符存储；端点有效且仅可选账本耗尽时保留标量执行。
  // setBatchJacobianFunctionV1 may legitimately decline descriptor storage.
  // Valid endpoints with an exhausted optional ledger retain scalar execution.
  if (declinedBatchJacobians.count(equation))
    return true;
  if (equation >= batchJacobianFunctions.size()) return invalid();
  auto &plan = batchJacobianFunctions[equation];
  if (!plan.function ||
      std::find(plan.variables.begin(), plan.variables.end(), variable) ==
          plan.variables.end()) return invalid();
  for (const auto &entry : plan.supports)
    if (entry.variable == variable) return invalid();
  if (!chargeBatchAnalysis(plan.supports.size() + 1,
          2 * (plan.supports.size() + 1) * sizeof(plan.supports.front())))
    return true;
  plan.supports.push_back({variable, function, queryWork});
  return true;
}

// The compiler references existing V4 row/variable ordinals. Revalidate the
// scope, increasing row order and algebraic identities before attaching.
// 不复制整个登记，不跨组查找，也不把注册成功等同于运行时实际命中。
int32_t IDAInstance::registerStructuredKernel(uint64_t domain,uint64_t epoch,
    uint64_t group,uint64_t count,const uint64_t *bindings,
    MarcoRangeKernelFn residual,MarcoRangeKernelFn recover) {
  auto found=c2Reconstructions.find({domain,epoch,group});
  if (initialized || found==c2Reconstructions.end() || !count ||
      !bindings || !residual || !recover) return MARCO_C2_V2_BINDING;
  auto &reg=*found->second;
  if (count>reg.equations.size() || !reg.families.empty() ||
      count>SIZE_MAX/256) return MARCO_C2_V2_BINDING;
  for (uint64_t i=0;i<count;++i) {
    auto r=bindings[3*i],l=bindings[3*i+1],b=bindings[3*i+2];
    if ((i && bindings[3*i-3]>=r) || r>=reg.equations.size() ||
        l>=reg.variables.size() || b>=reg.variables.size() || l==b)
      return MARCO_C2_V2_BINDING;
  }
  if (!chargeBatchAnalysis(count*64,count*256)) return MARCO_C2_V2_SUCCESS;
  try {
    decltype(reg.families) pending;
    for (uint64_t i=0;i<count;++i) {
      const auto e=reg.equations[bindings[3*i]].equation;
      const auto a=reg.variables[bindings[3*i+1]].variable;
      const auto b=reg.variables[bindings[3*i+2]].variable;
      if (a==b || stateVariablesMapping.count(a) || stateVariablesMapping.count(b) ||
          !pending.emplace(e,structured::Family{a,b,residual,recover}).second)
        return MARCO_C2_V2_BINDING;
    }
    reg.families.swap(pending);
    return MARCO_C2_V2_SUCCESS;
  } catch (const std::bad_alloc &) {return MARCO_C2_V2_RESOURCE;}
}

extern "C" int32_t _MidaRegisterStructuredKernel(void *instance,uint64_t domain,
    uint64_t epoch,uint64_t group,uint64_t count,const uint64_t *bindings,
    MarcoRangeKernelFn residual,MarcoRangeKernelFn recover) {
  if (!instance) return MARCO_C2_V2_BINDING;
  return static_cast<IDAInstance *>(instance)->registerStructuredKernel(
      domain,epoch,group,count,bindings,residual,recover);
}

namespace structured {
bool volume(const MarcoRangeKernelDesc &d, int64_t &count) noexcept {
  return StructuredDomain{d}.extents(count);
}

// Slices report allocation length. Reject even possible output overlap;
// disjoint strided holes can stay scalar. No permission to mutate inputs.
// 保守拒绝步长包络重叠的写区。长度是底层分配长度，先验界后取地址。
static bool bounds(const MarcoStridedSlice &s, int64_t n,
                   uintptr_t &lo, uintptr_t &hi) {
  if (!s.data || s.offset<0 || s.stride<=0 || s.extent<=0) return false;
  const __int128 last=__int128(s.stride)*(n-1)+s.offset;
  if (last>=s.extent) return false;
  const uintptr_t base=reinterpret_cast<uintptr_t>(s.data);
  if (base%alignof(double) || last+1>(UINTPTR_MAX-base)/sizeof(double)) return false;
  lo=base+s.offset*sizeof(double);
  hi=base+(uintptr_t(last)+1)*sizeof(double);
  return true;
}
bool validFields(const MarcoRangeKernelDesc &d, int64_t &n) noexcept {
  if (!volume(d,n) || !d.outputs || !d.numOutputs || d.numOutputs>64 ||
      (d.roleFlags!=MARCO_RANGE_RESIDUAL && d.roleFlags!=MARCO_RANGE_JACOBIAN_COLOR &&
       d.roleFlags!=(MARCO_RANGE_RESIDUAL|MARCO_RANGE_SEPARABLE_RHS)) ||
      (d.numInputs && !d.inputs) || d.numInputs>64) return false;
  auto plane=[](const auto &s, uintptr_t &a, uintptr_t &b) {
    return !s.offset && s.stride==1 && bounds(s,s.extent,a,b);
  };
  for (unsigned i=0;i<d.numOutputs;++i) {
    uintptr_t low, high;
    if (d.outputs[i].extent<n || !plane(d.outputs[i],low,high)) return false;
    for (unsigned j=0;j<d.numInputs+i;++j) {
      const auto &s=j<d.numInputs?d.inputs[j]:d.outputs[j-d.numInputs];
      uintptr_t a,b;
      if (!plane(s,a,b) || (a<high && low<b)) return false;
    }
  }
  return true;
}
bool valid(const MarcoRangeKernelDesc &d, int64_t begin, int64_t end) noexcept {
  int64_t n;
  if (!volume(d,n) || begin<0 || begin>end || end>n ||
      !d.roleFlags || (d.roleFlags & ~15u) || !d.outputs || !d.numOutputs ||
      (d.numInputs && !d.inputs) || d.numInputs>64 || d.numOutputs>64) return false;
  for (unsigned i=0;i<d.numOutputs;++i) {
    uintptr_t low,high;
    if (!bounds(d.outputs[i],n,low,high)) return false;
    for (unsigned j=0;j<d.numInputs+i;++j) {
      const auto &s=j<d.numInputs?d.inputs[j]:d.outputs[j-d.numInputs];
      uintptr_t a,b;
      if (!bounds(s,n,a,b) || (a<high && low<b)) return false;
    }
  }
  return true;
}
} // namespace structured
} // namespace marco::runtime::sundials::ida
#endif
