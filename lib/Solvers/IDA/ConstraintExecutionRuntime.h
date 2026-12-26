// 中文：每个活动执行组保存局部求解资源及跨组依赖。代次切换时布局和数值分别失效。
// English: Each active group owns local solver resources and records dependencies. Layout and numerical data have separate invalidation rules.
#ifndef MARCO_RUNTIME_IDA_CONSTRAINTEXECUTIONRUNTIME_H
#define MARCO_RUNTIME_IDA_CONSTRAINTEXECUTIONRUNTIME_H

#include "marco/Runtime/Solvers/IDA/Instance.h"
#include "marco/Runtime/Solvers/KINSOL/Instance.h"
#include "C2ReconstructionRuntime.h"
#include <algorithm>
#include <limits>
#include <ostream>

namespace marco::runtime::sundials::ida {
struct IDAInstance::C2KernelRegistration {
  MarcoC2KernelV1 descriptor{};
  std::vector<const void *> residuals,jacobians,getters,setters;
  std::vector<uint64_t> matched;
};

// 中文：既有可变执行容器的单一定义；准备事务与求解器共用，不复制解释。
// English: One definition of the existing mutable execution container,
// shared by preparation and execution, without a second interpretation.
namespace {
inline ConstraintBasisHealthAction classifyExecutionHealth(
    const ConstraintBasisHealthCertificate &certificate,
    bool failedLocalTrial, bool hasCoordinateChart) {
  constexpr double responseHardLimit = 1e8;
  constexpr double responseSwitchLimit = 1e4;
  // 中文：切换依据是 chart、完整 local closure 与 Schur response amplification
  // 的联合证书；单独一个未经缩放的坐标条件数不构成充分触发条件。
  // English: Switching uses a joint certificate over chart conditioning, full
  // local closure, and Schur response amplification. One unscaled coordinate
  // condition number is not sufficient evidence by itself.
  bool conditionUnsafe =
      (hasCoordinateChart && requiresDynamicStateSelection(certificate.chart, failedLocalTrial)) ||
      requiresDynamicStateSelection(certificate.localClosure,
                                    failedLocalTrial);
  bool responseUnsafe =
      certificate.responseAvailable &&
      (!std::isfinite(certificate.responseAmplification) ||
       certificate.responseAmplification >= responseHardLimit);
  if (conditionUnsafe || responseUnsafe) {
    return ConstraintBasisHealthAction::Unsafe;
  }
  bool conditionRequestsSwitch =
      (hasCoordinateChart && shouldRequestConstraintStateSetSwitch(certificate.chart,
                                            failedLocalTrial)) ||
      shouldRequestConstraintStateSetSwitch(certificate.localClosure,
                                            failedLocalTrial);
  bool responseRequestsSwitch =
      certificate.responseAvailable &&
      certificate.responseAmplification >= responseSwitchLimit;
  return conditionRequestsSwitch || responseRequestsSwitch
             ? ConstraintBasisHealthAction::RequestSwitch
             : ConstraintBasisHealthAction::Accept;
}
} // namespace

struct IDAInstance::ConstraintComponentExecutionRuntime {
  // 中文：一个 runtime execution group 可包含多个语义 component，并拥有一个
  // 稀疏 local closure、DAG 依赖、condition block 与 Schur 响应缓存。
  // English: One runtime execution group may contain several semantic
  // components and owns one sparse local closure, DAG dependencies, condition
  // block, and Schur-response cache.
  uint64_t executionGroupId{0};
  std::set<uint64_t> semanticComponentIds;
  std::optional<ConstraintSwitchScope> switchScope;
  // Scope identity also serves checkpoints and projections. A reachable
  // alternative is a separate fact, derived from the validated registry for
  // this execution layout and rebuilt together with it after every epoch.
  // 中文：域身份不证明存在候选；能力随当前layout/epoch重建，不跨epoch缓存。
  bool hasSwitchCandidate{false};
  // 中文：仅静态、全代数且角色计数证明无坐标chart的support闭包为false。
  // 完整local Jacobian/残差仍必须验证；它不是缺失chart的默认fallback。
  // False only for a registration-proven static algebraic support closure.
  // Full local F/J health remains mandatory; a missing chart is not a fallback.
  bool hasCoordinateChart{true};
  std::vector<uint64_t> dependencies;
  uint64_t topologicalOrder{0};
  uint64_t stateSetId{0};
  uint64_t createdBasisEpoch{0};
  std::unique_ptr<kinsol::KINSOLInstance> solver;
  std::vector<Variable> globalVariables;
  std::vector<Equation> globalEquations;
  std::vector<Equation> outerEquations;
  // 中文：owner 证书与消费者是不同事实。此列表覆盖当前 epoch 中所有读取
  // 本地解的活动 outer residual，重建执行布局时失效，不改变方程 ownership。
  // Ownership certificates and consumers are distinct. This epoch-local list
  // covers every active outer residual reading this local solution. Rebuilding
  // the execution layout invalidates it without changing equation ownership.
  std::vector<Equation> outerResidualConsumers;
  std::map<Variable, Variable> localVariableIds;
  std::map<Equation, Equation> localEquationIds;
  std::map<Variable, uint64_t> localVariableOffsets;
  std::map<Equation, uint64_t> localEquationOffsets;
  std::vector<JacobianColumn> localScalarColumns;
  std::vector<std::pair<Equation, std::vector<int64_t>>> localScalarRows;
  // 中文：外部直接读取按局部行序记录，须区分上游私有列与真正的外层列。
  // Exact direct reads outside this group, in local row order. An upstream
  // group's private column is retained here even after the exterior seed
  // list is expanded through the DAG. Only structure belongs to this layout.
  std::vector<size_t> externalReadOffsets;
  std::vector<JacobianColumn> externalReads;
  std::vector<JacobianColumn> outerCouplingColumns;
  // Owned by this exact execution layout. No coefficient survives a trial.
  // 仅保存本组当前活动布局的索引，不跨试探保留数值。
  std::vector<std::vector<uint64_t>> externalColumnToLocalRows;
  std::vector<std::vector<uint64_t>> externalColumnToComponents;

  template<class Owners,class Pay>
  bool indexExterior(const Owners &owners,Pay pay) {
    const size_t n=outerCouplingColumns.size();
    if (externalReadOffsets.size()!=localScalarRows.size()+1 ||
        externalReadOffsets.back()!=externalReads.size() ||
        localRowComponents.size()!=localScalarRows.size() ||
        !pay(n+localScalarRows.size(),n*2*sizeof(std::vector<uint64_t>))) return false;
    externalColumnToLocalRows.resize(n);
    externalColumnToComponents.resize(n);
    auto locate=[&](const JacobianColumn &column) {
      return size_t(std::lower_bound(outerCouplingColumns.begin(),
          outerCouplingColumns.end(),column)-outerCouplingColumns.begin());
    };
    for (const auto &[block,columns]:componentOuterCouplingColumns) {
      if (!pay(columns.size()*66,columns.size()*16)) return false;
      for (const auto &column:columns) {
        auto j=locate(column);
        if (j>=n || outerCouplingColumns[j]!=column) return false;
        externalColumnToComponents[j].push_back(block);
      }
    }
    for (size_t r=0;r<localScalarRows.size();++r) {
      if (isTransported(r)) continue;
      auto append=[&](const JacobianColumn &column) {
        auto j=locate(column);
        if (j>=n || outerCouplingColumns[j]!=column) return false;
        auto &rows=externalColumnToLocalRows[j];
        if (rows.empty() || rows.back()!=r) rows.push_back(r);
        return true;
      };
      for (auto p=externalReadOffsets[r];p<externalReadOffsets[r+1];++p) {
        const auto &column=externalReads[p];
        if (!pay(132,16)) return false;
        auto it=owners.find(column);
        if (it==owners.end()) {
          if (!append(column)) return false;
        } else {
          const auto &src=*it->second.first;
          auto block=src.localColumnComponents.find(column);
          if (block==src.localColumnComponents.end()) return false;
          auto ext=src.componentOuterCouplingColumns.find(block->second);
          if (ext==src.componentOuterCouplingColumns.end() ||
              !pay(ext->second.size()*66,ext->second.size()*16)) return false;
          for (const auto &v:ext->second) if (!append(v)) return false;
        }
      }
    }
    return true;
  }
  std::map<JacobianColumn, uint64_t> localColumnIndices;
  // Actual local columns in the certified epoch, independently of the C2
  // private-column permutation. Only changed rows have an active entry.
  // 中文：使用本epoch真实局部列绑定；私有核的列排列在原布局建好后运输。
  struct Transport {uint64_t target,representative; int diagonal;};
  std::vector<Transport> rowTransports;
  std::vector<uint64_t> transportedRows;
  bool isTransported(uint64_t row) const {
    return !rowTransports.empty() && rowTransports[row].target!=UINT64_MAX;
  }
  std::map<JacobianColumn, std::vector<double>> totalResponses;
  std::vector<uint64_t> localRowComponents;
  std::map<JacobianColumn, uint64_t> localColumnComponents;
  std::map<uint64_t, std::vector<JacobianColumn>>
      componentOuterCouplingColumns;
  std::map<JacobianFunction, std::vector<uint64_t>> couplingSeeds;
  std::vector<uint64_t> conditionRows;
  std::vector<uint64_t> conditionColumns;
  uint64_t localScalars{0};
  bool scalingConfigured{false};
  uint64_t localSolveAttempts{0};
  uint64_t localSolveSuccesses{0};
  uint64_t localSolveRecoverableFailures{0};
  uint64_t localSolveFatalFailures{0};
  uint64_t localNonlinearIterations{0};
  bool generatedC2Kernel{false};
  uint64_t generatedHealthCertificates{0};
  double maximumLocalResidual{0};
  double maximumLocalResidualTime{0};
  double maximumCondition{0};
  double maximumConditionTime{0};
  double maximumChartCondition{0};
  double maximumLocalClosureCondition{0};
  double maximumResponseAmplification{0};
  double maximumResponseAmplificationTime{0};
  ConstraintBasisHealthCertificate lastHealthCertificate;
  uint64_t schurFactorizations{0};
  uint64_t schurRightHandSides{0};
  uint64_t blockDirections{0}, blockEntries{0}, blockFactors{0};
  uint64_t schurScalarJacobianCalls{0};
  uint64_t schurFillEntries{0};
  void reportSchur(std::ostream &os) const {
    os << " schur_factorizations=" << schurFactorizations
       << " schur_rhs_solves=" << schurRightHandSides
       << " block_directions=" << blockDirections
       << " block_entries=" << blockEntries
       << " block_factors=" << blockFactors
       << " schur_scalar_jacobian_calls=" << schurScalarJacobianCalls
       << " schur_fill_entries=" << schurFillEntries;
  }
  struct ResidualStatistics {
    uint64_t evaluations{0};
    uint64_t nonfinite{0};
    double maximum{0};
    double scaledMaximum{0};
  };
  ResidualStatistics preResidual, postResidual, failedResidual;
  std::unique_ptr<C2ReconstructionExecution> reconstruction;
  double applicableCondition() const {
    if (reconstruction) {
      if (!reconstruction->current) return std::numeric_limits<double>::infinity();
      // Candidate ranking and switch requests consume the same applicable
      // physical/layer/feedback facts. A V4 composed-chart placeholder is not
      // a valid condition estimate for selecting an execution epoch.
      // 中文：候选排序与切换请求共用同一健康事实，不能读取V4未生成的组合图占位值。
      return reconstruction->worstApplicableCondition(hasCoordinateChart).oneNormCondition;
    }
    return std::max(lastHealthCertificate.chart.oneNormCondition,
                    lastHealthCertificate.localClosure.oneNormCondition);
  }
};

struct IDAInstance::ConstraintPreparationSnapshot {
  std::map<uint64_t, uint64_t> configuration;
  bool valid{false};
  std::vector<bool> localVariables, localEquations;
  std::map<uint64_t, SolverExecutionGroupDescriptor> groups;
  std::set<uint64_t> executable, activeRuntimeGroups;
  std::map<std::tuple<uint64_t, uint64_t, uint64_t>, uint64_t> runtimeIds;
  std::vector<uint64_t> variableOffsets, equationOffsets;
  std::vector<std::unique_ptr<ConstraintComponentExecutionRuntime>> executions;
};

} // namespace marco::runtime::sundials::ida

#endif

