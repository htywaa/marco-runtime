// 中文：沿约束依赖传播局部响应，将消元后的总导数累加到外层原方程对应的稀疏槽。
// English: Propagate local responses along constraint dependencies and accumulate total derivatives in the original outer rows' sparse slots.
#ifdef SUNDIALS_ENABLE

#include "marco/Runtime/Solvers/IDA/Instance.h"
#include "ConstraintExecutionRuntime.h"
#include "SchurProjection.h"
#include "FixedTimeExecution.h"
#include "PublicationAffineExecution.h"
#include <iomanip>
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
#include "SparseRowLookup.inc"
#include "RuntimeDiagnosticsConfig.inc"

bool IDAInstance::applyConstraintSchur(realtype time, realtype alpha) {
  return applyConstraintSchur(time, alpha, JacobianPurpose::Integration);
}

bool IDAInstance::applyConstraintSchur(realtype time, realtype alpha,
                                      JacobianPurpose purpose) {
  return applyConstraintSchur(time, alpha, purpose, {});
}

bool IDAInstance::applyConstraintSchur(realtype time, realtype alpha,
    JacobianPurpose purpose, const std::function<bool()> &advancePointDirection) {
  if (advancePointDirection && purpose != JacobianPurpose::FixedStatePoint)
    return false;
  auto *fixed = fixedTimeExecution.get();
  auto *publication = fixed ? fixed->publication.get() : nullptr;
  const uint64_t generation = purpose == JacobianPurpose::FixedStatePoint && alpha == 0 &&
      publication && publication->hasSharedPartials() &&
      !fixed->eventExterior && !fixed->checkingReturnedExterior && !physicalEventEntry &&
      !modelEventConsistencyActive && !evaluatingBasisCandidate && !pendingBasisSwitch
      ? publication->arithmeticGeneration(time) : 0;
  auto originalPartial = [&](ConstraintComponentExecutionRuntime &group, Equation eq,
      const std::vector<int64_t> &indices, const JacobianColumn &column, realtype t,
      realtype a, double &result, JacobianPurpose kind = JacobianPurpose::Integration) {
    if (generation && a == 0) {
      const bool rate = kind == JacobianPurpose::FixedStatePoint &&
                        stateVariablesMapping.count(column.first);
      auto r = getEquationFlatIndex(indices,equationRanges[eq]);
      auto c = getVariableFlatIndex(variablesDimensions[column.first],column.second);
      int status = publication->readPartial(generation,eq,r,column.first,c,rate,result);
      if (status) return status > 0;
    }
    return evaluateConstraintJacobian(group,eq,indices,column,t,a,result,kind);
  };
  // 中文：按 execution-group DAG 传播 dz/ds，并把完整
  // R_s - R_z J_zz^{-1} G_s 写回 outer sparse Jacobian；每组每次只分解一次
  // J_zz，禁止把有依赖的 groups 当成独立 Schur blocks。
  // English: Propagate dz/ds through the execution-group DAG and write the full
  // R_s - R_z J_zz^{-1} G_s correction into the outer sparse Jacobian. Each
  // group factorizes J_zz once per call; dependent groups are never treated as
  // independent Schur blocks.
  std::vector<double> outerErrorWeights;
  if (purpose == JacobianPurpose::FixedStatePoint) {
    // Chart health belongs to this physical point, not IDA's possibly later
    // internal time. These are the existing value-coordinate error weights.
    // 中文：图证明用当前物理点的原值坐标权重，不借用未来IDA内部点。
    outerErrorWeights.resize(scalarVariablesNumber);
    for (Variable variable = 0; variable < getNumOfArrayVariables(); ++variable) {
      if (isLocalVariable(variable)) continue;
      const auto &dimensions = variablesDimensions[variable];
      uint64_t flat = 0;
      for (auto it = dimensions.indicesBegin(), end = dimensions.indicesEnd();
           it != end; ++it, ++flat) {
        const uint64_t index = variableOffsets[variable] + flat;
        if (index >= scalarVariablesNumber || !tolerancesVector) return false;
        const double value = algebraicAndStateVariablesGetters[variable](*it);
        const double weight = N_VGetArrayPointer(tolerancesVector)[index] +
            getOptions().relativeTolerance * std::abs(value);
        if (!(weight > 0) || !std::isfinite(weight)) return false;
        outerErrorWeights[index] = 1 / weight;
      }
    }
  } else if (idaMemory != nullptr && variablesVector != nullptr &&
      scalarVariablesNumber > 0) {
    N_Vector errorWeights = N_VClone(variablesVector);
    if (errorWeights != nullptr) {
      if (IDAGetErrWeights(idaMemory, errorWeights) == IDA_SUCCESS) {
        const realtype *data = N_VGetArrayPointer(errorWeights);
        outerErrorWeights.assign(data, data + scalarVariablesNumber);
      }
      N_VDestroy(errorWeights);
    }
  }
  std::map<JacobianColumn,
           std::pair<ConstraintComponentExecutionRuntime *, uint64_t>>
      localColumnOwners;
  bool ownersBound=false;

  // 中文：第一遍按拓扑序求每组 total dz/ds；若 coupling column 来自上游
  // local group，则通过已传播 response 合成 G_s，而不是当作独立外部列。
  // English: The first pass computes each group's total dz/ds in topological
  // order. If a coupling column belongs to an upstream local group, compose it
  // through the propagated response instead of treating it as independent.
  // A point assembly has two complete DAG traversals in this invocation:
  // physical-value directions certify the chart, then point directions form
  // the numerical matrix. Factor only on the first pass; no factor or proof
  // is transported to another invocation/trial. Never mix the two DAG views.
  // 中文：一次装配内先完整物理图再完整点方向，各自按DAG传播；原J只分解一次。
  const unsigned passes = purpose == JacobianPurpose::FixedStatePoint ? 2 : 1;
  const bool stablePublication = passes == 2 && fixedTimeExecution && fixedTimeExecution->point &&
      fixedTimeExecution->point->isActive() && !fixedTimeExecution->eventExterior &&
      !fixedTimeExecution->checkingReturnedExterior && !physicalEventEntry &&
      !modelEventConsistencyActive && !evaluatingBasisCandidate && !pendingBasisSwitch &&
      fixedTimeExecution->pointEpoch == basisEpoch;
  // A downstream group consumes full columns. Only a closed set of
  // independent groups may project sparse responses directly to outer rows.
  // 独立换基组可直接投到外层，无需仿射发表对象。跨组依赖仍完整传播。
  const bool independent = std::all_of(constraintComponentExecutions.begin(),
      constraintComponentExecutions.end(),[](const auto &g){return g->dependencies.empty();});
  std::map<const ConstraintComponentExecutionRuntime *, C2StableResponseAssembly> stableAssemblies;
  for (unsigned pass = 0; pass < passes; ++pass) {
  const bool pointColumns = pass == 1;
  const bool emitOuter = pass + 1 == passes || bool(advancePointDirection);
  const realtype directionAlpha = passes == 2 ? 0 : alpha;
  for (const auto &executionPtr : constraintComponentExecutions) {
    ConstraintComponentExecutionRuntime &execution = *executionPtr;
    if (pass == 0 && (execution.reconstruction ? !factorizeC2Reconstruction(execution,time) :
        !execution.solver->factorizeCurrentJacobian(time))) {
      std::cerr << "stage6gb_component_requires_c3 execution_group="
                << execution.executionGroupId
                << " reason=local_jacobian_singular"
                << " time=" << time << std::endl;
      return false;
    }
    if (pass == 0) ++execution.schurFactorizations;

    C2StableResponseAssembly integration;
    const ActiveBlockResponses *sparse=nullptr;
    const bool independentChart=independent && execution.hasSwitchCandidate &&
        execution.hasCoordinateChart && execution.reconstruction &&
        !execution.reconstruction->stableColumnOffsets.empty();
    if (purpose == JacobianPurpose::Integration && execution.reconstruction &&
        !execution.reconstruction->stableColumnOffsets.empty()) {
      // 中文：无上游依赖时仅复用行目录，使用本次积分种子，不借用发表期的操作数。
      // No upstream reads. Reuse only the row directory, with this trial's
      // integration seed and without a stable publication operand lease.
      integration.blocks.eligible=independentChart;
      integration.integrationAlpha=directionAlpha;
      if (!stableBlockResponses(execution,time,false,integration)) return false;
      if (integration.blocks.active()) sparse=&integration.blocks;
    } else if (passes==2 && (stablePublication || independentChart) && execution.reconstruction &&
        !execution.reconstruction->stableColumnOffsets.empty()) {
      auto &frame = *execution.reconstruction;
      InstalledRowOperands operands(&frame,frame.trial.generation,generation,
                                    InstalledRowOperands::Use::ExternalResponse);
      auto &assembly=stableAssemblies[&execution];
      assembly.blocks.eligible=independentChart;
      if (!stableBlockResponses(execution,time,pointColumns,assembly)) return false;
      if (assembly.blocks.active()) sparse=&assembly.blocks;
    } else {
    if (!ownersBound) {
      // 中文：仅跨组回退需要可变归属表，直接转置已确定依赖范围。
      // Only cross-group fallback needs a mutable ownership directory.
      // The direct transpose has already established its dependency scope.
      for (const auto &execution : constraintComponentExecutions) {
        for (const auto &[column, localIndex] : execution->localColumnIndices) {
          localColumnOwners.emplace(
              column, std::make_pair(execution.get(), localIndex));
        }
      }
      ownersBound=true;
    }
    execution.totalResponses.clear();
    for (size_t j=0;j<execution.outerCouplingColumns.size();++j) {
      const auto &outerColumn=execution.outerCouplingColumns[j];
      std::vector<double> localRightHandSide(execution.localScalars, 0);
      for (uint64_t row : execution.externalColumnToLocalRows[j]) {
        // Both endpoints are certified private columns. The transformed
        // exterior partial vanishes for value and independent rate seeds.
        // 中文：两端均为认证局部列，外部值与率方向均由同一证明排除。
        if (execution.isTransported(row)) continue;
        const auto &[equation, equationIndices] =
            execution.localScalarRows[row];
        auto firstRead = execution.externalReads.begin() + execution.externalReadOffsets[row];
        auto lastRead = execution.externalReads.begin() + execution.externalReadOffsets[row + 1];
        if (firstRead == lastRead)
          continue;
        double directDerivative = 0;
        if (std::binary_search(firstRead, lastRead, outerColumn)) {
          double direct = 0;
          if (!originalPartial(
                  execution, equation, equationIndices, outerColumn, time,
                  directionAlpha, direct, pointColumns
                      ? JacobianPurpose::FixedStatePoint : JacobianPurpose::Integration)) {
            std::cerr << "stage7c_component_requires_c3 group="
                      << execution.executionGroupId
                      << " reason=missing_direct_gs_jacobian_callback"
                      << std::endl;
            return false;
          }
          directDerivative += direct;
        }

        std::vector<double> crossDerivatives;
        std::vector<double> dependencyResponses;
        for (auto read = firstRead; read != lastRead; ++read) {
          const JacobianColumn &access = *read;
          auto owner = localColumnOwners.find(access);
          if (owner == localColumnOwners.end() ||
              owner->second.first == &execution) {
            continue;
          }
          ConstraintComponentExecutionRuntime &dependency =
              *owner->second.first;
          auto response = dependency.totalResponses.find(outerColumn);
          if (response == dependency.totalResponses.end()) {
            continue;
          }
          double crossDerivative = 0;
          if (!originalPartial(
                  execution, equation, equationIndices, access, time, 0.0,
                  crossDerivative)) {
            std::cerr << "stage7c_component_requires_c3 group="
                      << execution.executionGroupId
                      << " dependency=" << dependency.executionGroupId
                      << " reason=missing_cross_group_jacobian_callback"
                      << std::endl;
            return false;
          }
          crossDerivatives.push_back(crossDerivative);
          dependencyResponses.push_back(
              response->second[owner->second.second]);
        }
        double totalDerivative = 0;
        if (!composeExecutionGroupDerivative(
                directDerivative, crossDerivatives, dependencyResponses,
                totalDerivative)) {
          std::cerr << "stage7c_component_requires_c3 group="
                    << execution.executionGroupId
                    << " reason=invalid_cross_group_sensitivity"
                    << std::endl;
          return false;
        }
        localRightHandSide[row] = totalDerivative;
      }

      std::vector<double> response;
      if (execution.reconstruction ? !solveC2ReconstructionResponse(execution,localRightHandSide,response) :
          !execution.solver->solveCurrentJacobian(localRightHandSide,response)) {
        std::cerr << "stage6gb_component_requires_c3 component="
                  << execution.executionGroupId
                  << " reason=schur_right_hand_side_solve_failed"
                  << std::endl;
        return false;
      }
      ++execution.schurRightHandSides;
      execution.totalResponses.emplace(outerColumn, std::move(response));
    }
    }

    double maximumResponseAmplification = 0;
    double maximumFeedbackResponseAmplification = 0;
    double maximumChartResponseAmplification = 0;
    bool responseAvailable = sparse || !execution.totalResponses.empty();
    if (!pointColumns) {
    // 中文：当前因子缩放只在本组本次试探有效，不得跨组或跨基引用。
    // Nominals are an immutable view of this group's current factor scaling.
    // Do not carry them into the next group, trial or basis.
    uint64_t nominalBytes;
    if (!PreparationAccounting::multiply(execution.localScalars,sizeof(double),nominalBytes) ||
        !chargeRequiredPreparation(execution.localScalars,nominalBytes)) return false;
    std::vector<double> nominal(responseAvailable ? execution.localScalars : 0);
    for (size_t i=0;i<nominal.size();++i)
      nominal[i]=execution.solver->getScalarVariableNominal(i);
    const auto validNominals=std::all_of(nominal.begin(),nominal.end(),
        [](double x){return x>0 && std::isfinite(x);});
    auto observe=[&](const auto &outerColumn,const auto &response) {
      uint64_t flatColumn =
          variableOffsets[outerColumn.first] +
          getVariableFlatIndex(variablesDimensions[outerColumn.first],
                               outerColumn.second);
      double outerPerturbation = 0;
      if (flatColumn < outerErrorWeights.size() &&
          outerErrorWeights[flatColumn] > 0 &&
          std::isfinite(outerErrorWeights[flatColumn])) {
        outerPerturbation = 1.0 / outerErrorWeights[flatColumn];
      } else if (outerColumn.first < variableNominalGetters.size() &&
                 variableNominalGetters[outerColumn.first] != nullptr) {
        outerPerturbation = variableNominalGetters[outerColumn.first](
            outerColumn.second.data());
      } else {
        double value = algebraicAndStateVariablesGetters[outerColumn.first](
            outerColumn.second.data());
        outerPerturbation = std::max(1.0, std::abs(value));
      }
      if (!(outerPerturbation > 0) || !std::isfinite(outerPerturbation) ||
          !validNominals || (!sparse && response.size() != execution.localScalars)) {
        maximumResponseAmplification =
            std::numeric_limits<double>::infinity();
        maximumFeedbackResponseAmplification=std::numeric_limits<double>::infinity();
        maximumChartResponseAmplification=std::numeric_limits<double>::infinity();
        return;
      }
      auto observeEntry=[&](uint64_t localScalar,double value) {
        if (localScalar>=nominal.size() || !std::isfinite(value)) {
          maximumResponseAmplification =
              std::numeric_limits<double>::infinity();
          maximumFeedbackResponseAmplification=std::numeric_limits<double>::infinity();
          maximumChartResponseAmplification=std::numeric_limits<double>::infinity();
          return;
        }
        const double amplification=std::abs(value)*outerPerturbation/nominal[localScalar];
        maximumResponseAmplification=std::max(maximumResponseAmplification,amplification);
        if (execution.reconstruction) {
          const auto &frame=*execution.reconstruction;
          const auto role=frame.responseRoles[localScalar];
          if (role & frame.FeedbackRole)
            maximumFeedbackResponseAmplification=std::max(maximumFeedbackResponseAmplification,amplification);
          if (role & frame.ChartRole)
            maximumChartResponseAmplification=std::max(maximumChartResponseAmplification,amplification);
        }
      };
      if constexpr (std::is_same_v<typename std::decay_t<decltype(response)>::value_type,double>) {
        for (size_t i=0;i<response.size();++i) observeEntry(i,response[i]);
      } else {
        for (auto [i,value]:response) observeEntry(i,value);
      }
    };
    if (sparse) {
      for (size_t j=0;j<sparse->columns.size();++j)
        observe(execution.outerCouplingColumns[j],sparse->columns[j].entries);
    } else {
      for (const auto &[key,response]:execution.totalResponses) observe(key,response);
    }
    execution.lastHealthCertificate.responseAvailable = responseAvailable;
    execution.lastHealthCertificate.responseAmplification =
        maximumResponseAmplification;
    if (responseAvailable &&
        maximumResponseAmplification >=
            execution.maximumResponseAmplification) {
      execution.maximumResponseAmplification = maximumResponseAmplification;
      execution.maximumResponseAmplificationTime = time;
    }
    ConstraintBasisHealthAction responseHealth;
    if (execution.reconstruction) {
      auto &health=execution.reconstruction->health;
      health.responseAvailable=responseAvailable;
      health.originalResponseAmplification=maximumResponseAmplification;
      health.feedbackResponseAmplification=maximumFeedbackResponseAmplification;
      // Complete responses and original-row checks have succeeded above.
      // Publish only this trial's role-bound chart statistic, while retaining
      // all auxiliary/feedback statistics and their numerical consumers.
      // 中文：以上完整原响应成功后才登记本trial图统计；辅助量及反馈
      // 仍完整计算／保留，不能以本图统计替代最终Schur或输出精度。
      auto &chartResponse=execution.reconstruction->chartResponseAmplification;
      if(execution.hasCoordinateChart && responseAvailable)
        chartResponse=maximumChartResponseAmplification;
      else chartResponse.reset();
      responseHealth=execution.reconstruction->classifyHealth(false,execution.hasCoordinateChart);
    } else {
      responseHealth=classifyExecutionHealth(execution.lastHealthCertificate,false,execution.hasCoordinateChart);
    }
    if (responseHealth != ConstraintBasisHealthAction::Accept &&
        execution.switchScope && execution.hasSwitchCandidate &&
        !isConstraintBasisSwitchDisabled() && !evaluatingBasisCandidate &&
        !pendingBasisSwitch) {
      pendingBasisSwitch = PendingBasisSwitch{
          *execution.switchScope, execution.stateSetId, time,
          execution.reconstruction ?
              execution.reconstruction->worstApplicableCondition(execution.hasCoordinateChart).oneNormCondition :
              std::max(execution.lastHealthCertificate.chart.oneNormCondition,
                       execution.lastHealthCertificate.localClosure.oneNormCondition),
          "schur_response"};
      if (isStage6GRuntimeProbeEnabled()) {
        std::cerr << std::setprecision(17)
                  << "[stage6g-runtime-probe] basis_epoch=" << basisEpoch
                  << " event=switch_requested switch_scope="
                  << (execution.switchScope->kind ==
                              ConstraintSwitchScopeKind::ExecutionDomain
                          ? "execution_domain"
                          : "semantic_component")
                  << " switch_id=" << execution.switchScope->id
                  << " execution_group=" << execution.executionGroupId
                  << " state_set=" << execution.stateSetId
                  << " trial_time=" << time
                  << " response_amplification="
                  << maximumResponseAmplification
                  << " phase=schur_response reason="
                  << (responseHealth == ConstraintBasisHealthAction::Unsafe
                          ? "unsafe_domain_response"
                          : "domain_response_hysteresis")
                  << std::endl;
      }
    }
    if (responseHealth == ConstraintBasisHealthAction::Unsafe &&
        (!execution.hasSwitchCandidate || isConstraintBasisSwitchDisabled() ||
         evaluatingBasisCandidate)) {
      // No candidate can rescue an unsafe response. Soft requests alone may
      // retain the established static route; the hard certificate is unchanged.
      // 中文：只取消无候选的软请求，不以静态路径放行硬性不安全响应。
      if (!evaluatingBasisCandidate) {
        expectedConstraintFailure = true;
        std::cerr << "dynamic_state_selection_required execution_group="
                  << execution.executionGroupId << " time=" << time
                  << " phase=schur_response reason=unsafe_domain_response"
                  << std::endl;
      }
      return false;
    }

    } else {
      // Full original-row response solves remain mandatory. Rate responses
      // are numerical directions, not a replacement state-chart certificate.
      // 中文：完整原行响应仍为硬门，率响应不得覆盖已取得的物理图证明。
      if (sparse) {
        for (const auto &column:sparse->columns)
          for (auto [i,value]:column.entries)
            if (i>=execution.localScalars || !std::isfinite(value)) return false;
      }
      for (const auto &[column, response] : execution.totalResponses) {
        (void)column;
        if (response.size() != execution.localScalars ||
            !std::all_of(response.begin(), response.end(),
                         [](double value) { return std::isfinite(value); }))
          return false;
      }
    }

    if (!emitOuter) continue;
    SchurProjection<sunindextype> projection;
    const auto capacity=sparse ? sparse->columns.size() : execution.totalResponses.size();
    uint64_t slotBytes;
    if (!PreparationAccounting::multiply(capacity,sizeof(decltype(projection)::Slot),slotBytes) ||
        !chargeRequiredPreparation(capacity,slotBytes)) return false;
    uint64_t keyBytes;
    if (!PreparationAccounting::multiply(execution.componentOuterCouplingColumns.size(),64,keyBytes) ||
        !chargeRequiredPreparation(execution.componentOuterCouplingColumns.size(),keyBytes)) return false;
    projection.slots.reserve(capacity);

    for (Equation equation : execution.outerResidualConsumers) {
      if (pass == 0 && advancePointDirection) {
        // This additional projection reuses the same physical responses and
        // sparse rows. Charge its actual related row/column bound before work.
        // 中文：新增投影只复用本次物理响应/稀疏行，相关行列上界先计费。
        uint64_t entries, work, bytes;
        if (!PreparationAccounting::multiply(getEquationFlatSize(equation),
                execution.localScalars, entries) ||
            !PreparationAccounting::multiply(entries,
                execution.outerCouplingColumns.size() + 1, work) ||
            !PreparationAccounting::multiply(entries, sizeof(double), bytes) ||
            !chargeRequiredPreparation(work, bytes))
          return false;
      }
      std::vector<int64_t> equationIndices;
      getEquationBeginIndices(equation, equationIndices);
      do {
        std::vector<JacobianColumn> allAccesses =
            computeAccessedJacobianColumns(equation, equationIndices.data(),
                                           true);
        std::set<uint64_t> localComponents;
        for (const JacobianColumn &column : allAccesses) {
          auto component = execution.localColumnComponents.find(column);
          if (component != execution.localColumnComponents.end()) {
            localComponents.insert(component->second);
          }
        }
        if (localComponents.empty()) {
          continue;
        }

        // 中文：只复用有序投影；私有偏导回调、累加次序与矩阵数值均属于当前行。
        // Reuse only the ordered projection. The original R_z callbacks,
        // accumulation order and numeric matrix are specific to this row.

        // 中文：按原私有列顺序求和，直接读取由当前行的精确访问唯一确定。
        // Keep the original private-column summation order. Direct reads come
        // from the exact registered access and are unique at this row.
        std::vector<std::pair<uint64_t, double>> rz;
        for (const JacobianColumn &column : allAccesses) {
          auto local = execution.localColumnIndices.find(column);
          if (local != execution.localColumnIndices.end())
            rz.emplace_back(local->second, 0.0);
        }
        std::sort(rz.begin(), rz.end());
        for (auto &[localColumn, value] : rz) {
          const auto &column = execution.localScalarColumns.at(localColumn);
          if (!originalPartial(execution, equation,
                                          equationIndices, column, time, 0.0,
                                          value)) {
            std::cerr << "stage6gb_component_requires_c3 component="
                      << execution.executionGroupId
                      << " reason=missing_rz_jacobian_callback" << std::endl;
            return false;
          }
        }

        uint64_t scalarEquationIndex =
            equationOffsets[equation] +
            getEquationFlatIndex(equationIndices, equationRanges[equation]);
        auto &jacobianRow = jacobianMatrixData[scalarEquationIndex];
        const bool sorted = orderedColumns(jacobianRow);
        if (!projection.bind(execution,localComponents,[&](const auto &column) {
              return static_cast<sunindextype>(variableOffsets[column.first]+
                  getVariableFlatIndex(variablesDimensions[column.first],column.second));
            },sparse)) {
          std::cerr << "stage7c_component_requires_c3 group=" << execution.executionGroupId
                    << " reason=missing_schur_local_response" << std::endl;
          return false;
        }
        auto cursor=jacobianRow.begin();
        sunindextype previous=-1;
        for (const auto &slot : projection.slots) {
          if (slot.response && !std::isfinite(maximumResponseAmplification) &&
              !std::all_of(slot.response->begin(), slot.response->end(),
                          [](double v) { return std::isfinite(v); }))
            return false;
          double correction=0;
          for (const auto &[localColumn,value] : rz)
            correction += value * (slot.block ? slot.block->at(localColumn) : (*slot.response)[localColumn]);
          const auto flatColumn=slot.column;
          auto entry=jacobianRow.end();
          if (sorted) {
            if (flatColumn<previous) cursor=jacobianRow.begin();
            while (cursor!=jacobianRow.end() && cursor->first<flatColumn) ++cursor;
            if (cursor!=jacobianRow.end() && cursor->first==flatColumn) entry=cursor;
            previous=flatColumn;
          } else entry=findColumn(jacobianRow,flatColumn,false);
          if (entry == jacobianRow.end()) {
            std::cerr << "stage6gb_component_requires_c3 component="
                      << execution.executionGroupId
                      << " reason=missing_schur_sparsity_entry" << std::endl;
            return false;
          }
          entry->second -= correction;
          ++execution.schurFillEntries;
        }
      } while (advanceEquationIndices(equationIndices,
                                      equationRanges[equation]));
    }

    if (getStage6GRuntimeProbeMode() == Stage6GRuntimeProbeMode::Trace) {
      std::cerr << "[stage6g-runtime-probe] sample=schur"
                << " execution_group=" << execution.executionGroupId
                << " dependencies=" << execution.dependencies.size()
                << " jzz_rows=" << execution.localScalars
                << " gs_columns=" << execution.outerCouplingColumns.size()
                << " rz_rows=" << execution.outerResidualConsumers.size()
                << " factorizations=" << execution.schurFactorizations
                << " rhs_solves=" << execution.schurRightHandSides
                << " fill_entries=" << execution.schurFillEntries;
      if (pointColumns)
        std::cerr << " direction=fixed_state_point chart_certificate=physical_value_pass";
      else
        std::cerr << " response_amplification=" << maximumResponseAmplification;
      std::cerr << std::endl;
    }
  }
  // Capture the complete value matrix before replacing the direct terms.
  // All groups have completed this physical DAG pass; no mixed response view.
  // 中文：完整物理DAG结束后保存行尺度，再换点方向，不能混用上游响应。
  if (pass == 0 && advancePointDirection && !advancePointDirection())
    return false;
  }
  return true;
}

} // namespace marco::runtime::sundials::ida
#endif
