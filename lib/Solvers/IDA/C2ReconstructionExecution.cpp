// 中文：将当前执行组的登记绑定到私有数值布局。每次重建都以真实外部输入为准。
// English: Bind the active execution group to a private numerical layout. Each reconstruction uses the actual exterior inputs.
#include "ConstraintExecutionRuntime.h"
#include "C2ReconstructionHealth.h"
#include "../KINSOL/ComponentPartitionedClosure.h"
#include "../KINSOL/FeedbackBlockAnchor.h"
#include "../KINSOL/MonolithicClosure.h"
#include "marco/Runtime/Solvers/IDA/LinearOptions.h"
#include "marco/Runtime/Solvers/IDA/Options.h"
#include "../KINSOL/ReconstructedConditionalStart.h"
#include "../KINSOL/ReconstructedResponseBatch.h"
#include "FixedTimeExecution.h"
#include "PublicationAffineExecution.h"
#include "marco/Runtime/Simulation/Options.h"
#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <cassert>
#include <cstdlib>
#include <numeric>
#include <set>

namespace marco::runtime::sundials::ida {
thread_local const InstalledRowOperands *InstalledRowOperands::active = nullptr;
namespace {
using Core=kinsol::ReconstructedNonlinearSystem;
using Panel=kinsol::ReconstructedResponseBatch;
constexpr unsigned panelWidth=8;
using Estimate=kinsol::SparseNonlinearSystem::ConditionEstimate;
ConstraintConditionEstimate condition(const Estimate &value) {
  return {value.rank,value.minimumPivot,value.maximumPivot,value.reciprocalCondition,
          value.oneNormCondition,value.rankDeficient,true,value.sparseEstimator};
}
bool same(double a,double b) {return std::memcmp(&a,&b,sizeof(double))==0;}


uint64_t privateSide(bool event,bool continuous,const FixedTimeExecution *clock,bool certified) {
  const auto iteration=certified && clock && clock->eventExterior?clock->eventExteriorGeneration:0;
  return (iteration<<2) | (uint64_t(continuous)<<1) | uint64_t(event);
}
}

ConstraintConditionEstimate IDAInstance::C2ReconstructionExecution::worstApplicableCondition(bool hasChart) const {
  return reconstruction_health::worst(health,conditionHealth,hierarchical(),hasChart);
}

ConstraintBasisHealthAction IDAInstance::C2ReconstructionExecution::classifyHealth(bool failed,bool hasChart) const {
  // V4 health refers to every actual implicit block and remaining feedback.
  // Do not forge the V2 composed-chart estimate after eliminating its columns.
  // 中文：V4分别验证每层与反馈；不把消去后的旧chart伪填为恒等阵。
  return reconstruction_health::classify(health,conditionHealth,hierarchical(),failed,hasChart,
                                         chartResponseAmplification);
}

bool IDAInstance::prepareC2Reconstruction(ConstraintComponentExecutionRuntime &execution,
    const std::tuple<uint64_t,uint64_t,uint64_t> &key) {
  auto registered=c2Reconstructions.find(key);
  if (registered==c2Reconstructions.end()) return true;
  auto reject=[&](const char *reason) {
    std::cerr << "[IDA] c2_reconstruction_v2_invalid_active_binding group="
              << execution.executionGroupId << " reason=" << reason << std::endl;
    return false;
  };
  const auto &registeredValue=*registered->second;
  const auto &d=registeredValue.descriptor;
  // 中文：注册到初始化之间旧接口仍可修改回调或角色。只扫描块目录一次，
  // 然后以当前scope的真实ID重验绑定；不逐行扫描其它组件或展开其数组。
  // Legacy registration can change callbacks/roles before initialization.
  // Scan block metadata once, then revalidate current scoped identities. Never
  // rescan unrelated components or enumerate their arrays for each local row.
  C2ReconstructionSourceScope sourceScope;
  try {
    int32_t status=readC2ReconstructionSourceScope(key,sourceScope);
    if (status) return reject(status==MARCO_C2_V2_RESOURCE?
        "required_resource_limit":"original_scope_binding_changed");
    if (sourceScope.variables.size()!=d.variableCount || sourceScope.equations.size()!=d.equationCount)
      return reject("active_scope_coverage_changed");
    for (const auto &v:registeredValue.variables)
      if (!sourceScope.variables.count(v.variable) || v.variable>=algebraicAndStateVariablesGetters.size() ||
          algebraicAndStateVariablesGetters[v.variable].identity()!=v.originalGetter ||
          algebraicAndStateVariablesSetters[v.variable].identity()!=v.originalSetter)
        return reject("original_variable_callback_changed");
    for (const auto &e:registeredValue.equations) {
      auto metadata=sourceScope.equations.find(e.equation);
      auto variable=sourceScope.variables.find(e.selectedVariable);
      auto matching=c2EquationMatching.find({d.domain,d.epoch,d.executionGroup,e.equation});
      if (metadata==sourceScope.equations.end() || variable==sourceScope.variables.end() ||
          e.equation>=residualFunctions.size() ||
          reinterpret_cast<const void *>(residualFunctions[e.equation])!=e.originalResidual ||
          (metadata->second.matchedVariableName && variable->second &&
           *metadata->second.matchedVariableName!=*variable->second) ||
          matching==c2EquationMatching.end() || matching->second.variable!=e.selectedVariable ||
          matching->second.mapping!=e.selectedMatching)
        return reject("original_equation_or_matching_changed");
    }
    for (const auto &definition:registeredValue.definitions) {
      auto row=sourceScope.equations.find(definition.equation);
      if (row==sourceScope.equations.end() || row->second.protectedRow ||
          stateVariablesMapping.count(definition.variable))
        return reject("definition_protection_changed");
    }
    for (const auto &condition:registeredValue.conditions) {
      auto row=sourceScope.equations.find(condition.equation);
      auto actual=std::find_if(registeredValue.equations.begin(),registeredValue.equations.end(),
          [&](const auto &e){return e.equation==condition.equation;});
      if (row==sourceScope.equations.end() || !row->second.protectedRow ||
          (row->second.condition && *row->second.condition!=std::make_pair(condition.role,condition.order)) ||
          actual==registeredValue.equations.end() || actual->selectedVariable!=condition.variable ||
          actual->selectedMatching!=condition.selectedMatching || stateVariablesMapping.count(condition.variable))
        return reject("condition_source_or_actual_matching_changed");
    }
  } catch (const std::bad_alloc &) {return reject("required_allocation_failure");}
    catch (...) {return reject("active_binding_internal_failure");}
  // 中文：复用原必需KINSOL布局及AD池。此处不求值、不分解、不重新做访问
  // 分析；所有原回调和实际坐标随后逐项绑定到已验证V2描述。
  // Reuse the required KINSOL layout/AD pool without evaluating, factoring or
  // reanalyzing accesses. Bind every original callback and coordinate below.
  if (!execution.solver->initialize()) return reject("original_sparse_layout_unavailable");
  auto configuration=execution.solver->getPreparedConfiguration();
  if (!configuration || configuration->size!=execution.localScalars)
    return reject("original_layout_size_changed");
  const uint64_t n=execution.localScalars, nnz=configuration->nonZeros;
  uint64_t work=0, bytes=0, bound=0;
  if (!PreparationAccounting::multiply(n,d.variableCount+d.equationCount+d.definitionCount+16,bound) ||
      !PreparationAccounting::multiply(nnz,64,work) ||
      work>std::numeric_limits<uint64_t>::max()-bound ||
      !PreparationAccounting::multiply(work+bound,256,bytes) ||
      !requiredPreparation.charge(work+bound,bytes)) return reject("required_resource_limit");
  try {
    auto pending=std::make_unique<C2ReconstructionExecution>();
    auto &frame=*pending;
    frame.registration=&registeredValue;
    frame.layout.epoch=d.epoch;
    frame.layout.size=n;
    frame.privateForLocal.assign(n,n);
    frame.localForPrivate.reserve(n);
    frame.warm.resize(n); frame.candidate.resize(n);
    frame.response.resize(n);
    for (const auto &variable:registeredValue.variables) {
      auto first=execution.localVariableOffsets.find(variable.variable);
      if (first==execution.localVariableOffsets.end()) return reject("variable_not_local");
      uint64_t local=first->second;
      for (;local<n && execution.localScalarColumns[local].first==variable.variable;++local) {
        if (frame.privateForLocal[local]!=n) return reject("duplicate_variable_coordinate");
        frame.privateForLocal[local]=frame.localForPrivate.size();
        frame.localForPrivate.push_back(local);
      }
    }
    if (frame.localForPrivate.size()!=n ||
        std::find(frame.privateForLocal.begin(),frame.privateForLocal.end(),n)!=frame.privateForLocal.end())
      return reject("incomplete_variable_permutation");
    std::map<Equation,const MarcoC2EquationV2 *> equations;
    std::map<std::pair<Equation,Variable>,const MarcoC2JacobianV2 *> jacobians;
    for (const auto &e:registeredValue.equations) equations.emplace(e.equation,&e);
    for (const auto &j:registeredValue.jacobians) jacobians.emplace(std::make_pair(j.equation,j.variable),&j);
    frame.residuals.reserve(n);
    for (const auto &row:execution.localScalarRows) {
      auto equation=equations.find(row.first);
      if (equation==equations.end()) return reject("missing_original_row");
      frame.residuals.push_back(equation->second->evaluate);
    }
    std::vector<Variable> globalVariables(execution.localVariableIds.size());
    std::vector<Equation> globalEquations(execution.localEquationIds.size());
    for (auto [global,local]:execution.localVariableIds) {
      if (local>=globalVariables.size()) return reject("invalid_local_variable_id");
      globalVariables[local]=global;
    }
    for (auto [global,local]:execution.localEquationIds) {
      if (local>=globalEquations.size()) return reject("invalid_local_equation_id");
      globalEquations[local]=global;
    }
    using Entry=std::pair<uint64_t,C2ReconstructionExecution::Jacobian>;
    std::vector<std::vector<Entry>> rows(n);
    auto visit=[&](uint64_t row,Equation localEquation,const std::vector<int64_t> &indices,
                   uint64_t column,Variable localVariable,const std::vector<uint64_t> &coordinates,
                   kinsol::TimedJacobianFunction original,const uint64_t *seeds) {
      if (row>=n || column>=n || localEquation>=globalEquations.size() ||
          localVariable>=globalVariables.size()) return false;
      Equation globalEquation=globalEquations[localEquation];
      Variable globalVariable=globalVariables[localVariable];
      if (execution.localScalarRows[row].first!=globalEquation ||
          execution.localScalarRows[row].second!=indices ||
          execution.localScalarColumns[column].first!=globalVariable ||
          execution.localScalarColumns[column].second!=coordinates) return false;
      auto callback=jacobians.find({globalEquation,globalVariable});
      if (callback==jacobians.end() ||
          callback->second->originalJacobian!=reinterpret_cast<const void *>(original)) return false;
      rows[row].push_back({frame.privateForLocal[column],
          {callback->second->evaluate,&indices,&coordinates,seeds}});
      return true;
    };
    if (!execution.solver->visitPreparedJacobianLayout(visit))
      return reject("original_sparse_callback_or_seed_binding_changed");
    // Original callbacks and scales survive for the physical-point check.
    // The executed equality has exactly two local structural derivatives.
    // 中文：保留原回调和尺度；执行行使用证明给出的两个局部结构偏导。
    size_t originalEntries=0;
    for(const auto &row:rows) originalEntries+=row.size();
    if(originalEntries!=nnz) return reject("original_sparse_coverage_changed");
    if (!execution.transportedRows.empty()) {
      if(!chargeRequiredPreparation(n+3*execution.transportedRows.size(),
             n*sizeof(C2ReconstructionExecution::Equality)+4*execution.transportedRows.size()*sizeof(Entry)))
        return reject("required_resource_limit");
      frame.rowEqualities.assign(n,{UINT64_MAX,UINT64_MAX,0});
      for(auto row:execution.transportedRows) {
        const auto &t=execution.rowTransports[row];
        auto target=frame.privateForLocal[t.target], representative=frame.privateForLocal[t.representative];
        frame.rowEqualities[row]={target,representative,double(t.diagonal)};
        rows[row]={{target,{nullptr,nullptr,nullptr,nullptr,double(t.diagonal)}},
                   {representative,{nullptr,nullptr,nullptr,nullptr,-double(t.diagonal)}}};
      }
    }
    frame.layout.rowPointers.push_back(0);
    frame.jacobians.reserve(nnz); frame.layout.columnIndices.reserve(nnz);
    for (auto &row:rows) {
      std::sort(row.begin(),row.end(),[](const Entry &a,const Entry &b){return a.first<b.first;});
      for (const auto &entry:row) {
        frame.layout.columnIndices.push_back(entry.first);
        frame.jacobians.push_back(entry.second);
      }
      frame.layout.rowPointers.push_back(frame.jacobians.size());
    }
    std::vector<bool> eliminatedRows(n,false),eliminatedColumns(n,false);
    std::vector<const MarcoC2DefinitionV2 *> definitions;
    for (const auto &definition:registeredValue.definitions) definitions.push_back(&definition);
    std::sort(definitions.begin(),definitions.end(),[](const auto *a,const auto *b){return a->order<b->order;});
    auto columnFor=[&](Variable variable,MarcoC2CoordinateMapV2 map,
                       const std::vector<int64_t> &indices,bool allowInactive,
                       bool &inactive) -> std::optional<uint64_t> {
      inactive=false;
      std::vector<uint64_t> coordinates(variablesDimensions[variable].rank(),
          std::numeric_limits<uint64_t>::max());
      map(indices.data(),coordinates.data());
      if (allowInactive && !coordinates.empty() &&
          std::all_of(coordinates.begin(),coordinates.end(),[](uint64_t value) {
            return value==std::numeric_limits<uint64_t>::max();
          })) { inactive=true; return std::nullopt; }
      auto local=execution.localColumnIndices.find({variable,coordinates});
      if (local==execution.localColumnIndices.end()) return std::nullopt;
      return frame.privateForLocal[local->second];
    };
    std::set<Equation> definitionEquations;
    for (const auto *definition:definitions) {
      definitionEquations.insert(definition->equation);
      uint64_t active=0;
      for (uint64_t row=0;row<n;++row) {
        if (execution.localScalarRows[row].first!=definition->equation) continue;
        bool inactive=false;
        auto column=columnFor(definition->variable,definition->directDefinitionAccess,
                              execution.localScalarRows[row].second,d.version>=3,inactive);
        if (inactive) continue;
        if (!column || eliminatedRows[row] || eliminatedColumns[*column])
          return reject("definition_coordinate_or_order_changed");
        ++active;
        eliminatedRows[row]=true; eliminatedColumns[*column]=true;
        frame.layout.definitions.push_back({row,*column,double(definition->diagonal)});
        const auto peer=execution.isTransported(row) ? frame.rowEqualities[row].representative : UINT64_MAX;
        if(peer!=UINT64_MAX && (frame.rowEqualities[row].target!=*column ||
                                frame.rowEqualities[row].diagonal!=definition->diagonal))
          return reject("transported_definition_binding_changed");
        frame.definitions.push_back({*column,definition->evaluate,
            &execution.localScalarColumns[frame.localForPrivate[*column]].second,peer});
      }
      if (!active) return reject("empty_definition_fragment");
    }
    for (uint64_t row=0;row<n;++row)
      if (definitionEquations.count(execution.localScalarRows[row].first) && !eliminatedRows[row])
        return reject("incomplete_definition_row_coverage");
    std::map<uint64_t,Core::ConditionBlock> layers;
    std::map<Equation,const MarcoC2ConditionV4 *> conditionRows;
    for (const auto &c:registeredValue.conditions) conditionRows.emplace(c.equation,&c);
    for (uint64_t row=0;row<n;++row) {
      auto condition=conditionRows.find(execution.localScalarRows[row].first);
      if (condition==conditionRows.end()) continue;
      const auto &c=*condition->second;bool inactive=false;
      auto column=columnFor(c.variable,c.selectedMatching,execution.localScalarRows[row].second,false,inactive);
      if (!column || eliminatedRows[row] || eliminatedColumns[*column])
        return reject("condition_coverage_or_actual_M_changed");
      eliminatedRows[row]=true;eliminatedColumns[*column]=true;
      layers[c.order].rows.push_back(row);layers[c.order].columns.push_back(*column);
      frame.retainedResponseColumns.push_back(*column);
    }
    for (auto &[order,layer]:layers) frame.conditionBlocks.push_back(std::move(layer));
    frame.conditionHealth.resize(frame.conditionBlocks.size());
    for (uint64_t row=0;row<n;++row) {
      if (!eliminatedRows[row]) frame.layout.feedbackRows.push_back(row);
      const auto &source=execution.localScalarRows[row];
      auto metadata=sourceScope.equations.find(source.first);
      if (metadata==sourceScope.equations.end()) return reject("missing_active_role");
      if (metadata->second.protectedRow) {
        frame.layout.protectedRows.push_back(row);
        const auto *equation=equations.at(source.first);
        bool inactive=false;
        auto column=columnFor(equation->selectedVariable,equation->selectedMatching,source.second,false,inactive);
        if (!column) return reject("protected_actual_matching_changed");
        frame.layout.protectedColumns.push_back(*column);
      }
    }
    for (uint64_t column=0;column<n;++column)
      if (!eliminatedColumns[column]) {
        frame.layout.feedbackColumns.push_back(column);frame.retainedResponseColumns.push_back(column);
      }
    std::sort(frame.retainedResponseColumns.begin(),frame.retainedResponseColumns.end());
    if(!execution.transportedRows.empty()) {
      for(auto row:execution.transportedRows)
        if(!eliminatedRows[row] || std::find(frame.layout.protectedColumns.begin(),
            frame.layout.protectedColumns.end(),frame.rowEqualities[row].representative)
            !=frame.layout.protectedColumns.end()) return reject("transported_protected_coordinate");
      auto status=orderTransportedDefinitions(frame);
      if(status) return reject(status==MARCO_C2_V2_RESOURCE?
          "required_resource_limit":"transported_definition_order_invalid");
    }
    // Project the source proof onto the final CSR, after any row transport.
    // The two distinct declarations must have exactly one local column each.
    // 绑定变换后的实际列，缺列或多列不猜测；旧回调保留原求导顺序。
    const auto &families=registeredValue.families;
    // One temporary directory indexed by the existing equation ordinal.
    // Charge directory entries and the actual row/definition passes, not
    // a separate tree traversal for every lane. Check headroom first.
    // 使用当前方程号直接分派。按目录、行与定义三类遍历计费，先核实余额。
    const uint64_t owners=getNumOfVectorizedEquations();
    const __uint128_t length=n, copies=frame.layout.definitions.size();
    const __uint128_t runWork=__uint128_t(owners)+families.size()+8*length+2*copies;
    const __uint128_t runBytes=__uint128_t(owners)*sizeof(const structured::Family *)+
        length*sizeof(structured::Lane)+(length+copies)*sizeof(structured::Run);
    if (!families.empty() && runWork<=batchAnalysisWork && runBytes<=batchAnalysisStorage &&
        chargeBatchAnalysis(uint64_t(runWork),uint64_t(runBytes))) {
      std::vector<const structured::Family *> byEquation(owners);
      for (const auto &[e,f] : families) {
        if (e>=owners) return reject("structured_family_out_of_range");
        byEquation[e]=&f;
      }
      std::vector<structured::Lane> lanes(n);
      for (uint64_t r=0;r<n;++r) {
        if (execution.isTransported(r)) continue;
        auto *source=byEquation.at(execution.localScalarRows[r].first);
        auto start=frame.layout.rowPointers[r];
        if (!source || frame.layout.rowPointers[r+1]!=start+2) continue;
        auto a=frame.layout.columnIndices[start],b=frame.layout.columnIndices[start+1];
        auto id=[&](uint64_t col){return execution.localScalarColumns[frame.localForPrivate[col]].first;};
        const auto &family=*source;
        if (id(a)!=family.lhs) std::swap(a,b);
        if (id(a)==family.lhs && id(b)==family.rhs) lanes[r]={&family,a,b};
      }
      frame.residualRuns.resize(n);
      structured::plan(lanes.data(),n,frame.residualRuns.data());
      auto &defs=frame.layout.definitions;
      auto &runs=frame.definitionRuns;
      runs.resize(defs.size());
      for(size_t i=defs.size();i-->0;) {
        const auto &lane=lanes[defs[i].row];
        const bool next=i+1<defs.size();
        structured::planCopy(runs[i],next?&runs[i+1]:nullptr,lane,defs[i].column,
            next?&lanes[defs[i+1].row]:nullptr);
      }
    }
    // Reuse the validated chart roles/M, rather than treating every retained
    // feedback or highest-order coordinate as a physical chart coordinate.
    // Charge the immutable directory/mask before allocation; numeric values
    // remain trial-local and are cleared independently below/in invalidate().
    // 中文：图目录只运输既有角色／M，不把全部高阶或反馈列当状态图；
    // 先计目录与掩码费用，数值统计按trial独立失效，不缓存健康结论。
    const uint64_t chartCount=execution.conditionColumns.size();
    const uint64_t maskCount=n;
    const auto &applicable=frame.hierarchical() ? frame.retainedResponseColumns
                                                : frame.layout.feedbackColumns;
    if(execution.hasCoordinateChart!=(chartCount!=0) ||
       execution.conditionRows.size()!=chartCount)
      return reject("physical_chart_role_coverage_changed");
    uint64_t chartWork=0,chartBytes=0;
    if(!PreparationAccounting::multiply(chartCount,4,chartWork) ||
       chartWork>std::numeric_limits<uint64_t>::max()-maskCount ||
       !PreparationAccounting::multiply(chartCount,sizeof(uint64_t),chartBytes) ||
       chartBytes>std::numeric_limits<uint64_t>::max()-maskCount ||
       !requiredPreparation.charge(chartWork+maskCount,chartBytes+maskCount) ||
       !requiredPreparation.charge(applicable.size(),0))
      return reject("required_resource_limit");
    frame.chartColumns.reserve(chartCount);
    frame.responseRoles.assign(maskCount,0);
    for(uint64_t local:execution.conditionColumns) {
      if(local>=frame.privateForLocal.size()) return reject("physical_chart_coordinate_changed");
      const uint64_t column=frame.privateForLocal[local];
      if(column>=maskCount || frame.responseRoles[local])
        return reject("physical_chart_coordinate_not_unique");
      frame.chartColumns.push_back(column);
      frame.responseRoles[local]=frame.ChartRole;
      frame.layout.protectedColumns.push_back(column);
    }
    for (uint64_t column:applicable) {
      if (column>=frame.localForPrivate.size()) return reject("response_column_out_of_range");
      frame.responseRoles[frame.localForPrivate[column]] |= frame.FeedbackRole;
    }
    std::sort(frame.layout.protectedColumns.begin(),frame.layout.protectedColumns.end());
    frame.layout.protectedColumns.erase(std::unique(frame.layout.protectedColumns.begin(),
        frame.layout.protectedColumns.end()),frame.layout.protectedColumns.end());
    auto fixedStatus=prepareC2FixedExterior(execution,frame,[&](uint64_t row) {
      const auto &source=execution.localScalarRows[row];
      const auto *entry=equations.at(source.first);
      bool inactive=false;
      return columnFor(entry->selectedVariable,entry->selectedMatching,source.second,false,inactive);
    });
    if(fixedStatus) return reject(fixedStatus==MARCO_C2_V2_RESOURCE?
        "fixed_exterior_required_resource_limit":"fixed_exterior_source_binding_changed");
    // Publish an immutable binding, not a numeric solution or new ownership.
    // 中文：这里只发布验证后的表示布局；数值trial尚未开始，M和owner不变。
    execution.reconstruction=std::move(pending);
    return true;
  } catch (const std::bad_alloc &) {return reject("required_allocation_failure");}
    catch (...) {return reject("registration_callback_or_internal_failure");}
}

bool IDAInstance::finalizeC2ReconstructionInputs(ConstraintComponentExecutionRuntime &execution) {
  if (!execution.reconstruction) return true;
  // Cross-group propagation determines the actual external input closure after
  // the local/private plan is prepared. Its immutable layout and numeric
  // snapshots must agree; a direct-access count is not a capacity certificate.
  // Re-run for every newly built epoch layout; rollback retains the complete
  // accepted layout, while its numeric trial is invalidated separately.
  // 中文：本地计划之后的跨组传播才确定真实外部输入；直接访问数目不能证明容量。
  // 每个新epoch重建绑定；回滚运输完整旧布局，数值trial另行失效。
  for (const auto &column:execution.outerCouplingColumns) {
    if (column.first>=algebraicAndStateVariablesGetters.size() ||
        !algebraicAndStateVariablesGetters[column.first]) return false;
    auto state=stateVariablesMapping.find(column.first);
    if (state!=stateVariablesMapping.end() &&
        (state->second>=derivativeVariablesGetters.size() ||
         !derivativeVariablesGetters[state->second])) return false;
  }
  uint64_t work,bytes;
  if (!PreparationAccounting::multiply(execution.outerCouplingColumns.size(),2,work) ||
      !PreparationAccounting::multiply(work,sizeof(double),bytes) ||
      !chargeRequiredPreparation(work,bytes)) return false;
  auto &frame=*execution.reconstruction;
  frame.externalValues.resize(execution.outerCouplingColumns.size());
  frame.externalDerivatives.resize(execution.outerCouplingColumns.size());
  if (!execution.dependencies.empty() || execution.outerCouplingColumns.empty()) return true;
  const auto &columns=execution.outerCouplingColumns;
  const auto &runs=execution.externalColumnToLocalRows;
  if (runs.size()!=columns.size()) return false;
  const size_t size=execution.externalReads.size()+columns.size()+1;
  if (!chargeRequiredPreparation(size,8*size)) return false;
  std::vector<uint64_t> offsets;
  offsets.reserve(columns.size()+1);
  frame.stableRows.reserve(execution.externalReads.size());
  offsets.push_back(0);
  for (const auto &rows:runs) {
    frame.stableRows.insert(frame.stableRows.end(),rows.begin(),rows.end());
    offsets.push_back(frame.stableRows.size());
  }
  const __uint128_t responses=__uint128_t(execution.localScalars)*columns.size();
  const __uint128_t cells=responses+execution.localScalars;
  if (cells>UINT64_MAX/sizeof(double) ||
      !chargeRequiredPreparation(uint64_t(cells),uint64_t(cells)*sizeof(double))) return false;
  frame.exteriorRhs.resize(execution.localScalars);
  frame.stableColumnOffsets = std::move(offsets);
  return true;
}

bool IDAInstance::stableBlockResponses(ConstraintComponentExecutionRuntime &execution,
    realtype time, bool ratePass, C2StableResponseAssembly &assembly) {
  auto &frame = *execution.reconstruction;
  const auto &trial = frame.trial;
  if (!frame.current || !same(trial.time, time) || !frame.core->getOriginalJacobian(trial))
    return false;
  const bool integrating=assembly.integrationAlpha.has_value();
  if (!execution.dependencies.empty() || (integrating && ratePass)) return false;
  if (ratePass) {
    if (assembly.trial.generation != trial.generation || assembly.trial.epoch != trial.epoch ||
        assembly.trial.side != trial.side || !same(assembly.trial.time, time) ||
        assembly.direct.size() != frame.stableRows.size()) return false;
  } else {
    assembly.trial = trial;
    if (!integrating) {
      assembly.direct.resize(frame.stableRows.size());
      ++frame.stableAssemblies;
    }
  }
  // 中文：仅复用容量。首遍重算各列，失败不保留部分响应。
  // Reuse capacity only. Every first pass recomputes every column for the
  // current trial. Only the checked identical direction below can read
  // an earlier numeric result. No partial response survives a failure.
  struct Guard {
    decltype(execution.totalResponses) &columns;
    bool complete=false;
    ~Guard() { if (!complete) columns.clear(); }
  } guard{execution.totalResponses};
  auto &rhs=frame.exteriorRhs;
  if (rhs.size()!=execution.localScalars) return false;
  std::fill(rhs.begin(),rhs.end(),0.0);
  // English: Borrow uncommitted columns in row order. Validate the entire panel before overwriting it and discard all columns on failure.
  // 暂借本次尚未提交的列保留原行次序。批解先验完所有列才覆写，
  // 值和率属于不同调用。只要一次失败，外层 Guard 丢弃全部列。
  std::array<Panel::Vector *, panelWidth> pending{};
  // A checked answer belongs only to this stack frame, factor and seed pass.
  // Do not manufacture a zero solution: even signed zeros depend on pivots.
  // 中文：每列都执行原回调。仅复用同次装配内、已验过原行的逐位同一右端。
  auto &blocks=assembly.blocks;
  auto &split=blocks.factor;
  const auto *matrix=frame.core->getOriginalJacobian(assembly.trial);
  const auto settings=execution.solver->getPreparedConfiguration();
  const auto n=execution.localScalars;
  const bool partitioned=matrix && settings && n<=32768 &&
      execution.componentOuterCouplingColumns.size()>1 &&
      std::fegetround()==FE_TONEAREST &&
      ((ratePass && blocks.active()) ||
       split.build(n,frame.layout.rowPointers,frame.layout.columnIndices,*matrix));
  if (blocks.active() && !partitioned) return false;
  if (partitioned && blocks.eligible && !ratePass &&
      std::is_sorted(execution.outerCouplingColumns.begin(),execution.outerCouplingColumns.end()) &&
      std::all_of(execution.externalColumnToLocalRows.begin(),
                  execution.externalColumnToLocalRows.end(),[](const auto &r){return r.size()<=16;})) {
    const auto count=execution.outerCouplingColumns.size();
    const uint64_t bound=16*uint64_t(frame.stableRows.size());
    if (!chargeRequiredPreparation(bound+count,16*bound+sizeof(ActiveBlockResponses::Column)*count))
      return false;
    blocks.columns.resize(count);
    execution.totalResponses.clear();
    ++execution.blockFactors;
  }
  std::vector<uint64_t> touched;
  Panel::Vector *firstPositiveZero = nullptr;
  const Panel::Vector *checkedPositiveZero = nullptr;
  unsigned count = 0;
  auto sideMatches = [&]() {
    if (!(frame.trial.side >> 2) || frame.trial.side == privateSide(
            modelEventConsistencyActive, continuousEventSideEntered,
            fixedTimeExecution.get(), frame.fixedExterior.source != nullptr)) return true;
    frame.invalidate();
    return false;
  };
  // Never split any generated scalar callback. Only completed external
  // columns, independent for this trial, can cross the worker boundary.
  // 片内保留原算术次序。小面板的总工作量不足以偿付调度，留在调用线程。
  const auto terms=frame.layout.columnIndices.size();
  auto flush = [&]() {
    if (!count) return true;
    ThreadPool *pool = count >= 4 && terms >= (49152u / count) ? &threadPool : nullptr;
    if (!frame.current || !sideMatches() ||
        !frame.core->getOriginalJacobian(assembly.trial) ||
        !frame.responsePanel->solve(assembly.trial, pending.data(), pending.data(), count, pool))
      return false;
    for (unsigned j = 0; j < count; ++j) {
      auto &out = *pending[j];
      frame.response.swap(out);
      for (size_t k = 0; k < frame.localForPrivate.size(); ++k)
        out[frame.localForPrivate[k]] = frame.response[k];
      if (&out == firstPositiveZero) checkedPositiveZero = &out;
    }
    execution.schurRightHandSides += count;
    count = 0;
    return true;
  };
  for (size_t j = 0; j < execution.outerCouplingColumns.size(); ++j) {
    const auto &column = execution.outerCouplingColumns[j];
    bool identical = ratePass && !stateVariablesMapping.count(column.first);
    bool positiveZero = true;
    const auto begin = frame.stableColumnOffsets[j], end = frame.stableColumnOffsets[j + 1];
    for (size_t k = begin; k < end; ++k) {
      auto row = frame.stableRows[k];
      const auto &[equation, indices] = execution.localScalarRows[row];
      double value = 0;
      if (!evaluateConstraintJacobian(execution, equation, indices, column, time,
              assembly.integrationAlpha.value_or(0), value,
              ratePass ? JacobianPurpose::FixedStatePoint : JacobianPurpose::Integration) ||
          !std::isfinite(value)) return false;
      rhs[row] = 0.0 + value;
      positiveZero &= same(rhs[row], 0.0);
      if (integrating) continue;
      if (!ratePass) assembly.direct[k] = rhs[row];
      else identical = identical && same(assembly.direct[k], rhs[row]);
    }
    if (!frame.current || frame.trial.generation != assembly.trial.generation ||
        !frame.core->getOriginalJacobian(assembly.trial)) return false;
    if (blocks.active()) {
      if (!sideMatches()) return false;
      if (identical) {
        ++frame.stableRepeatedDirections;
      } else {
        auto &out=blocks.columns[j].entries;
        out.clear();
        touched.assign(frame.stableRows.begin()+begin,frame.stableRows.begin()+end);
        if (!ratePass) out.reserve(16*touched.size());
        if (!split.scatter(frame,*matrix,touched,rhs,
              [&](uint32_t i,double v){out.emplace_back(i,v);},settings->functionNormTolerance)) {
          // A small-block defect failure still has the original checked solve.
          // 仅失败方向退回完整原行求解，不能消费部分散射结果。
          out.clear();
          std::vector<double> full;
          if (!chargeRequiredPreparation(n,40*uint64_t(n)) ||
              !solveC2ReconstructionResponse(execution,rhs,full)) return false;
          for (uint32_t i=0;i<n;++i) out.emplace_back(i,full[i]);
          ++execution.schurRightHandSides;
        } else {
          ++execution.blockDirections;
          execution.blockEntries+=out.size();
        }
      }
      for (size_t k=begin;k<end;++k) rhs[frame.stableRows[k]]=0;
      continue;
    }
    auto &response=execution.totalResponses[column];
    if (partitioned && !identical && end-begin<=16) {
      if (!sideMatches()) return false;
      touched.assign(frame.stableRows.begin()+begin,frame.stableRows.begin()+end);
      if (!split.respond(frame,*matrix,touched,rhs,response,settings->functionNormTolerance) &&
          !solveC2ReconstructionResponse(execution,rhs,response)) return false;
      ++execution.schurRightHandSides;
    } else if (frame.responsePanel && !identical) {
      if (!sideMatches()) return false;
      const bool comparable = positiveZero && std::fegetround() == FE_TONEAREST;
      if (comparable && checkedPositiveZero) {
        response = *checkedPositiveZero;
        ++frame.stableRepeatedDirections;
      } else {
        if (comparable && !firstPositiveZero) firstPositiveZero = &response;
        response = rhs;
        pending[count++] = &response;
        if (count == panelWidth && !flush()) return false;
      }
    } else if (integrating) {
      // 中文：积分仍沿原因子回代，保留有符号零。发表时的子集调度无此保证。
      // Keep the integration factor application, including signed zeros.
      // The publication-only subset schedule need not reproduce zero signs.
      if (!solveC2ReconstructionResponse(execution,rhs,response)) return false;
      ++execution.schurRightHandSides;
    } else if (identical) {
      if (response.size()!=execution.localScalars) return false;
      ++frame.stableRepeatedDirections;
    } else {
      // 中文：按形成右端的同一真实外部读取转置传播方向，原偏导回调的顺序不变。
      // Supply the same exact transposed exterior reads that formed this RHS.
      // Original derivative callbacks ran in order. Only the existing factors'
      // structural propagation is specialized for this particular direction.
      if (!sideMatches()) return false;
      if (!kinsol::ReconstructedResponseBatch::solveExterior(*frame.core,frame.trial,
              frame.stableColumnOffsets,frame.stableRows,j,rhs,frame.response,
              [this](uint64_t work,uint64_t bytes) {
                return work<=batchAnalysisWork && bytes<=batchAnalysisStorage &&
                       chargeBatchAnalysis(work,bytes);
              })) return false;
      response.resize(execution.localScalars);
      for (size_t k=0;k<frame.localForPrivate.size();++k)
        response[frame.localForPrivate[k]]=frame.response[k];
      ++execution.schurRightHandSides;
    }
    for (size_t k = begin; k < end; ++k) rhs[frame.stableRows[k]] = 0.0;
  }
  if (!flush()) return false;
  guard.complete=blocks.active() || execution.totalResponses.size()==execution.outerCouplingColumns.size();
  return guard.complete;
}

bool IDAInstance::C2ReconstructionExecution::matchesExterior(
    const IDAInstance &owner,const ConstraintComponentExecutionRuntime &execution) const {
  if (externalValues.size()!=execution.outerCouplingColumns.size() ||
      externalDerivatives.size()!=execution.outerCouplingColumns.size()) return false;
  for (size_t i=0;i<execution.outerCouplingColumns.size();++i) {
    const auto &column=execution.outerCouplingColumns[i];
    auto state=owner.stateVariablesMapping.find(column.first);
    if (!same(externalValues[i],owner.algebraicAndStateVariablesGetters[column.first](column.second.data())) ||
        (state!=owner.stateVariablesMapping.end() &&
         !same(externalDerivatives[i],owner.derivativeVariablesGetters[state->second](column.second.data()))))
      return false;
  }
  return true;
}

int IDAInstance::solveC2Reconstruction(ConstraintComponentExecutionRuntime &execution,realtype time) {
  auto &frame=*execution.reconstruction;
  if (frame.originalRows.active) {
    std::cerr << "[IDA] reentrant fixed-exterior row evaluation\n";
    return -1;
  }
  frame.originalRows.resourceFailure=false;
  const uint64_t completed=fixedTimeExecution && fixedTimeExecution->publication ?
      fixedTimeExecution->publication->completedGeneration(time) : 0;
  const bool recovered=completed!=0;
  auto reject=[&](const char *reason,int status=-1) {
    if (frame.originalRows.resourceFailure) {
      reason="required_original_row_evaluation_resource_limit";
      status=-1;
    }
    frame.invalidate();
    std::cerr << "[IDA] c2_reconstruction_v2_failed group=" << execution.executionGroupId
              << " time=" << time << " reason=" << reason << std::endl;
    return status;
  };
  if (frame.externalValues.size()!=execution.outerCouplingColumns.size() ||
      frame.externalDerivatives.size()!=execution.outerCouplingColumns.size())
    return reject("external_layout_binding_changed");
  for (uint64_t i=0;i<execution.localScalars;++i) {
    const auto &column=execution.localScalarColumns[frame.localForPrivate[i]];
    frame.warm[i]=algebraicAndStateVariablesGetters[column.first](column.second.data());
  }
  // The owner has just checked its point, active roles, event side and epoch.
  // Reuse local completion only inside this generation. The original outer
  // rows and both external derivative callbacks still run for each consumer.
  // 中文：仅在原事务内借用同代已验的闭合局部值；外部两个导数方向仍分别执行。
  const bool stableCompletion=recovered && frame.fixedExterior.source &&
      frame.fixedExterior.source==fixedTimeExecution->publication.get() &&
      !frame.stableColumnOffsets.empty() && execution.dependencies.empty() &&
      continuousEventSideEntered && !physicalEventEntry && !modelEventConsistencyActive &&
      !pendingBasisSwitch && !evaluatingBasisCandidate &&
      fixedTimeExecution->point && fixedTimeExecution->point->isActive();
  if (fixedTimeExecution && fixedTimeExecution->dense.preparing) {
    if (!stableCompletion || !fixedTimeExecution->point->smoothTrial())
      return reject("missing_dense_completion");
    return verifyDenseReconstruction(execution, time);
  }
  if (stableCompletion && frame.current && frame.completedPointGeneration==completed) {
    const uint64_t count=execution.outerCouplingColumns.size();
    const __uint128_t work=__uint128_t(execution.localScalars)+3*__uint128_t(count)+1;
    if (work>UINT64_MAX || !chargeRequiredPreparation(uint64_t(work)))
      return reject("required_completed_group_validation_resource_limit");
    if (frame.trial.epoch==basisEpoch && same(frame.trial.time,time) &&
        frame.warm.size()==frame.candidate.size() &&
        std::memcmp(frame.warm.data(),frame.candidate.data(),frame.warm.size()*sizeof(double))==0 &&
        frame.matchesExterior(*this,execution)) {
      if (!frame.core || !frame.core->getOriginalJacobian(frame.trial) ||
          !frame.core->qualifyRecovered(frame.trial))
        return reject("completed_group_lost_original_binding");
      return 0;
    }
  }
  frame.completedPointGeneration=0;
  if (!frame.core) {
    if (!frame.hierarchical() && !execution.solver->configureInitializationAnchorScalingImpl(time,false))
      return reject("original_anchor_FJ_unavailable");
    auto configuration=execution.solver->getPreparedConfiguration();
    if (!configuration) return reject("original_configuration_unavailable");
    Core::Configuration config;
    config.solver=*configuration;
    config.nominals.resize(execution.localScalars);
    for (uint64_t i=0;i<execution.localScalars;++i)
      config.nominals[i]=execution.solver->getScalarVariableNominal(frame.localForPrivate[i]);
    config.originalResidualScale=execution.solver->nonlinearSystem->getResidualScale();
    // 中文：经源证明不依赖活动仿射坐标的直接定义行只需核对全部直接输入，其他行核对完整点。
    // Both consumers use the very same original function and private CSR.
    // A source-certified directed row has no read of the moving affine
    // coordinates. Such a row can survive the local affine substitution if
    // every directed input is bit-identical. The other rows require the
    // complete original point. Never borrow a numerical result across calls.
    auto originalRows=[this,&frame,&execution](bool jacobian,double t,const double *values,
        const std::vector<uint64_t> *requested,double *out) -> Core::Evaluation {
      auto &lease=frame.originalRows;
      const auto &layout=frame.layout;
      const uint64_t count=requested ? requested->size() : layout.size;
      if (lease.active) {
        if (!same(t,frame.trial.time)) return Core::Evaluation::CallbackFailure;
        const __uint128_t work=5*__uint128_t(layout.size)+count+
            (jacobian ? layout.columnIndices.size() : count);
        if (work>UINT64_MAX || !chargeRequiredPreparation(uint64_t(work))) {
          lease.resourceFailure=true;
          return Core::Evaluation::CallbackFailure;
        }
        if (!lease.observed || std::memcmp(lease.point.data(),values,layout.size*sizeof(double))) {
          const bool sameDirected=lease.observed && std::all_of(frame.fixedExterior.directed.begin(),
              frame.fixedExterior.directed.end(),[&](const auto &step) {
                return same(lease.point[step.column],values[step.column]);
              });
          if (sameDirected) {
            for (uint64_t row:frame.fixedExterior.rows) lease.ready[row]=0;
          } else {
            std::fill(lease.ready.begin(),lease.ready.end(),0);
          }
          std::copy_n(values,layout.size,lease.point.begin());
          lease.observed=true;
        }
      }
      const uint8_t flag=jacobian ? 2 : 1;
      const auto context=frame.registration->descriptor.context;
      const bool installed = InstalledRowOperands::matches(&frame, frame.trial.generation);
      const uint64_t sourceGeneration = jacobian && installed ?
          InstalledRowOperands::source(&frame,frame.trial.generation) : 0;
      // 中文：恢复检查直接读取登记值，不重新缩放或重建反馈坐标。
      // beginRecovered copied precisely the registered getters into this point.
      // Its inspect path never unscales feedback values or reconstructs them.
      assert(!installed || !std::memcmp(values,frame.warm.data(),layout.size*sizeof(double)));
      static const bool trace = std::getenv("MARCO_C2_TRACE_INSTALLED_ROWS") != nullptr;
      if (installed && trace)
        std::cerr << "[ida-installed-rows] t=" << t << " jacobian=" << jacobian
                  << " rows=" << count << '\n';
      uint64_t nextSweep=0;
      for (uint64_t position=0;position<count;++position) {
        const uint64_t row=requested ? (*requested)[position] : position;
        if (row>=layout.size) return Core::Evaluation::CallbackFailure;
        const bool known=lease.active && (lease.ready[row]&flag);
        // A transported partial belongs to the original owner, never to a tile.
        // 中文：有共享偏导来源时，仍交原消费者按实际代次核验。
        if (jacobian && !known && !sourceGeneration && callbackFrames && position>=nextSweep &&
            callbackFrames->local(execution,frame,installed,t,values,requested,out,position,nextSweep))
          continue;
        if (jacobian) {
          const auto first=layout.rowPointers[row],last=layout.rowPointers[row+1];
          if (known) {
            std::copy(lease.jacobian.begin()+first,lease.jacobian.begin()+last,out+first);
          } else {
            for (auto k=first;k<last;++k) {
              const auto &binding = frame.jacobians[k];
              if (installed && binding.evaluate) {
                const auto equation = execution.localScalarRows[row].first;
                const auto local = frame.localForPrivate[layout.columnIndices[k]];
                const auto variable = execution.localScalarColumns[local].first;
                if (sourceGeneration) {
                  const auto r = getEquationFlatIndex(*binding.rows,equationRanges[equation]);
                  const auto c = getVariableFlatIndex(variablesDimensions[variable],*binding.columns);
                  const int shared = fixedTimeExecution->publication->readPartial(sourceGeneration,
                      equation,r,variable,c,false,out[k],
                      PublicationAffineExecution::PartialConsumer::LocalRows);
                  if (shared < 0) return Core::Evaluation::CallbackFailure;
                  if (shared > 0) continue;
                }
                const auto original = jacobianFunctions[equation][variable].first;
                out[k] = original(t,binding.rows->data(),binding.columns->data(),
                                  0,execution.solver->memoryPoolId,binding.seeds);
              } else {
                out[k]=binding.value(context,t,values,execution.solver->memoryPoolId);
              }
              if (!std::isfinite(out[k])) return Core::Evaluation::DomainFailure;
            }
            if (lease.active) std::copy(out+first,out+last,lease.jacobian.begin()+first);
          }
        } else if (known) {
          out[row]=lease.residual[row];
        } else {
          if (!frame.residualRuns.empty() && frame.residualRuns[row].length>1) {
            const auto &run=frame.residualRuns[row];
            const auto cap=std::min<uint64_t>(count-position,run.length);
            uint64_t len=1;
            while (len<cap && (!requested || (*requested)[position+len]==row+len) &&
                   !(lease.active && (lease.ready[row+len]&flag))) ++len;
            if (len>1) {
              if (structured::dispatch(run,MARCO_RANGE_RESIDUAL,t,values,out+row,len,&threadPool))
                return Core::Evaluation::CallbackFailure;
              for (auto i=row;i<row+len;++i) {
                if (!std::isfinite(out[i])) return Core::Evaluation::DomainFailure;
                if (lease.active) {lease.residual[i]=out[i]; lease.ready[i]|=flag;}
              }
              position+=len-1;
              continue;
            }
          }
          const auto &[equation, coordinates] = execution.localScalarRows[row];
          const bool transported = !frame.rowEqualities.empty() &&
                                   frame.rowEqualities[row].target != UINT64_MAX;
          out[row] = installed && !transported
              ? residualFunctions[equation](t,coordinates.data())
              : frame.rowValue(row,t,values,coordinates.data());
          if (!std::isfinite(out[row])) return Core::Evaluation::DomainFailure;
          if (lease.active) lease.residual[row]=out[row];
        }
        if (lease.active) lease.ready[row]|=flag;
      }
      return Core::Evaluation::Success;
    };
    Core::Callbacks callbacks;
    auto define=[this,&frame](double t,double *values,const std::vector<uint64_t> *requested) {
      const auto &d=frame.registration->descriptor;
      const size_t count=requested?requested->size():frame.definitions.size();
      for (size_t pos=0;pos<count;++pos) {
        auto index=requested?(*requested)[pos]:pos;
        if (index>=frame.definitions.size()) return Core::Evaluation::CallbackFailure;
        if (!frame.definitionRuns.empty() && frame.definitionRuns[index].length>1) {
          const auto &run=frame.definitionRuns[index];
          auto cap=std::min<uint64_t>(count-pos,run.length);
          size_t len=1;
          while (len<cap && (!requested || (*requested)[pos+len]==index+len)) ++len;
          if (len>1) {
            if (structured::dispatch(run,MARCO_RANGE_C2_RECOVER,t,values,values+run.target,len,&threadPool))
              return Core::Evaluation::CallbackFailure;
            for(size_t i=0;i<len;++i)
              if (!std::isfinite(values[run.target+i])) return Core::Evaluation::DomainFailure;
            pos+=len-1;
            continue;
          }
        }
        const auto &definition=frame.definitions[index];
        double value=definition.value(d.context,t,values);
        if (!std::isfinite(value)) return Core::Evaluation::DomainFailure;
        values[definition.column]=value;
      }
      return Core::Evaluation::Success;
    };
    callbacks.reconstruct=[define](double t,double *values) {return define(t,values,nullptr);};
    callbacks.residual=[originalRows](double t,const double *values,double *out) {
      return originalRows(false,t,values,nullptr,out);
    };
    callbacks.jacobian=[originalRows](double t,const double *values,double *out) {
      return originalRows(true,t,values,nullptr,out);
    };
    Core::Failure failure;
    auto charge=[&](uint64_t work,uint64_t bytes){return requiredPreparation.charge(work,bytes);};
    if (frame.hierarchical()) {
      Core::HierarchicalCallbacks hierarchy;
      hierarchy.original=std::move(callbacks);
      hierarchy.definitions=[define](double t,double *values,const std::vector<uint64_t> &rows) {
        return define(t,values,&rows);
      };
      hierarchy.residualRows=[originalRows](double t,const double *values,
          const std::vector<uint64_t> &rows,double *out) {
        return originalRows(false,t,values,&rows,out);
      };
      hierarchy.jacobianRows=[originalRows](double t,const double *values,
          const std::vector<uint64_t> &rows,double *out) {
        return originalRows(true,t,values,&rows,out);
      };
      hierarchy.condition=[this,&frame,&execution](uint64_t i,const Estimate &value) {
        if (i>=frame.conditionHealth.size()) return false;
        frame.conditionHealth[i]=condition(value);
        const auto &health=frame.conditionHealth[i];
        bool unsafe=requiresDynamicStateSelection(health,false);
        bool request=shouldRequestConstraintStateSetSwitch(health,false) &&
            execution.hasSwitchCandidate && !evaluatingBasisCandidate;
        if (unsafe || request) {
          // The core and its callbacks outlive their creation trial. The
          // active frame is rebound before begin(), including event sides.
          // 中文：core回调跨trial存活；begin前已重绑frame，使用本次时间及事件侧。
          requestConstraintBasisSwitch(execution,frame.trial.time,"condition_layer",health,"reconstructed_condition_health");
          return false;
        }
        return true;
      };
      frame.core=Core::createHierarchical(Core::HierarchicalLayoutView{frame.layout,frame.conditionBlocks},
          config,std::move(hierarchy),charge,failure);
    } else frame.core=Core::create(frame.layout,config,std::move(callbacks),charge,failure);
    if (!frame.core) return reject(failure==Core::Failure::ResourceLimit?
        "required_core_resource_limit":"definition_DAG_or_configuration_invalid");
    if (frame.hierarchical() && frame.fixedExterior.source && execution.dependencies.empty() &&
        !simulation::getOptions().debug && c2Local()!=C2Local::Hierarchical)
      kinsol::MonolithicClosure::attach(*frame.core,c2Local()==C2Local::Monolithic,
                                       simulation::getOptions().profiling,charge);
    if (!frame.stableColumnOffsets.empty() && execution.outerCouplingColumns.size() >= panelWidth) {
      frame.responsePanel = Panel::prepare(*frame.core, panelWidth,
          [this](uint64_t work, uint64_t bytes) {
            return work <= batchAnalysisWork && bytes <= batchAnalysisStorage &&
                   chargeBatchAnalysis(work, bytes);
          });
      if (simulation::getOptions().profiling)
        std::cerr << "[c2-panel] width=" << (frame.responsePanel ? panelWidth : 0)
                  << " rows=" << execution.localScalars << std::endl;
      const auto nnz=frame.layout.columnIndices.size();
      if (nnz && nnz<=batchAnalysisWork && nnz<=batchAnalysisStorage/sizeof(double) &&
          chargeBatchAnalysis(nnz,nnz*sizeof(double))) {
        try { frame.sensitivityMatrix.resize(nnz); }
        catch (const std::bad_alloc &) { /* keep full probing */ }
      }
    }
  }
  if (frame.generation==std::numeric_limits<uint64_t>::max()) return reject("trial_generation_exhausted");
  const auto side=privateSide(modelEventConsistencyActive,continuousEventSideEntered,
                              fixedTimeExecution.get(),frame.fixedExterior.source!=nullptr);
  frame.trial={frame.layout.epoch,++frame.generation,side,time};
  frame.current=false;
  frame.health={};
  frame.chartResponseAmplification.reset();
  for (auto &condition:frame.conditionHealth) condition={};
  const bool continuousTrial=continuousEventSideEntered && modelEvents.isInitialized() &&
      !modelEventConsistencyActive && !pendingBasisSwitch && !evaluatingBasisCandidate && !physicalEventEntry;
  const auto *event=frame.fixedExterior.source && fixedTimeExecution?fixedTimeExecution->eventExterior:nullptr;
  auto validEvent=[&] {
    return modelEvents.isInitialized() && modelEventConsistencyActive && physicalEventEntry &&
        !pendingBasisSwitch && !evaluatingBasisCandidate && event->matches(time,basisEpoch,modelEvents.state());
  };
  if(event) {
    uint64_t work;
    if(!PreparationAccounting::multiply(modelEvents.size(),4,work) || !chargeRequiredPreparation(work))
      return reject("fixed_exterior_event_check_resource_limit");
    if(!validEvent()) return reject("fixed_exterior_event_binding_changed");
  }
  const bool direct=!recovered && frame.fixedExterior.source && (continuousTrial || event);
  kinsol::MonolithicClosure::select(*frame.core,continuousTrial && !event &&
      (direct || stableCompletion) && !forceFullPublication(),frame.trial);
  auto &lease=frame.originalRows;
  lease.observed=false;
  struct EndRowEvaluation {
    C2ReconstructionExecution::OriginalRows &lease;
    ~EndRowEvaluation() { lease.active=lease.observed=false; }
  } endRowEvaluation{lease};
  if (direct && !event && continuousTrial) {
    const uint64_t n=frame.layout.size,nnz=frame.jacobians.size();
    if (lease.ready.empty()) {
      const __uint128_t bytes=__uint128_t(n)*(2*sizeof(double)+sizeof(uint8_t))+
                              __uint128_t(nnz)*sizeof(double);
      if (bytes>UINT64_MAX || !chargeRequiredPreparation(n+nnz,uint64_t(bytes)))
        return reject("required_original_row_capacity");
      lease.point.resize(n);
      lease.residual.resize(n);
      lease.jacobian.resize(nnz);
      lease.ready.resize(n);
    }
    lease.active=true;
  }
  if(direct) {
    const int rc=evaluateC2DirectedRows(execution,time);
    if(rc) return reject(rc==-2?"fixed_exterior_required_resource_limit":rc<0?
        "fixed_exterior_stale_roles":"fixed_exterior_direct_domain",rc>0?1:-1);
  }
  if (!((recovered || direct)?frame.core->beginRecovered(frame.trial,frame.warm):
                   frame.core->begin(frame.trial,frame.warm)))
  {
    auto failure=frame.core->getFailure();
    std::cerr << "[IDA] c2_private_trial_rejected core_failure=" << unsigned(failure)
              << " condition_blocks=" << frame.conditionBlocks.size() << std::endl;
    bool recoverable=failure==Core::Failure::DomainFailure || failure==Core::Failure::NumericalFailure ||
        failure==Core::Failure::OriginalResidualFailure;
    return reject("private_definition_or_input_failure",recoverable && !pendingBasisSwitch?1:-1);
  }
  auto inspect=[&](bool post,bool installedPoint=true) {
    // Same row owner and seed maps as publication. In a private stable trial
    // install only the current local columns, and undo *all* writes before
    // returning to the coordinator. No cached partial crosses this binding.
    // 中文：只在本次连续侧检查中借用原读写坐标，退出恢复，不向外公布。
    const bool bind = installedPoint && direct && !event && !post && continuousTrial &&
        frame.registration->hasStableBlock && !frame.stableColumnOffsets.empty() &&
        execution.dependencies.empty();
    auto column = [&](size_t i) -> const auto & {
      return execution.localScalarColumns[frame.localForPrivate[i]];
    };
    auto restore = [&](size_t count) {
      while (count) {
        const auto &c = column(--count);
        algebraicAndStateVariablesSetters[c.first](lease.saved[count], c.second.data());
      }
    };
    struct Unbind {
      decltype(restore) &undo;
      size_t count = 0;
      ~Unbind() { undo(count); }
    } scoped{restore};
    if (bind) {
      const auto n = frame.warm.size();
      if (n>UINT64_MAX/sizeof(double) ||
          !chargeRequiredPreparation(4*n,lease.saved.empty()?n*sizeof(double):0)) {
        lease.resourceFailure=true;
        return false;
      }
      if (lease.saved.empty()) lease.saved.resize(n);
      for (size_t i=0;i<n;++i) {
        const auto &c = column(i);
        lease.saved[i]=algebraicAndStateVariablesGetters[c.first](c.second.data());
        ++scoped.count;
        algebraicAndStateVariablesSetters[c.first](frame.warm[i],c.second.data());
      }
      for (size_t i=0;i<n;++i) {
        const auto &c = column(i);
        if (!same(frame.warm[i],algebraicAndStateVariablesGetters[c.first](c.second.data())))
          return false;
      }
    }
    const bool installed = bind || (installedPoint && stableCompletion && frame.registration->hasStableBlock &&
                           !post);
    auto *publication = fixedTimeExecution ? fixedTimeExecution->publication.get() : nullptr;
    const uint64_t sourceGeneration = !bind && installed && publication && publication->hasSharedPartials() ?
        publication->arithmeticGeneration(time) : 0;
    InstalledRowOperands operands(installed ? &frame : nullptr, frame.trial.generation,sourceGeneration);
    // All callbacks in this private solve share the already bound external
    // inputs. Post-validation may reuse identical evaluations, not a prior
    // trial or an unchecked candidate. The original health checks still run.
    // 中文：同次私有求解输入未变时复用求值；原式/健康仍检查，不借旧trial。
    if (post ? !frame.core->factorizeCurrent(frame.trial) : !frame.core->inspect(frame.trial)) return false;
    Estimate feedback,raw,composed,sensitivity;
    if (!frame.core->estimateFeedbackCondition(feedback)) return false;
    if (!post && frame.hierarchical() && !frame.feedbackAnchorAssessed) {
      frame.feedbackAnchorAssessed=true;
      const auto width=frame.layout.feedbackColumns.size();
      if (!feedback.rankDeficient && feedback.rank==width &&
          std::isfinite(feedback.oneNormCondition) &&
          requiresDynamicStateSelection(condition(feedback),false)) {
        using Anchor=kinsol::FeedbackBlockAnchor;
        auto charge=[&](uint64_t work,uint64_t bytes) {
          return chargeRequiredPreparation(work,bytes);
        };
        auto admissible=[&](const Estimate &value) {
          return !value.rankDeficient && value.rank==width &&
              std::isfinite(value.oneNormCondition) &&
              !requiresDynamicStateSelection(condition(value),false);
        };
        auto status=Anchor::prepare(*frame.core,frame.trial,charge,admissible,feedback);
        if (status!=Anchor::Result::Applied && status!=Anchor::Result::Unchanged) {
          const char *reason=status==Anchor::Result::Budget?"required_resource_limit":
              status==Anchor::Result::Allocation?"allocation_failed":
              status==Anchor::Result::Invalid?"invalid_binding":"numerical_preparation_failed";
          std::cerr << "[IDA] c2_feedback_reference_failed group=" << execution.executionGroupId
                    << " reason=" << reason << std::endl;
          return false;
        }
      }
    }
    frame.health.feedback=condition(feedback);
    if (execution.hasCoordinateChart) {
      if (!frame.core->estimateChartCondition(execution.conditionRows,frame.chartColumns,raw)) return false;
      frame.health.originalChart=condition(raw);
      if (!frame.hierarchical()) {
        if (!frame.core->estimateReducedChartCondition(execution.conditionRows,frame.chartColumns,composed)) return false;
        frame.health.composedChart=condition(composed);
      }
    }
    // 中文：系数位型、事件侧、代次变化或试探失败均须重新估计。当前反馈及图检查不可省略。
    // No sampled sparsity. A changed coefficient (including -0), event,
    // epoch rebuild or failed trial requires a fresh full estimate. The
    // applicable feedback, implicit and chart checks still run every time.
    const auto *jac=frame.core->getOriginalJacobian(frame.trial);
    const bool eligible=continuousTrial && !post && !event && jac &&
        !frame.sensitivityMatrix.empty() && frame.sensitivityMatrix.size()==jac->size() &&
        std::fegetround()==FE_TONEAREST;
    if (eligible && frame.sensitivityReady &&
        !std::memcmp(jac->data(),frame.sensitivityMatrix.data(),jac->size()*sizeof(double))) {
      sensitivity=frame.sensitivityValue;
      frame.health.originalSensitivityAvailable=true;
    } else {
      frame.sensitivityReady=false;
      frame.health.originalSensitivityAvailable=frame.core->estimateOriginalCondition(sensitivity);
      if (eligible && frame.health.originalSensitivityAvailable &&
          sensitivity.rank==frame.layout.size && std::isfinite(sensitivity.oneNormCondition)) {
        // 中文：连同秩亏标志保留原估计，不得将高条件数或估计失败改判为健康。
        // Keep the original rankDeficient bit too. A high condition number
        // remains high on a hit. Never turn a failed estimator into success.
        std::copy(jac->begin(),jac->end(),frame.sensitivityMatrix.begin());
        frame.sensitivityValue=sensitivity;
        frame.sensitivityReady=true;
      }
    }
    if (frame.health.originalSensitivityAvailable)
      frame.health.originalSensitivity=condition(sensitivity);
    for (uint64_t i=0;i<frame.conditionHealth.size();++i) {
      Estimate estimate;
      if (!frame.core->estimateImplicitCondition(i,estimate)) return false;
      frame.conditionHealth[i]=condition(estimate);
    }
    auto worst=frame.worstApplicableCondition(execution.hasCoordinateChart);
    double applicable=worst.oneNormCondition;
    if (applicable>=execution.maximumCondition) {
      execution.maximumCondition=applicable; execution.maximumConditionTime=time;
    }
    execution.maximumChartCondition=std::max(execution.maximumChartCondition,raw.oneNormCondition);
    if (frame.health.originalSensitivityAvailable)
      execution.maximumLocalClosureCondition=std::max(execution.maximumLocalClosureCondition,sensitivity.oneNormCondition);
    auto action=frame.classifyHealth(false,execution.hasCoordinateChart);
    if (action==ConstraintBasisHealthAction::Unsafe ||
        (action==ConstraintBasisHealthAction::RequestSwitch && execution.hasSwitchCandidate && !evaluatingBasisCandidate)) {
      requestConstraintBasisSwitch(execution,time,post?"post_solve":"pre_solve",worst,
          "reconstructed_feedback_or_chart_health");
      return false;
    }
    return true;
  };
  if (!inspect(false))
    return reject("private_pre_health_failed",frame.core->getFailure()==Core::Failure::DomainFailure?1:-1);
  if (!recovered) ++execution.localSolveAttempts;
  using Status=kinsol::SparseNonlinearSystem::SolveStatus;
  auto prepareStart=[&](const std::vector<double> &point) {
    bool applied=false;
    const auto result=prepareC2ConditionalStart(execution,point,applied);
    if (result) {
      const char *reason=result==-2?"resource_limit":result<0?"invalid_binding":"numerical_or_domain_failure";
      std::cerr << "[IDA] conditional affine start rejected: " << reason << '\n';
      return result>0?Status::RecoverableFailure:Status::FatalFailure;
    }
    if (!applied) return Status::Success;
    const auto tag=frame.trial;
    if (!frame.core->begin(tag,frame.warm) || !inspect(false)) {
      const auto failure=frame.core->getFailure();
      return !pendingBasisSwitch && (failure==Core::Failure::NumericalFailure ||
          failure==Core::Failure::DomainFailure || failure==Core::Failure::OriginalResidualFailure)
          ?Status::RecoverableFailure:Status::FatalFailure;
    }
    return Status::Success;
  };
  // 中文：登记可能只覆盖部分执行组，完整视图缺失时保留本阶段原初猜。
  // Registration may cover only part of the group. The native caller keeps
  // its original phase-specific start when no complete view was bound.
  const bool nativeCallerAllowsStart=continuousTrial && frame.hierarchical() && fixedTimeExecution &&
      fixedTimeExecution->publication && fixedTimeExecution->publicationRegistrationValid &&
      (fixedTimeExecution->checkingReturnedExterior ||
       (fixedTimeExecution->point && fixedTimeExecution->point->isActive()));
  Status status;
  if(direct) {
    // The stable-side affine solve reads the same bound exterior. It may
    // change ANY private coordinate. Copy every bit into the already paid
    // unpublished candidate buffer until the comparison below. Event starts
    // may evaluate other model inputs and always require a new inspection.
    // 中文：稳定侧私有求解期间外部输入已绑定。只在完整私有点逐位相同
    // 时沿用本次原始F/J；事件初猜、移动与失败均不可借用。
    if(!event) {
      if(!chargeRequiredPreparation(2*execution.localScalars))
        return reject("fixed_exterior_inspection_resource_limit");
      std::copy(frame.warm.begin(),frame.warm.end(),frame.candidate.begin());
    }
    const int rc=solveC2AffineRows(execution);
    if(rc) return reject(rc==-2?"fixed_exterior_required_resource_limit":rc<0?
        "fixed_exterior_invalid_coefficient":"fixed_exterior_affine_solve_failed",rc>0?1:-1);
    const bool samePoint=!event &&
        std::memcmp(frame.warm.data(),frame.candidate.data(),frame.warm.size()*sizeof(double))==0;
    // 中文：仅在稳定侧私有点逐位不变时沿用刚核验过的原行和尺度，事件或移动均须重验。
    // The intervening solve only applies the inspected factors. An unchanged
    // private vector in this stable trial retains exactly the inspected rows,
    // scales, epoch and condition estimates. Events or any bit change recheck.
    if (samePoint) {
      if (!frame.core->getOriginalJacobian(frame.trial))
        return reject("fixed_exterior_stale_health");
    } else if (!frame.core->beginRecovered(frame.trial,frame.warm) || !inspect(false))
      return reject("fixed_exterior_recovered_health_failed");
    if(!checkC2FixedExterior(frame))
      return reject("fixed_exterior_recovered_source_failed");
    status=frame.core->qualifyRecovered(frame.trial)?Status::Success:Status::RecoverableFailure;
    // 中文：线性检查通过后仍可能因舍入留下原行缺陷。只校正获证仿射子系统，移动后完整重验。
    // A factorization can pass its linear checks while the rounded values still
    // leave a source row outside the original function norm. At this exact
    // exterior, correct only the certified affine subsystem. A moved point
    // must pass the full, unchanged qualification before it can be installed.
    if (status == Status::RecoverableFailure && continuousTrial && !event &&
        frame.core->getFailure() == Core::Failure::OriginalResidualFailure) {
      const auto &affine = frame.fixedExterior;
      if (!lease.active || !lease.observed ||
          std::memcmp(lease.point.data(), frame.warm.data(),
                      frame.warm.size() * sizeof(double)) != 0)
        return reject("fixed_exterior_correction_unbound_point");
      if (!chargeRequiredPreparation(affine.workPerTrial))
        return reject("fixed_exterior_correction_resource_limit");
      const auto settings = execution.solver->getPreparedConfiguration();
      const auto &scales = execution.solver->nonlinearSystem->getResidualScale();
      if (!settings || scales.size() != frame.warm.size())
        return reject("fixed_exterior_correction_invalid_scale");

      std::fill(frame.candidate.begin(), frame.candidate.end(), 0.0);
      bool affineDefect = false;
      for (const uint64_t row : affine.rows) {
        if (!(lease.ready[row] & 1))
          return reject("fixed_exterior_correction_missing_original_row");
        const double value = lease.residual[row];
        if (!std::isfinite(value))
          return reject("fixed_exterior_correction_domain", 1);
        frame.candidate[row] = -value;
        affineDefect |= std::abs(value) * scales[row] > settings->functionNormTolerance;
      }
      if (affineDefect) {
        if (!frame.core->applyInspectedLinear(frame.trial, frame.candidate, frame.response)) {
          const auto failure = frame.core->getFailure();
          const bool numerical = failure == Core::Failure::DomainFailure ||
                                 failure == Core::Failure::NumericalFailure;
          return reject("fixed_exterior_correction_failed", numerical ? 1 : -1);
        }
        bool moved = false;
        for (const uint64_t column : affine.columns) {
          const double value = frame.warm[column] + frame.response[column];
          if (!std::isfinite(value))
            return reject("fixed_exterior_correction_domain", 1);
          moved |= value != frame.warm[column];
          frame.warm[column] = value;
        }
        if (moved) {
          if (!frame.core->beginRecovered(frame.trial, frame.warm) || !inspect(false, false))
            return reject("fixed_exterior_correction_health_failed");
          if (!checkC2FixedExterior(frame))
            return reject("fixed_exterior_correction_source_failed", 1);
          status = frame.core->qualifyRecovered(frame.trial)
                       ? Status::Success : Status::RecoverableFailure;
        }
      }
    }
  } else if (recovered) status=frame.core->qualifyRecovered(frame.trial)?Status::Success:Status::FatalFailure;
  else if (nativeCallerAllowsStart) {
    kinsol::ReconstructedConditionalStart start{*frame.core,&prepareStart,
        [](void *context,const std::vector<double> &point) {
          return (*static_cast<decltype(prepareStart)*>(context))(point);
        }};
    status=start.bound()?frame.core->solve():Status::FatalFailure;
  } else status=frame.core->solve();
  execution.localNonlinearIterations+=frame.core->getLastNonlinearIterations()+frame.core->getImplicitNonlinearIterations();
  if (status!=kinsol::SparseNonlinearSystem::SolveStatus::Success) {
    if (status==kinsol::SparseNonlinearSystem::SolveStatus::RecoverableFailure) {
      ++execution.localSolveRecoverableFailures;
      return reject("private_nonlinear_trial_failed",1);
    }
    ++execution.localSolveFatalFailures;
    return reject("private_callback_or_binding_failure");
  }
  if ((!recovered && !direct && !inspect(true)) || !frame.core->copyCandidate(frame.trial,frame.candidate))
    return reject("private_post_health_or_original_residual_failed");
  if(event && !validEvent()) return reject("fixed_exterior_event_binding_changed");
  // 中文：全部原式和新表示健康通过后才安装到现有outer私有trial。
  // accepted发布／事件恢复仍完全由原coordinator/checkpoint事务承担。
  // Install only into the existing outer private trial after all original
  // residuals and representation health pass. The coordinator/checkpoint
  // alone owns accepted publication and event recovery.
  for (uint64_t i=0;i<execution.localScalars;++i) {
    const auto &column=execution.localScalarColumns[frame.localForPrivate[i]];
    algebraicAndStateVariablesSetters[column.first](frame.candidate[i],column.second.data());
  }
  for (uint64_t i=0;i<execution.outerCouplingColumns.size();++i) {
    const auto &column=execution.outerCouplingColumns[i];
    frame.externalValues[i]=algebraicAndStateVariablesGetters[column.first](column.second.data());
    auto state=stateVariablesMapping.find(column.first);
    frame.externalDerivatives[i]=state!=stateVariablesMapping.end()?
        derivativeVariablesGetters[state->second](column.second.data()):0;
  }
  frame.completedPointGeneration=stableCompletion ? completed : 0;
  frame.current=true;
  if(direct) ++frame.fixedExterior.completions;
  if (!recovered) ++execution.localSolveSuccesses;
  return 0;
}

bool IDAInstance::factorizeC2Reconstruction(ConstraintComponentExecutionRuntime &execution,realtype time) {
  auto &frame=*execution.reconstruction;
  const auto side=privateSide(modelEventConsistencyActive,continuousEventSideEntered,
                              fixedTimeExecution.get(),frame.fixedExterior.source!=nullptr);
  auto stale=[&]() {frame.invalidate();return false;};
  if(side>>2) {
    uint64_t work;
    if(!PreparationAccounting::multiply(modelEvents.size(),2,work) || !chargeRequiredPreparation(work) ||
       !fixedTimeExecution->eventExterior->matches(time,basisEpoch,modelEvents.state())) return stale();
  }
  if (!frame.current || !same(frame.trial.time,time) || frame.trial.side!=side) return stale();
  for (uint64_t i=0;i<execution.localScalars;++i) {
    const auto &column=execution.localScalarColumns[frame.localForPrivate[i]];
    if (!same(frame.candidate[i],algebraicAndStateVariablesGetters[column.first](column.second.data())))
      return stale();
  }
  if (!frame.matchesExterior(*this,execution)) return stale();
  if (!frame.core->factorizeCurrent(frame.trial)) return stale();
  return true;
}

bool IDAInstance::solveC2ReconstructionResponse(ConstraintComponentExecutionRuntime &execution,
    const std::vector<double> &rhs,std::vector<double> &out) {
  auto &frame=*execution.reconstruction;
  if (!frame.current || rhs.size()!=execution.localScalars) return false;
  if ((frame.trial.side>>2) && frame.trial.side!=privateSide(modelEventConsistencyActive,continuousEventSideEntered,
      fixedTimeExecution.get(),frame.fixedExterior.source!=nullptr)) {frame.invalidate();return false;}
  // Core rows retain original local order; only columns use the V2 permutation.
  // 中文：完整右端保留原行，包括所有定义行输入；列响应按真实排列运输。
  if (!frame.core->solveLinear(frame.trial,rhs,frame.response)) return false;
  out.resize(execution.localScalars);
  for (uint64_t i=0;i<execution.localScalars;++i) out[frame.localForPrivate[i]]=frame.response[i];
  return true;
}
} // namespace marco::runtime::sundials::ida
