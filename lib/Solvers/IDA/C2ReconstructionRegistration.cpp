// 中文：按登记域核对来源、定义覆盖和实际配对，拒绝跨组借用的局部核。
// English: Check provenance, definition coverage and matching within the registered scope. Reject kernels borrowed from another group.
#include "C2ReconstructionRuntime.h"
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <new>
#include <set>

namespace marco::runtime::sundials::ida {

bool IDAInstance::hasC2ReconstructionSourceGroup(
    const std::tuple<uint64_t,uint64_t,uint64_t> &key) const {
  auto [domain,epoch,group]=key;
  if (domain==MARCO_C2_ORDINARY_SCOPE_V2 || epoch==MARCO_C2_ORDINARY_SCOPE_V2)
    return domain==MARCO_C2_ORDINARY_SCOPE_V2 && epoch==MARCO_C2_ORDINARY_SCOPE_V2 &&
           solverExecutionGroups.count(group);
  return constraintExecutionEpochGroups.count(key);
}

int32_t IDAInstance::readC2ReconstructionSourceScope(
    const std::tuple<uint64_t,uint64_t,uint64_t> &key,C2ReconstructionSourceScope &out) {
  auto [domain,epoch,group]=key;
  if (!hasC2ReconstructionSourceGroup(key)) return MARCO_C2_V2_BINDING;
  bool ordinary=domain==MARCO_C2_ORDINARY_SCOPE_V2;
  out.group=ordinary?&solverExecutionGroups.at(group):&constraintExecutionEpochGroups.at(key).group;
  uint64_t scalars=out.group->localVariableScalars;
  if (!scalars || scalars!=out.group->localEquationScalars) return MARCO_C2_V2_BINDING;
  uint64_t records=0,work=0,bytes=0;
  auto add=[&](uint64_t count) {
    if (records>std::numeric_limits<uint64_t>::max()-count) return false;
    records+=count; return true;
  };
  if (ordinary) {
    if (!add(constraintVariableExecutions.size()) || !add(constraintEquationExecutions.size()) ||
        !add(constraintVariables.size()) || !add(constraintEquations.size())) return MARCO_C2_V2_RESOURCE;
  } else if (!add(constraintExecutionEpochVariables.size()) || !add(constraintExecutionEpochEquations.size()))
    return MARCO_C2_V2_RESOURCE;
  uint64_t comparisons=3;
  for (uint64_t remaining=scalars;remaining;remaining>>=1) ++comparisons;
  if (!PreparationAccounting::multiply(records,comparisons,work) ||
      !PreparationAccounting::multiply(scalars,512,bytes) ||
      !requiredPreparation.charge(work,bytes)) return MARCO_C2_V2_RESOURCE;
  auto variable=[&](Variable id,const std::string &name) {
    auto found=out.variables.find(id);
    if (found==out.variables.end()) return true;
    if (found->second && *found->second!=name) return false;
    found->second=&name; return true;
  };
  auto equation=[&](Equation id,const std::string &role,uint64_t order,const std::string &name) {
    auto found=out.equations.find(id);
    if (found==out.equations.end()) return true;
    if (role.empty() || name.empty() ||
        (found->second.matchedVariableName && *found->second.matchedVariableName!=name)) return false;
    found->second.matchedVariableName=&name;
    found->second.protectedRow|=role!="auxiliary_support";
    uint32_t kind=role=="position"?MARCO_C2_POSITION_V4:role=="tangent"?
        MARCO_C2_TANGENT_V4:role=="highest"?MARCO_C2_HIGHEST_V4:0;
    if (!kind && role!="auxiliary_support") return false;
    if (kind) {
      auto value=std::make_pair(kind,order);
      if (found->second.condition && *found->second.condition!=value) return false;
      found->second.condition=value;
    }
    return true;
  };
  if (ordinary) {
    for (const auto &v:constraintVariableExecutions)
      if (v.executionGroupId==group && v.owner=="local") out.variables.emplace(v.variable,nullptr);
    for (const auto &e:constraintEquationExecutions)
      if (e.executionGroupId==group && e.owner=="local") out.equations.emplace(e.equation,C2ReconstructionSourceScope::Row{});
    for (const auto &v:constraintVariables)
      if (out.group->semanticComponentIds.count(v.componentId) && !variable(v.variable,v.name))
        return MARCO_C2_V2_BINDING;
    for (const auto &e:constraintEquations)
      if (out.group->semanticComponentIds.count(e.componentId) && !equation(e.equation,e.role,e.order,e.matchedVariableName))
        return MARCO_C2_V2_BINDING;
  } else {
    for (const auto &v:constraintExecutionEpochVariables)
      if (std::make_tuple(v.domainId,v.epochId,v.executionGroupId)==key && v.owner=="local") {
        if (!out.variables.emplace(v.variable,&v.name).second) return MARCO_C2_V2_BINDING;
      }
    for (const auto &e:constraintExecutionEpochEquations)
      if (std::make_tuple(e.domainId,e.epochId,e.executionGroupId)==key && e.owner=="local") {
        if (!out.equations.emplace(e.equation,C2ReconstructionSourceScope::Row{}).second ||
            !equation(e.equation,e.role,e.order,e.matchedVariableName)) return MARCO_C2_V2_BINDING;
      }
  }
  // 中文：普通吸收行可不在语义目录内，但仍须直接证明其支撑角色。
  // Semantic catalogs need not contain ordinary absorbed support. Such rows
  // require a direct V2 source binding. Existing metadata is still checked,
  // never overwritten. Names are only an additional legacy cross-check;
  // current identity and coverage come from real registration handles/M.
  for (auto &[id,row]:out.equations) {
    auto source=c2EquationMatching.find({domain,epoch,group,id});
    if (source==c2EquationMatching.end()) return MARCO_C2_V2_BINDING;
    if (source->second.protectedRow) {
      // 中文：当前条件只能追加保留义务，不能撤销已有来源要求。
      // A current condition overlay can add a keep obligation to source
      // support; it may never remove an existing semantic keep obligation.
      if (row.matchedVariableName && row.protectedRow && !*source->second.protectedRow)
        return MARCO_C2_V2_BINDING;
      row.protectedRow=*source->second.protectedRow;
    } else if (!row.matchedVariableName ||
               !out.variables.count(source->second.variable) ||
               !out.variables.at(source->second.variable)) return MARCO_C2_V2_BINDING;
    if (!ordinary && !row.matchedVariableName) return MARCO_C2_V2_BINDING;
  }
  if (!ordinary)
    for (const auto &[id,name]:out.variables) if (!name) return MARCO_C2_V2_BINDING;
  return MARCO_C2_V2_SUCCESS;
}

int32_t IDAInstance::setConstraintEquationMatchingV1(
    uint64_t domain, uint64_t epoch, uint64_t group, Equation equation,
    Variable variable, MarcoC2CoordinateMapV2 matching) {
  return storeConstraintEquationMatching(domain,epoch,group,equation,variable,matching,std::nullopt);
}

int32_t IDAInstance::setConstraintEquationMatchingV2(
    uint64_t domain,uint64_t epoch,uint64_t group,Equation equation,
    Variable variable,MarcoC2CoordinateMapV2 matching,uint32_t protectedRow) {
  if (protectedRow>1) return MARCO_C2_V2_BINDING;
  return storeConstraintEquationMatching(domain,epoch,group,equation,variable,matching,protectedRow!=0);
}

int32_t IDAInstance::storeConstraintEquationMatching(
    uint64_t domain,uint64_t epoch,uint64_t group,Equation equation,
    Variable variable,MarcoC2CoordinateMapV2 matching,std::optional<bool> protectedRow) {
  const auto key=std::make_tuple(domain,epoch,group,equation);
  if (initialized || !matching || equation>=equationRanges.size() ||
      variable>=variablesDimensions.size() || c2EquationMatching.count(key) ||
      !hasC2ReconstructionSourceGroup({domain,epoch,group}))
    return MARCO_C2_V2_BINDING;
  if (!requiredPreparation.charge(1,sizeof(C2EquationMatching)+sizeof(key)+128))
    return MARCO_C2_V2_RESOURCE;
  try {
    c2EquationMatching.emplace(key,C2EquationMatching{variable,matching,protectedRow});
    return MARCO_C2_V2_SUCCESS;
  } catch (const std::bad_alloc &) { return MARCO_C2_V2_RESOURCE; }
    catch (...) { return MARCO_C2_V2_INTERNAL; }
}

int32_t IDAInstance::registerC2KernelV2(const MarcoC2KernelV2 &d) {
  return registerC2Reconstruction(d,false);
}

int32_t IDAInstance::registerC2KernelV3(const MarcoC2KernelV3 &d) {
  return registerC2Reconstruction(d,true);
}

int32_t IDAInstance::registerC2KernelV4(const MarcoC2KernelV4 &d) {
  return registerC2Reconstruction(d.original,true,&d);
}

int32_t IDAInstance::registerC2Reconstruction(const MarcoC2KernelV2 &d,
                                             bool partialDefinitions,const MarcoC2KernelV4 *hierarchical) {
  if (d.version!=(hierarchical?4u:partialDefinitions?3u:2u) ||
      d.descriptorBytes!=(hierarchical?sizeof(MarcoC2KernelV4):sizeof(MarcoC2KernelV2)))
    return MARCO_C2_V2_VERSION;
  const auto key=std::make_tuple(d.domain,d.epoch,d.executionGroup);
  if (initialized || !hasC2ReconstructionSourceGroup(key) ||
      c2Reconstructions.count(key) || c2Kernels.count(key) ||
      !d.variableCount || !d.equationCount || (!hierarchical && !d.definitionCount) ||
      !d.variables || !d.equations || (d.definitionCount && !d.definitions) ||
      (hierarchical && (!hierarchical->conditionCount || !hierarchical->conditions ||
                       hierarchical->conditionCount>d.equationCount)) ||
      (d.jacobianCount && !d.jacobians)) return MARCO_C2_V2_BINDING;
  C2ReconstructionSourceScope scope;
  int32_t scopeStatus;
  try {scopeStatus=readC2ReconstructionSourceScope(key,scope);}
  catch (const std::bad_alloc &) {return MARCO_C2_V2_RESOURCE;}
  catch (...) {return MARCO_C2_V2_INTERNAL;}
  if (scopeStatus) return scopeStatus;
  // 中文：上界取已注册闭包，不扫描无关变量的标量域。预付全部目录、
  // 比较和逐坐标配对检查；失败不退款，也不借可选批量预算。
  // Bounds come from the registered closure, never unrelated scalar arrays.
  // Prepay directories, comparisons and coordinate matching checks. Failure
  // does not refund this owner or consume optional batch credits.
  uint64_t blockPairs=0, scalars=scope.group->localVariableScalars;
  if (d.variableCount!=scope.variables.size() ||
      d.equationCount!=scope.equations.size() ||
      d.definitionCount>(partialDefinitions?scalars:d.equationCount) ||
      !PreparationAccounting::multiply(d.variableCount,d.equationCount,blockPairs) ||
      d.jacobianCount>blockPairs) return MARCO_C2_V2_BINDING;
  uint64_t units=0, bytes=0;
  auto add=[&](uint64_t value) {
    if (units>std::numeric_limits<uint64_t>::max()-value) return false;
    units+=value; return true;
  };
  auto variableSize=[&](Variable variable,uint64_t &size) {
    if (variable>=variablesDimensions.size()) return false;
    size=1;
    for (uint64_t extent:variablesDimensions[variable])
      if (!extent || !PreparationAccounting::multiply(size,extent,size) || size>scalars)
        return false;
    return size>0;
  };
  uint64_t coordinateUnits=0;
  for (const auto &[variable,name]:scope.variables) {
      uint64_t value=0, count=0;
      if (!variableSize(variable,count) ||
          !PreparationAccounting::multiply(count,
              variablesDimensions[variable].rank()+1,value) ||
          coordinateUnits>std::numeric_limits<uint64_t>::max()-value)
        return MARCO_C2_V2_RESOURCE;
      coordinateUnits+=value;
    }
  for (const auto &[equation,metadata]:scope.equations) {
      uint64_t value=0;
      if (equation>=equationRanges.size() ||
          !getDeclaredEquationFlatSize(equation) ||
          getDeclaredEquationFlatSize(equation)>scalars ||
          !PreparationAccounting::multiply(getDeclaredEquationFlatSize(equation),
              equationRanges[equation].size()+1,value) ||
          coordinateUnits>std::numeric_limits<uint64_t>::max()-value)
        return MARCO_C2_V2_RESOURCE;
      coordinateUnits+=value;
    }
  // A fragment visits its original row block, including inactive rows. Charge
  // every such visit before invoking callbacks or allocating coverage maps.
  // 中文：片段仍访问原行块的全部行；重复访问在回调／分配之前逐项计费。
  uint64_t definitionUnits=0;
  for (uint64_t i=0;i<d.definitionCount;++i) {
    const auto &definition=d.definitions[i];
    if (!scope.equations.count(definition.equation) ||
        !scope.variables.count(definition.variable)) return MARCO_C2_V2_BINDING;
    uint64_t value=0;
    if (!PreparationAccounting::multiply(getDeclaredEquationFlatSize(definition.equation),
        equationRanges[definition.equation].size()+
        variablesDimensions[definition.variable].rank()+4,value) ||
        definitionUnits>std::numeric_limits<uint64_t>::max()-value)
      return MARCO_C2_V2_RESOURCE;
    definitionUnits+=value;
  }
  if (!add(scope.variables.size()) || !add(scope.equations.size()) || !add(definitionUnits) ||
      !add(hierarchical?hierarchical->conditionCount:0) ||
      !add(blockPairs) || !add(scalars) || !add(d.definitionCount) || !add(coordinateUnits) ||
      !PreparationAccounting::multiply(units,512,bytes) ||
      !requiredPreparation.charge(units,bytes)) return MARCO_C2_V2_RESOURCE;
  try {
    std::set<Variable> seenVariables;
    std::map<Variable,uint64_t> offsets;
    uint64_t offset=0;
    for (uint64_t i=0;i<d.variableCount;++i) {
      const auto &v=d.variables[i];
      if (!scope.variables.count(v.variable) || !seenVariables.insert(v.variable).second ||
          v.variable>=algebraicAndStateVariablesGetters.size() ||
          algebraicAndStateVariablesGetters[v.variable].identity()!=v.originalGetter ||
          algebraicAndStateVariablesSetters[v.variable].identity()!=v.originalSetter ||
          !v.originalGetter || !v.originalSetter) return MARCO_C2_V2_BINDING;
      uint64_t size=0;
      if (!variableSize(v.variable,size) || size>scalars-offset) return MARCO_C2_V2_BINDING;
      offsets.emplace(v.variable,offset); offset+=size;
    }
    if (offset!=scalars) return MARCO_C2_V2_BINDING;
    std::set<Equation> seenEquations;
    std::vector<bool> matched(scalars,false), defined(scalars,false), definitionCoverage(scalars,false);
    std::map<Equation,uint64_t> rowOffsets;
    uint64_t rows=0;
    auto visitRows=[&](Equation equation, auto visit) {
      std::vector<int64_t> indices;
      getEquationBeginIndices(equation,indices);
      do { if (!visit(indices)) return false; }
      while (advanceEquationIndices(indices,equationRanges[equation]));
      return true;
    };
    bool callbackFailed=false;
    auto mapCoordinate=[&](Variable variable, MarcoC2CoordinateMapV2 mapping,
                            const std::vector<int64_t> &indices, uint64_t &flat,
                            bool allowInactive,bool &inactive) {
      inactive=false;
      const auto &shape=variablesDimensions[variable];
      std::vector<uint64_t> coordinates(shape.rank(),std::numeric_limits<uint64_t>::max());
      try { mapping(indices.data(),coordinates.data()); }
      catch (...) { callbackFailed=true; return false; }
      if (allowInactive && !coordinates.empty() &&
          std::all_of(coordinates.begin(),coordinates.end(),[](uint64_t value) {
            return value==std::numeric_limits<uint64_t>::max();
          })) { inactive=true; return true; }
      uint64_t local=0;
      for (uint64_t axis=0;axis<shape.rank();++axis) {
        if (coordinates[axis]>=shape[axis]) return false;
        local=local*shape[axis]+coordinates[axis];
      }
      flat=offsets.at(variable)+local;
      return flat<scalars;
    };
    for (uint64_t i=0;i<d.equationCount;++i) {
      const auto &e=d.equations[i];
      auto actual=scope.equations.find(e.equation);
      auto matching=c2EquationMatching.find({d.domain,d.epoch,d.executionGroup,e.equation});
      if (actual==scope.equations.end() || !seenEquations.insert(e.equation).second ||
          !seenVariables.count(e.selectedVariable) || !e.evaluate || !e.selectedMatching ||
          e.equation>=residualFunctions.size() ||
          reinterpret_cast<const void *>(residualFunctions[e.equation])!=e.originalResidual ||
          !e.originalResidual || matching==c2EquationMatching.end() ||
          matching->second.variable!=e.selectedVariable || matching->second.mapping!=e.selectedMatching ||
           (scope.variables.at(e.selectedVariable) && actual->second.matchedVariableName &&
            *scope.variables.at(e.selectedVariable)!=*actual->second.matchedVariableName))
        return MARCO_C2_V2_BINDING;
      uint64_t count=getDeclaredEquationFlatSize(e.equation);
      if (count>scalars-rows) return MARCO_C2_V2_BINDING;
      rowOffsets.emplace(e.equation,rows);
      rows+=count;
      if (!visitRows(e.equation,[&](const auto &indices) {
            uint64_t flat=0;
            bool inactive=false;
            if (!mapCoordinate(e.selectedVariable,e.selectedMatching,indices,flat,false,inactive) || matched[flat]) return false;
            matched[flat]=true; return true;
          })) return callbackFailed ? MARCO_C2_V2_CALLBACK : MARCO_C2_V2_BINDING;
    }
    if (rows!=scalars || std::find(matched.begin(),matched.end(),false)!=matched.end())
      return MARCO_C2_V2_BINDING;
    // Validate the added source facts before any numerical solve. Keep flags
    // alone cannot grant a condition role; existing role catalogs constrain
    // the new directory whenever that source is already represented there.
    // 中文：先重验来源目录；保留标志不能推出角色，已有目录不得被覆盖。
    std::set<Equation> conditionEquations;
    if (hierarchical) {
      for (uint64_t i=0;i<hierarchical->conditionCount;++i) {
        const auto &c=hierarchical->conditions[i];
        auto source=scope.equations.find(c.equation);
        auto actual=std::find_if(d.equations,d.equations+d.equationCount,
            [&](const auto &e){return e.equation==c.equation;});
        if (source==scope.equations.end() || !source->second.protectedRow ||
            !conditionEquations.insert(c.equation).second || c.reserved ||
            c.role<MARCO_C2_POSITION_V4 || c.role>MARCO_C2_HIGHEST_V4 ||
            (c.role==MARCO_C2_POSITION_V4 && c.order!=0) ||
            (c.role==MARCO_C2_TANGENT_V4 && c.order==0) ||
            actual==d.equations+d.equationCount || actual->selectedVariable!=c.variable ||
            actual->selectedMatching!=c.selectedMatching || stateVariablesMapping.count(c.variable) ||
            (source->second.condition && *source->second.condition!=std::make_pair(c.role,c.order)))
          return MARCO_C2_V2_BINDING;
      }
      for (const auto &[id,row]:scope.equations)
        if (row.protectedRow!=bool(conditionEquations.count(id))) return MARCO_C2_V2_BINDING;
    }
    std::set<std::pair<Equation,Variable>> seenJacobians;
    for (uint64_t i=0;i<d.jacobianCount;++i) {
      const auto &j=d.jacobians[i];
      if (!seenEquations.count(j.equation) || !seenVariables.count(j.variable) ||
          !j.evaluate || !j.originalJacobian || !seenJacobians.emplace(j.equation,j.variable).second ||
          j.equation>=jacobianFunctions.size() || j.variable>=jacobianFunctions[j.equation].size() ||
          reinterpret_cast<const void *>(jacobianFunctions[j.equation][j.variable].first)!=j.originalJacobian)
        return MARCO_C2_V2_BINDING;
    }
    for (Equation e:seenEquations) for (Variable v:seenVariables) {
      const bool has=e<jacobianFunctions.size() && v<jacobianFunctions[e].size() &&
          jacobianFunctions[e][v].first!=nullptr;
      if (has!=bool(seenJacobians.count({e,v}))) return MARCO_C2_V2_BINDING;
    }
    std::vector<bool> orders(d.definitionCount,false);
    std::set<Equation> definitionRows;
    uint64_t eliminated=0;
    for (uint64_t i=0;i<d.definitionCount;++i) {
      const auto &definition=d.definitions[i];
      if (!seenEquations.count(definition.equation) || !seenVariables.count(definition.variable) ||
          definition.reserved!=0 || (definition.diagonal!=1 && definition.diagonal!=-1) ||
          definition.order>=d.definitionCount || orders[definition.order] ||
          (!partialDefinitions && definitionRows.count(definition.equation)) || !definition.evaluate ||
          !definition.directDefinitionAccess || stateVariablesMapping.count(definition.variable) ||
          scope.equations.at(definition.equation).protectedRow)
        return MARCO_C2_V2_BINDING;
      orders[definition.order]=true;
      definitionRows.insert(definition.equation);
      uint64_t row=rowOffsets.at(definition.equation), active=0;
      if (!visitRows(definition.equation,[&](const auto &indices) {
            uint64_t flat=0;
            bool inactive=false;
            if (!mapCoordinate(definition.variable,definition.directDefinitionAccess,indices,flat,
                               partialDefinitions,inactive)) return false;
            const uint64_t current=row++;
            if (inactive) return true;
            if (defined[flat] || definitionCoverage[current]) return false;
            definitionCoverage[current]=true; defined[flat]=true;
            ++eliminated; ++active; return true;
          })) return callbackFailed ? MARCO_C2_V2_CALLBACK : MARCO_C2_V2_BINDING;
      if (!active) return MARCO_C2_V2_BINDING;
    }
    for (Equation equation:definitionRows) {
      const uint64_t first=rowOffsets.at(equation), count=getDeclaredEquationFlatSize(equation);
      if (std::find(definitionCoverage.begin()+first,definitionCoverage.begin()+first+count,false)!=
          definitionCoverage.begin()+first+count) return MARCO_C2_V2_BINDING;
    }
    if ((!hierarchical && !eliminated) || eliminated>=scalars) return MARCO_C2_V2_BINDING;
    auto entry=std::make_unique<C2ReconstructionRegistration>();
    entry->variables.assign(d.variables,d.variables+d.variableCount);
    entry->equations.assign(d.equations,d.equations+d.equationCount);
    if (d.jacobianCount)
      entry->jacobians.assign(d.jacobians,d.jacobians+d.jacobianCount);
    if (d.definitionCount) entry->definitions.assign(d.definitions,d.definitions+d.definitionCount);
    if (hierarchical) entry->conditions.assign(hierarchical->conditions,
        hierarchical->conditions+hierarchical->conditionCount);
    entry->descriptor=d;
    entry->descriptor.variables=entry->variables.data();
    entry->descriptor.equations=entry->equations.data();
    entry->descriptor.jacobians=entry->jacobians.data();
    entry->descriptor.definitions=entry->definitions.data();
    c2Reconstructions.emplace(key,std::move(entry));
    return MARCO_C2_V2_SUCCESS;
  } catch (const std::bad_alloc &) { return MARCO_C2_V2_RESOURCE; }
    catch (...) { return MARCO_C2_V2_INTERNAL; }
}
} // namespace marco::runtime::sundials::ida

extern "C" int32_t _MidaSetConstraintEquationMatchingV1(void *owner,
    uint64_t domain,uint64_t epoch,uint64_t group,uint64_t equation,uint64_t variable,
    MarcoC2CoordinateMapV2 matching) {
  return owner ? static_cast<marco::runtime::sundials::ida::IDAInstance *>(owner)
      ->setConstraintEquationMatchingV1(domain,epoch,group,equation,variable,matching)
      : MARCO_C2_V2_BINDING;
}
extern "C" int32_t _MidaRegisterC2KernelV2(void *owner,const MarcoC2KernelV2 *descriptor) {
  return owner && descriptor ? static_cast<marco::runtime::sundials::ida::IDAInstance *>(owner)
      ->registerC2KernelV2(*descriptor) : MARCO_C2_V2_BINDING;
}

extern "C" int32_t _MidaRegisterC2KernelV3(void *owner,const MarcoC2KernelV3 *descriptor) {
  return owner && descriptor ? static_cast<marco::runtime::sundials::ida::IDAInstance *>(owner)
      ->registerC2KernelV3(*descriptor) : MARCO_C2_V2_BINDING;
}
extern "C" int32_t _MidaRegisterC2KernelV4(void *owner,const MarcoC2KernelV4 *descriptor) {
  return owner && descriptor ? static_cast<marco::runtime::sundials::ida::IDAInstance *>(owner)
      ->registerC2KernelV4(*descriptor) : MARCO_C2_V2_BINDING;
}

extern "C" int32_t _MidaSetConstraintEquationMatchingV2(void *owner,
    uint64_t domain,uint64_t epoch,uint64_t group,uint64_t equation,uint64_t variable,
    MarcoC2CoordinateMapV2 matching,uint32_t protectedRow) {
  return owner ? static_cast<marco::runtime::sundials::ida::IDAInstance *>(owner)
      ->setConstraintEquationMatchingV2(domain,epoch,group,equation,variable,matching,protectedRow)
      : MARCO_C2_V2_BINDING;
}

namespace {
void checkC2Status(int32_t status,unsigned version) {
  if (status==MARCO_C2_V2_SUCCESS) return;
  const char *kind=status==MARCO_C2_V2_VERSION?"version":
      status==MARCO_C2_V2_BINDING?"binding":status==MARCO_C2_V2_RESOURCE?"resource_limit":
      status==MARCO_C2_V2_CALLBACK?"callback":"internal";
  std::cerr << "[IDA] c2_v" << version << "_registration_failed status=" << status << " kind=" << kind << std::endl;
  std::abort();
}
}
extern "C" void _MidaCheckC2StatusV2(int32_t status) { checkC2Status(status,2); }
extern "C" void _MidaCheckC2StatusV3(int32_t status) { checkC2Status(status,3); }
extern "C" void _MidaCheckC2StatusV4(int32_t status) { checkC2Status(status,4); }
