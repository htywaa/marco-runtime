// 中文：行的求解责任可在已证坐标间转移，但接受前仍须按原回调复验源方程。
// English: Transfer row responsibilities only across proven coordinates. Check the source equation with its original callback before acceptance.
#include "ConstraintExecutionRuntime.h"
#include <cmath>
#include <iostream>
#include <queue>

namespace marco::runtime::sundials::ida {
int32_t IDAInstance::registerC2RowTransport(uint64_t domain,uint64_t epoch,
    uint64_t group,Equation equation,Variable representative,Equation outer,
    MarcoC2CoordinateMapV2 map,uint64_t count) {
  auto found=c2Reconstructions.find({domain,epoch,group});
  if(initialized || !map || !count || found==c2Reconstructions.end() ||
     outer>=equationRanges.size() || equation>=equationRanges.size() ||
     count>getDeclaredEquationFlatSize(equation)) return MARCO_C2_V2_BINDING;
  auto &registration=*found->second;
  using T=C2ReconstructionRegistration::Transport;
  if(!chargeRequiredPreparation(1+registration.definitions.size()+registration.variables.size(),
                                2*sizeof(T))) return MARCO_C2_V2_RESOURCE;
  if(registration.conditions.empty() || outer==equation ||
     std::none_of(registration.definitions.begin(),registration.definitions.end(),
         [&](const auto &d){return d.equation==equation;}) ||
     std::none_of(registration.variables.begin(),registration.variables.end(),
         [&](const auto &v){return v.variable==representative;})) return MARCO_C2_V2_BINDING;
  if(!chargeRequiredPreparation(registration.transports.size())) return MARCO_C2_V2_RESOURCE;
  if(std::any_of(registration.transports.begin(),registration.transports.end(),
       [&](const T &v){return v.equation==equation && v.map==map;})) return MARCO_C2_V2_BINDING;
  try {
    registration.transports.push_back({equation,representative,outer,map,count});
    return MARCO_C2_V2_SUCCESS;
  } catch(const std::bad_alloc &) {return MARCO_C2_V2_RESOURCE;}
}

bool IDAInstance::bindC2RowTransports(ConstraintComponentExecutionRuntime &e,
    const std::tuple<uint64_t,uint64_t,uint64_t> &key) {
  auto found=c2Reconstructions.find(key);
  if(found==c2Reconstructions.end() || found->second->transports.empty()) return true;
  const auto &reg=*found->second;
  uint64_t directoryBytes=0;
  if(!PreparationAccounting::multiply(e.localScalars,
          sizeof(ConstraintComponentExecutionRuntime::Transport)+sizeof(uint64_t),directoryBytes) ||
     !chargeRequiredPreparation(e.localScalars,directoryBytes))
    return false;
  e.rowTransports.assign(e.localScalars,{UINT64_MAX,UINT64_MAX,0});
  // The producer certifies equality on the path. Bind its projected domain
  // to BOTH the actual M and the existing numerical definition. No new match.
  // 中文：在已注册域将投影逐坐标与原M和直接定义核等，不重选匹配。
  for(const auto &t:reg.transports) {
    auto first=e.localEquationOffsets.find(t.equation);
    if(first==e.localEquationOffsets.end() ||
       std::find(e.outerEquations.begin(),e.outerEquations.end(),t.outer)==e.outerEquations.end())
      return false;
    auto m=c2EquationMatching.find({reg.descriptor.domain,reg.descriptor.epoch,
                                    reg.descriptor.executionGroup,t.equation});
    if(m==c2EquationMatching.end() || !m->second.protectedRow || *m->second.protectedRow ||
       stateVariablesMapping.count(m->second.variable) || stateVariablesMapping.count(t.representative))
      return false;
    auto rowCount=getDeclaredEquationFlatSize(t.equation);
    auto width=variablesDimensions[t.representative].rank()+variablesDimensions[m->second.variable].rank();
    uint64_t units=0,bytes=0;
    if(!PreparationAccounting::multiply(rowCount,width+reg.definitions.size()+8,units) ||
       !PreparationAccounting::multiply(units,sizeof(uint64_t),bytes) ||
       !chargeRequiredPreparation(units,bytes)) return false;
    uint64_t active=0;
    for(uint64_t row=first->second;row<e.localScalars && e.localScalarRows[row].first==t.equation;++row) {
      const auto &ix=e.localScalarRows[row].second;
      std::vector<uint64_t> target(variablesDimensions[m->second.variable].rank(),UINT64_MAX);
      std::vector<uint64_t> peer(variablesDimensions[t.representative].rank(),UINT64_MAX);
      t.map(ix.data(),peer.data());
      if(!peer.empty() && std::all_of(peer.begin(),peer.end(),[](auto v){return v==UINT64_MAX;})) continue;
      m->second.mapping(ix.data(),target.data());
      auto targetIt=e.localColumnIndices.find({m->second.variable,target});
      auto peerIt=e.localColumnIndices.find({t.representative,peer});
      if(targetIt==e.localColumnIndices.end() || peerIt==e.localColumnIndices.end() ||
         targetIt==peerIt || e.isTransported(row)) return false;
      int diagonal=0;
      for(const auto &d:reg.definitions) if(d.equation==t.equation && d.variable==m->second.variable) {
        std::vector<uint64_t> defined(target.size(),UINT64_MAX);
        d.directDefinitionAccess(ix.data(),defined.data());
        if(defined!=target) continue;
        if(diagonal) return false;
        diagonal=d.diagonal;
      }
      if(diagonal!=1 && diagonal!=-1) return false;
      e.rowTransports[row]={targetIt->second,peerIt->second,diagonal};
      e.transportedRows.push_back(row);
      ++active;
    }
    if(active!=t.count) return false;
  }
  return true;
}

int32_t IDAInstance::orderTransportedDefinitions(C2ReconstructionExecution &frame) {
  const auto &layout=frame.layout;
  const uint64_t n=layout.size, count=frame.definitions.size(), nnz=layout.columnIndices.size();
  uint64_t units=0,bytes=0;
  if(count>n || count!=layout.definitions.size()) return MARCO_C2_V2_BINDING;
  if(nnz>UINT64_MAX-n || !PreparationAccounting::multiply(n+nnz,8,units) ||
     !PreparationAccounting::multiply(units,32,bytes) || !chargeRequiredPreparation(units,bytes))
    return MARCO_C2_V2_RESOURCE;
  std::vector<uint64_t> owner(n,UINT64_MAX);
  std::vector<bool> changed(n,false);
  for(uint64_t i=0;i<count;++i) {
    const auto &d=layout.definitions[i];
    if(d.column>=n || owner[d.column]!=UINT64_MAX) return MARCO_C2_V2_BINDING;
    owner[d.column]=i;
    changed[d.column]=frame.definitions[i].representative!=UINT64_MAX;
  }
  bool ordered=true;
  for(uint64_t i=0;i<count;++i) {
    auto rep=frame.definitions[i].representative;
    if(rep==UINT64_MAX) continue;
    if(rep>=n || changed[rep]) return MARCO_C2_V2_BINDING;
    if(owner[rep]!=UINT64_MAX && owner[rep]>=i) ordered=false;
  }
  if(ordered) return MARCO_C2_V2_SUCCESS;
  // Only a changed read can invalidate the certified definition order.
  // Use the executed CSR and the original tie order; no new match or solve.
  // 中文：新代表可能另有直接定义。只按实际稀疏读边调整原定义顺序。
  std::vector<uint64_t> pending(count);
  std::vector<std::vector<uint64_t>> users(count);
  for(uint64_t i=0;i<count;++i) {
    auto row=layout.definitions[i].row;
    for(auto p=layout.rowPointers[row];p<layout.rowPointers[row+1];++p) {
      auto producer=owner[layout.columnIndices[p]];
      if(producer!=UINT64_MAX && producer!=i) {
        users[producer].push_back(i);
        ++pending[i];
      }
    }
  }
  std::priority_queue<uint64_t,std::vector<uint64_t>,std::greater<uint64_t>> ready;
  for(uint64_t i=0;i<count;++i) if(pending[i]==0) ready.push(i);
  auto definitions=frame.definitions;
  auto rows=layout.definitions;
  size_t next=0;
  while(!ready.empty()) {
    auto i=ready.top();ready.pop();
    definitions[next]=frame.definitions[i];
    rows[next++]=layout.definitions[i];
    for(auto user:users[i]) if(--pending[user]==0) ready.push(user);
  }
  if(next!=count) return MARCO_C2_V2_BINDING;
  frame.definitions.swap(definitions);
  frame.layout.definitions.swap(rows);
  return MARCO_C2_V2_SUCCESS;
}

bool IDAInstance::validateTransportedSourceRows(realtype time) {
  // Called only inside an existing physical commit. All old callbacks and
  // per-row scales survive the change of basis; a trial solve never publishes.
  // 中文：只在既有物理提交事务内复验，使用原回调和原行尺度，失败交原事务恢复。
  for(const auto &group:constraintComponentExecutions) {
    if(group->transportedRows.empty()) continue;
    auto cfg=group->solver->getPreparedConfiguration();
    if(!cfg || !group->reconstruction || !group->solver->nonlinearSystem) return false;
    const auto &scale=group->solver->nonlinearSystem->getResidualScale();
    if(scale.size()!=group->localScalars) return false;
    for(auto row:group->transportedRows) {
      const auto &[eq,ix]=group->localScalarRows[row];
      double residual=residualFunctions[eq](time,ix.data());
      if(!std::isfinite(residual) || !std::isfinite(scale[row]) || !(scale[row]>0) ||
         std::abs(residual)*scale[row]>cfg->functionNormTolerance) {
        std::cerr<<"[IDA] transported original residual failed equation="<<eq
                 <<" row="<<row<<" time="<<time<<" residual="<<residual<<'\n';
        return false;
      }
    }
  }
  return true;
}
} // namespace marco::runtime::sundials::ida

extern "C" int32_t _MidaRegisterC2RowTransportV1(void *owner,uint64_t domain,
    uint64_t epoch,uint64_t group,uint64_t equation,uint64_t representative,
    uint64_t outer,MarcoC2CoordinateMapV2 map,uint64_t count) {
  if(!owner) return MARCO_C2_V2_BINDING;
  return static_cast<marco::runtime::sundials::ida::IDAInstance *>(owner)->
      registerC2RowTransport(domain,epoch,group,equation,representative,outer,map,count);
}
