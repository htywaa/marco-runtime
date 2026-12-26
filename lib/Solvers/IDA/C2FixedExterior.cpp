// 中文：在固定外部输入下分离可直接求值的行和仿射未知量，要求整个局部系统都有来源证明。
// English: Separate directed rows from affine unknowns at fixed exterior inputs. Require source evidence for the entire local system.
#include "ConstraintExecutionRuntime.h"
#include "FixedTimeExecution.h"
#include "StoredAffineRow.h"
#include <cfenv>
#include <cmath>

namespace marco::runtime::sundials::ida {

int32_t IDAInstance::registerC2StableBlock(uint64_t domain, uint64_t epoch, uint64_t group,
    uint64_t rowCount, const uint64_t *rows, uint64_t entryBytes,
    uint64_t partialCount, const MarcoC2StablePartialV1 *partials) try {
  if (entryBytes != sizeof(MarcoC2StablePartialV1)) return MARCO_C2_V2_VERSION;
  auto found = c2Reconstructions.find({domain, epoch, group});
  if (initialized || found == c2Reconstructions.end() || !rows || !partials || !partialCount)
    return MARCO_C2_V2_BINDING;
  auto &reg = *found->second;
  if (!reg.hasFixedExterior || reg.hasStableBlock || rowCount != reg.equations.size())
    return MARCO_C2_V2_BINDING;
  __uint128_t visits = 0;
  for (uint64_t i = 0; i < rowCount; ++i) {
    if (rows[i] != reg.equations[i].equation || rows[i] >= jacobianFunctions.size())
      return MARCO_C2_V2_BINDING;
    visits += jacobianFunctions[rows[i]].size();
  }
  if (partialCount > visits) return MARCO_C2_V2_BINDING;
  const __uint128_t work = (visits + partialCount + reg.variables.size() + rowCount) * 64;
  const __uint128_t bytes = (__uint128_t(partialCount) + reg.variables.size() + rowCount) * 96;
  if (work > UINT64_MAX || bytes > UINT64_MAX || !chargeRequiredPreparation(work, bytes))
    return MARCO_C2_V2_RESOURCE;
  std::set<Variable> local;
  for (const auto &v : reg.variables) local.insert(v.variable);
  std::set<std::pair<Equation, Variable>> exterior;
  for (uint64_t i = 0; i < rowCount; ++i) {
    const auto &registered = jacobianFunctions[rows[i]];
    for (size_t v = 0; v < registered.size(); ++v)
      if (registered[v].first && !local.count(v)) exterior.emplace(rows[i], v);
  }
  if (exterior.size() != partialCount) return MARCO_C2_V2_BINDING;
  for (uint64_t i = 0; i < partialCount; ++i) {
    const auto &p = partials[i];
    if (!exterior.erase({p.equation, p.variable})) return MARCO_C2_V2_BINDING;
    const auto &registered = jacobianFunctions[p.equation];
    if (reinterpret_cast<const void *>(registered[p.variable].first) != p.original)
      return MARCO_C2_V2_BINDING;
    auto seeds = registered.independentSeeds.find(p.variable);
    if (seeds == registered.independentSeeds.end()) {
      if (p.seeded || p.indexed || stateVariablesMapping.count(p.variable))
        return MARCO_C2_V2_BINDING;
    } else if (seeds->second.evaluate != p.seeded || seeds->second.evaluateIndexed != p.indexed) {
      return MARCO_C2_V2_BINDING;
    }
  }
  reg.hasStableBlock = true;
  return MARCO_C2_V2_SUCCESS;
} catch (const std::bad_alloc &) { return MARCO_C2_V2_RESOURCE; }
  catch (...) { return MARCO_C2_V2_INTERNAL; }

int32_t IDAInstance::registerC2FixedExterior(uint64_t domain,uint64_t epoch,uint64_t group,
    uint64_t rowBytes,uint64_t count,const MarcoC2FixedExteriorRowV1 *rows) try {
  if(rowBytes!=sizeof(MarcoC2FixedExteriorRowV1)) return MARCO_C2_V2_VERSION;
  auto found=c2Reconstructions.find({domain,epoch,group});
  if(initialized || found==c2Reconstructions.end() || (count && !rows))
    return MARCO_C2_V2_BINDING;
  auto &reg=*found->second;
  if(reg.conditions.empty() || reg.hasFixedExterior || count>reg.equations.size())
    return MARCO_C2_V2_BINDING;
  uint64_t work=0,bytes=0;
  if(!PreparationAccounting::multiply(count,reg.equations.size()+2,work) ||
     !PreparationAccounting::multiply(count,128+sizeof(*rows),bytes) ||
     !chargeRequiredPreparation(work,bytes)) return MARCO_C2_V2_RESOURCE;
  decltype(reg.exteriorRows) pending;
  for(uint64_t i=0;i<count;++i) {
    const auto &r=rows[i];
    auto eq=std::find_if(reg.equations.begin(),reg.equations.end(),
                         [&](const auto &e){return e.equation==r.equation;});
    if(!r.value || !std::isnormal(r.diagonal) || !std::isfinite(1/r.diagonal) ||
       eq==reg.equations.end() || eq->selectedVariable!=r.variable ||
       !pending.emplace(r.equation,r).second) return MARCO_C2_V2_BINDING;
  }
  reg.exteriorRows=std::move(pending);
  reg.hasFixedExterior=true;
  return MARCO_C2_V2_SUCCESS;
} catch(const std::bad_alloc &) {return MARCO_C2_V2_RESOURCE;}
  catch(...) {return MARCO_C2_V2_INTERNAL;}

int32_t IDAInstance::prepareC2FixedExterior(ConstraintComponentExecutionRuntime &group,
    C2ReconstructionExecution &frame,
    const std::function<std::optional<uint64_t>(uint64_t)> &matchedColumn) {
  const auto &reg=*frame.registration;
  if(!reg.hasFixedExterior) return MARCO_C2_V2_SUCCESS;
  const auto *proof=fixedTimeExecution?fixedTimeExecution->publication.get():nullptr;
  if(!proof || !fixedTimeExecution->publicationRegistrationValid) return MARCO_C2_V2_BINDING;
  const auto &layout=frame.layout;
  const uint64_t n=layout.size,nnz=layout.columnIndices.size();
  const __uint128_t families=__uint128_t(proof->sourceVariables().size())+proof->sourceEquations().size();
  const __uint128_t work=(families+n+1)*(families+4)+16*__uint128_t(nnz)+16*__uint128_t(n);
  const __uint128_t bytes=128*families+384*__uint128_t(n)+48*__uint128_t(nnz)+512;
  if(work>UINT64_MAX || bytes>UINT64_MAX || !chargeRequiredPreparation(uint64_t(work),uint64_t(bytes)))
    return MARCO_C2_V2_RESOURCE;
  std::set<Variable> sourceVariables(proof->sourceVariables().begin(),proof->sourceVariables().end());
  std::set<Equation> sourceEquations(proof->sourceEquations().begin(),proof->sourceEquations().end());
  C2ReconstructionExecution::FixedExterior pending;
  using Step=C2ReconstructionExecution::FixedExterior::DirectedRow;
  std::vector<uint64_t> direct(n,UINT64_MAX),degree(n),starts(n+1),queue;
  std::vector<uint8_t> selected(n),owned(n);
  std::vector<Step> steps(n);
  for(uint64_t i=0;i<layout.definitions.size();++i) direct[layout.definitions[i].row]=i;
  for(uint64_t col=0;col<n;++col) {
    auto variable=group.localScalarColumns[frame.localForPrivate[col]].first;
    if(sourceVariables.count(variable)) {selected[col]=1;pending.columns.push_back(col);}
  }
  pending.offsets.push_back(0);
  for(uint64_t row=0;row<n;++row) {
    const auto eq=group.localScalarRows[row].first;
    auto col=matchedColumn(row);
    if(!col || *col>=n || owned[*col]++) return MARCO_C2_V2_BINDING;
    if(bool(sourceEquations.count(eq))!=bool(selected[*col])) return MARCO_C2_V2_BINDING;
    if(selected[*col]) {
      pending.rows.push_back(row);
      for(auto k=layout.rowPointers[row];k<layout.rowPointers[row+1];++k)
        if(selected[layout.columnIndices[k]]) pending.entries.push_back(k);
      pending.offsets.push_back(pending.entries.size());
      continue;
    }
    auto &step=steps[row];
    step={row,*col,UINT64_MAX,UINT64_MAX,0,nullptr};
    const auto d=direct[row];
    if(d!=UINT64_MAX && layout.definitions[d].column==*col) {
      step.definition=d;step.diagonal=layout.definitions[d].diagonal;
    } else {
      const auto p=reg.exteriorRows.find(eq);
      // 中文：局部证据不能保证其余行均可直接求值，在数值执行前保留原非线性路径。
      // Partial evidence does not promise a directed complete W. Keep the
      // original nonlinear solver for this scope before any numeric execution.
      if(p==reg.exteriorRows.end()) return MARCO_C2_V2_SUCCESS;
      step.evaluate=p->second.value;step.diagonal=p->second.diagonal;
    }
    for(auto k=layout.rowPointers[row];k<layout.rowPointers[row+1];++k) {
      const auto c=uint64_t(layout.columnIndices[k]);
      if(c==*col) step.jacobianEntry=k;
      else {
        if(selected[c]) return MARCO_C2_V2_SUCCESS;
        ++degree[row];++starts[c+1];
      }
    }
    if(step.jacobianEntry==UINT64_MAX) return MARCO_C2_V2_BINDING;
    if(!degree[row]) queue.push_back(row);
  }
  if(pending.rows.size()!=pending.columns.size()) return MARCO_C2_V2_BINDING;
  if(pending.rows.empty() || pending.rows.size()==n) return MARCO_C2_V2_SUCCESS;
  // 中文：转置只记录已计费稀疏行中的使用位置，不另建语义图或重选配对。
  // The transpose is a flat list of users on the already paid CSR. These
  // scalar offsets bind executable coordinates, not new semantic graphs/M.
  for(uint64_t i=1;i<=n;++i) starts[i]+=starts[i-1];
  auto next=starts;
  std::vector<uint64_t> users(starts.back());
  for(uint64_t row=0;row<n;++row) if(!sourceEquations.count(group.localScalarRows[row].first)) {
    for(auto k=layout.rowPointers[row];k<layout.rowPointers[row+1];++k) {
      const auto col=uint64_t(layout.columnIndices[k]);
      if(col!=steps[row].column) users[next[col]++]=row;
    }
  }
  for(size_t i=0;i<queue.size();++i) {
    const auto &step=steps[queue[i]];
    pending.directed.push_back(step);
    for(auto k=starts[step.column];k<starts[step.column+1];++k)
      if(--degree[users[k]]==0) queue.push_back(users[k]);
  }
  if(pending.directed.size()+pending.rows.size()!=n) return MARCO_C2_V2_SUCCESS;
  const __uint128_t m=layout.feedbackColumns.size();
  __uint128_t linear=8*__uint128_t(nnz)+8*__uint128_t(n)+(2*__uint128_t(n)+m)*m;
  for(const auto &block:frame.conditionBlocks) {
    const __uint128_t k=block.columns.size();
    linear+=k*(2*__uint128_t(n)+k);
  }
  const auto cost=4*linear+16*__uint128_t(nnz)+26*__uint128_t(n)+families;
  if(cost>UINT64_MAX) return MARCO_C2_V2_RESOURCE;
  pending.workPerTrial=uint64_t(cost);
  pending.coefficients.resize(pending.entries.size());
  pending.rhs.resize(n);pending.source=proof;
  frame.fixedExterior=std::move(pending);
  return MARCO_C2_V2_SUCCESS;
}

int IDAInstance::evaluateC2DirectedRows(ConstraintComponentExecutionRuntime &group,realtype time) {
  auto &frame=*group.reconstruction;
  const auto &plan=frame.fixedExterior;
  if(!plan.source || plan.source!=fixedTimeExecution->publication.get() ||
     !plan.source->matchesActiveRoles() || frame.trial.epoch!=frame.registration->descriptor.epoch)
    return -1;
  if(!chargeRequiredPreparation(plan.workPerTrial) || plan.completions==UINT64_MAX) return -2;
  const auto context=frame.registration->descriptor.context;
  for(size_t i=0;i<plan.directed.size();++i) {
    const auto &step=plan.directed[i];
    auto &point=frame.warm;
    if(!step.evaluate && !frame.definitionRuns.empty()) {
      const auto &run=frame.definitionRuns[step.definition];
      uint64_t len=1;
      const auto cap=std::min<uint64_t>(plan.directed.size()-i,run.length);
      while (len<cap && !plan.directed[i+len].evaluate &&
             plan.directed[i+len].definition==step.definition+len &&
             plan.directed[i+len].column==run.target+len) ++len;
      if (len>1 && step.column==run.target) {
        if (structured::dispatch(run,MARCO_RANGE_C2_RECOVER,time,point.data(),point.data()+run.target,len,&threadPool))
          return -1;
        for (uint64_t k=0;k<len;++k) if (!std::isfinite(point[run.target+k])) return 1;
        i+=len-1;
        continue;
      }
    }
    const double value=step.evaluate?
        step.evaluate(context,time,point.data(),group.localScalarRows[step.row].second.data()):
        frame.definitions[step.definition].value(context,time,point.data());
    if(!std::isfinite(value)) return 1;
    point[step.column]=value;
  }
  return 0;
}

namespace {
template<class Plan,class Layout>
bool stored(const Plan &plan,const Layout &layout,const std::vector<double> &point) {
  // Only selected rows and columns share this certificate. The directed
  // exterior is already fixed. 只验选中子块，已固定的外部列不改变下限。
  StoredAffineScale scale;
  for (size_t i=0;i<plan.rows.size();++i)
    if (!scale.include(point[plan.columns[i]],plan.rhs[plan.rows[i]])) return false;
  double bound=0;
  for(size_t i=0;i<plan.rows.size();++i) {
    auto first=plan.offsets[i];
    auto entry=[&](uint64_t j) {
      auto k=first+j;
      return std::make_pair(plan.coefficients[k],point[layout.columnIndices[plan.entries[k]]]);
    };
    if(checkStoredAffineRow(plan.rhs[plan.rows[i]],plan.offsets[i+1]-first,entry,scale,bound))
      return false;
  }
  return true;
}
}

int IDAInstance::solveC2AffineRows(ConstraintComponentExecutionRuntime &group) {
  auto &frame=*group.reconstruction;
  auto &s=frame.fixedExterior;
  auto *j=frame.core->getOriginalJacobian(frame.trial);
  if(!j || !s.source || std::fegetround()!=FE_TONEAREST) return -1;
  for(const auto &w:s.directed)
    if((*j)[w.jacobianEntry]!=w.diagonal) return -1;
  for(size_t k=0;k<s.entries.size();++k) s.coefficients[k]=(*j)[s.entries[k]];
  bool supplied=false;
  const auto *event=fixedTimeExecution->eventExterior;
  if(event && event->preparePointStart) {
    const int rc=fixedTimeExecution->publication->identifyEventInitialGuess(frame.trial.time,supplied);
    if(rc) return rc;
    if(supplied) {
      const __uint128_t work=2*__uint128_t(s.entries.size())+2*__uint128_t(s.rows.size())+2*__uint128_t(s.columns.size())+1;
      if(work>UINT64_MAX || !chargeRequiredPreparation(uint64_t(work))) return -2;
      for(auto c:s.columns) frame.response[c]=frame.warm[c];
    }
  }
  for(auto c:s.columns) frame.warm[c]=0;
  std::fill(s.rhs.begin(),s.rhs.end(),0.);
  for(auto r:s.rows) {
    s.rhs[r]=-frame.rowValue(r,frame.trial.time,frame.warm.data(),group.localScalarRows[r].second.data());
    if(!std::isfinite(s.rhs[r])) return 1;
  }
  auto test=[&](const auto &point){return stored(s,frame.layout,point);};
  // 中文：通过本次存储行检验仍需复核完整原残差、健康、响应及物理行。
  // W, A and b have just been evaluated for this private trial. A supplied
  // point passing every stored row still goes through the full original
  // residual, health, response and physical-row consumers after this call.
  if(!(supplied && test(frame.response)) &&
     !frame.core->applyInspectedLinear(frame.trial,s.rhs,frame.response,test)) {
    using Failure=C2ReconstructionExecution::Core::Failure;
    auto why=frame.core->getFailure();
    if(why==Failure::ResourceLimit) return -2;
    return (why==Failure::NumericalFailure || why==Failure::DomainFailure)?1:-1;
  }
  for(auto c:s.columns) frame.warm[c]=frame.response[c];
  return 0;
}

bool IDAInstance::checkC2FixedExterior(C2ReconstructionExecution &frame) {
  const auto &s=frame.fixedExterior;
  const auto *j=frame.core->getOriginalJacobian(frame.trial);
  if(!j || !s.source || !stored(s,frame.layout,frame.warm)) return false;
  for(const auto &w:s.directed)
    if((*j)[w.jacobianEntry]!=w.diagonal) return false;
  for(size_t k=0;k<s.entries.size();++k)
    if((*j)[s.entries[k]]!=s.coefficients[k]) return false;
  return true;
}
} // namespace marco::runtime::sundials::ida

extern "C" int32_t _MidaRegisterC2StableBlockV1(void *owner, uint64_t domain, uint64_t epoch,
    uint64_t group, uint64_t rowCount, const uint64_t *rows, uint64_t entryBytes,
    uint64_t partialCount, const MarcoC2StablePartialV1 *partials) {
  return owner ? static_cast<marco::runtime::sundials::ida::IDAInstance *>(owner)->
      registerC2StableBlock(domain, epoch, group, rowCount, rows, entryBytes, partialCount, partials)
      : MARCO_C2_V2_BINDING;
}

extern "C" int32_t _MidaRegisterC2FixedExteriorV1(void *owner,uint64_t domain,uint64_t epoch,
    uint64_t group,uint64_t rowBytes,uint64_t count,const MarcoC2FixedExteriorRowV1 *rows) {
  return owner?static_cast<marco::runtime::sundials::ida::IDAInstance *>(owner)->
      registerC2FixedExterior(domain,epoch,group,rowBytes,count,rows):MARCO_C2_V2_BINDING;
}
