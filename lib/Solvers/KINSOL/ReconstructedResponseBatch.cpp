// 中文：将同一试探中已装配的多个右端分批回代，分块共享只读因子，各列独立校验线性缺陷。
// English: Solve assembled right-hand sides in panels for one trial. Tiles share read-only factors and check linear defects separately for each column.
#include "ReconstructedResponseBatch.h"
#ifdef SUNDIALS_ENABLE
#include "ReconstructedNonlinearBlocks.h"
#include "../SolverTiles.h"
#include "marco/Runtime/Simulation/Options.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <cstdio>
namespace marco::runtime::sundials::kinsol {

bool ReconstructedResponseBatch::solveExterior(Core &core, const Core::Trial &trial,
    const std::vector<uint64_t> &offsets, const std::vector<uint64_t> &rows,
    size_t column, const Vector &rhs, Vector &out, const Core::Charge &reserve) {
  if (!core.implicit) return core.solveLinear(trial, rhs, out);
  auto &local = *core.implicit;
  if (!core.matches(trial) || !core.qualified || !core.factorized || !local.ready) {
    core.failure = Core::Failure::StaleTrial;
    return false;
  }
  auto invalid = [&] {
    core.failure = Core::Failure::InvalidBinding;
    return false;
  };
  if (local.exteriorRhs || rhs.size() != core.layout.size || out.size() != rhs.size() ||
      offsets.empty() || column >= offsets.size()-1 || !reserve) return invalid();
  if (!local.triedExternalSchedule) {
    if (offsets.front() || offsets.back() != rows.size() ||
        !std::is_sorted(offsets.begin(),offsets.end())) return invalid();
    for (size_t j = 0; j+1 < offsets.size(); ++j) {
      auto begin = rows.begin()+offsets[j], end = rows.begin()+offsets[j+1];
      if (!std::is_sorted(begin,end) || (begin!=end && end[-1]>=rhs.size()) ||
          std::adjacent_find(begin,end)!=end) return invalid();
    }
    local.externalSchedule = ExternalResponseSchedule::build(core.layout,local.blocks,offsets,rows,reserve);
    local.triedExternalSchedule = true;
    if (simulation::getOptions().profiling) {
      const auto *p = local.externalSchedule.get();
      std::fprintf(stderr, "[c2-exterior-directions] columns=%zu forward=%zu backward=%zu admitted=%d\n",
          offsets.size()-1, p ? p->forward.operations.size() : 0,
          p ? p->backward.operations.size() : 0, int(p!=nullptr));
    }
  }
  if (!local.externalSchedule) return core.solveLinear(trial,rhs,out);
  const auto &plan = *local.externalSchedule;
  if (plan.sourceOffsets!=&offsets || plan.sourceRows!=&rows || plan.epoch!=trial.epoch)
    return invalid();
  size_t entry = offsets[column], end = offsets[column+1];
  for (size_t i = 0; i < rhs.size(); ++i) {
    if (entry < end && rows[entry] == i) ++entry;
    else if (rhs[i]!=0 || std::signbit(rhs[i])) return invalid();
  }
  local.exteriorRhs = &rhs;
  local.exteriorColumn = column;
  struct Exit { const Vector *&rhs; ~Exit() { rhs=nullptr; } } reset{local.exteriorRhs};
  return core.solveLinear(trial,rhs,out);
}

ReconstructedResponseBatch::ReconstructedResponseBatch(Core &s, unsigned k)
    : owner(s), capacity(k), state(s.layout.size*k), panel(s.layout.size*k) {
  for (unsigned j=0; j<k; ++j) {
    solution[j].resize(s.layout.size);
    defect[j].resize(s.layout.size);
  }
}

std::unique_ptr<ReconstructedResponseBatch> ReconstructedResponseBatch::prepare(
    Core &core, unsigned width, const Core::Charge &charge) {
  if (!width || width>maxWidth || !charge) return {};
  const auto n=core.layout.size;
  if (n>std::numeric_limits<size_t>::max()/(4*width*sizeof(double))) return {};
  const auto bytes=4*n*width*sizeof(double);
  if (bytes>std::numeric_limits<size_t>::max()-sizeof(ReconstructedResponseBatch) ||
      !charge(4*n*width,bytes+sizeof(ReconstructedResponseBatch))) return {};
  try {
    return std::unique_ptr<ReconstructedResponseBatch>(new ReconstructedResponseBatch(core,width));
  } catch (const std::bad_alloc &) { return {}; }
}

bool ReconstructedResponseBatch::fail(Core::Failure reason) {
  owner.failure=reason;
  owner.qualified=owner.factorized=false;
  return false;
}

// Per-tile views borrow disjoint slices of the existing charged panel.
// No fresh numeric factorization, no persistent per-worker memory.
// 复用已计费的面板尾部，只有只读因子与原行结构跨块共享。
struct ReconstructedResponseBatch::Tile {
  Core &owner;
  double *state, *panel;
  Vector *solution, *defect;
  size_t scratchEnd;
  unsigned correctionCount = 0;
  bool factors(const Vector *const *,unsigned);
  bool definitions(const Vector *const *,unsigned,bool);
  bool blockSolve(SparseNonlinearSystem &,size_t,unsigned);
  bool compute(const Vector *const *,unsigned);
};

unsigned ReconstructedResponseBatch::workers(ThreadPool *pool, unsigned w) const {
  if (!pool || w<2 || simulation::getOptions().profiling) return 1;
  unsigned p=std::min(w,tiles::capacity(pool));
  if (p<2) return 1;
  size_t largest=owner.layout.feedbackRows.size();
  if (owner.implicit)
    for (const auto &b:owner.implicit->blocks)
      largest=std::max(largest,b.layout.rows.size());
  // Each tile needs k*width for its RHS followed by 4*k doubles for KLU.
  // A correction uses no more lanes or rows than the first solve.
  // 每片的最少列数仍须容纳 KLU 的私有工作区，否则减少并发。
  while (p>1 && largest*(w/p+4) > owner.layout.size*(w/p)) --p;
  return p;
}

bool ReconstructedResponseBatch::Tile::blockSolve(SparseNonlinearSystem &solver,
                                                   size_t n,unsigned width) {
  if (!solver.explicitFactorizationValid || !solver.linearSolver ||
      !solver.sparseMatrix || SUNSparseMatrix_SparseType(solver.sparseMatrix)!=CSR_MAT)
    return false;
  // SUNDIALS stores original CSR as CSC of its transpose. Use the same
  // symbolic/numeric handles and transposed solve as the single-column call.
  // 中文：复用当前原 CSR 的转置因子，严禁另建分解或改变排序。
  const auto report=simulation::getOptions().profiling;
  std::chrono::steady_clock::time_point start;
  if (report) start=std::chrono::steady_clock::now();
  auto handle=solver.linearSolver;
  auto sym=SUNLinSol_KLUGetSymbolic(handle);
  auto num=SUNLinSol_KLUGetNumeric(handle);
  auto common=SUNLinSol_KLUGetCommon(handle);
  if (!sym || !num || !common || n!=static_cast<size_t>(num->n)) return false;
  // KLU tsolve writes Numeric->Xwork and Common->status. Borrow the
  // factors only; private headers are never released as owning handles.
  // 中文：每个并行片单独持有列主序 RHS、状态和 4*n 工作区。
  auto solve=[&](auto *numeric, auto *options) {
#if defined(SUNDIALS_INT64_T)
    return klu_l_tsolve(sym,numeric,n,width,panel,options);
#else
    return klu_tsolve(sym,numeric,n,width,panel,options);
#endif
  };
  if (scratchEnd) {
    if (n*(width+4)>scratchEnd) return false;
    auto local=*num;
    auto options=*common;
    auto *scratch=panel+n*width;
    local.Work=local.Xwork=scratch;
    local.Iwork=reinterpret_cast<decltype(local.Iwork)>(scratch+n);
    local.worksize=4*n*sizeof(double);
    return solve(&local,&options);
  }
  const bool ok=solve(num,common);
  if (report) {
    solver.statistics.rightHandSides+=width;
    solver.statistics.rhsNanoseconds+=std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now()-start).count();
  }
  return ok;
}

bool ReconstructedResponseBatch::Tile::definitions(const Vector *const *rhs,unsigned w,
                                                    bool back) {
  const auto &l=owner.layout;
  auto definition=[&](size_t di, bool extended){
    const auto &d=l.definitions[di];
    double *dst=&state[d.column*w];
    for(unsigned j=0;j<w;++j) dst[j]=(*rhs[j])[d.row];
    if (extended) {
      for(unsigned j=0;j<w;++j) {
        long double v=dst[j];
        for(auto p=l.rowPointers[d.row];p<l.rowPointers[d.row+1];++p)
          if(l.columnIndices[p]!=d.column) v-=static_cast<long double>(owner.jacobian[p])*state[l.columnIndices[p]*w+j];
        dst[j]=static_cast<double>(v/d.diagonal);
      }
    } else {
      for(auto p=l.rowPointers[d.row];p<l.rowPointers[d.row+1];++p) {
        auto col=l.columnIndices[p];
        if(col==d.column) continue;
        for(unsigned j=0;j<w;++j) dst[j]-=owner.jacobian[p]*state[col*w+j];
      }
      // 中文：准入时已在原 CSR 中核对精确单位主元。
      // Admission checks the exact unit pivot in the original CSR.
      if (d.diagonal<0.) for(unsigned j=0;j<w;++j) dst[j]=-dst[j];
    }
    return std::all_of(dst,dst+w,[](double x){return std::isfinite(x);});
  };
  if(owner.implicit && !owner.implicit->ready) return false;
  for(size_t di=0;di<l.definitions.size();++di)
    if(!definition(di,back && !owner.implicit)) return false;
  if(!owner.implicit) return true;
  for(auto &block:owner.implicit->blocks) {
    if(!block.ready) return false;
    auto k=block.layout.rows.size();
    for(size_t i=0;i<k;++i) {
      auto row=block.layout.rows[i];
      for(unsigned j=0;j<w;++j) panel[j*k+i]=(*rhs[j])[row];
      for(auto p=l.rowPointers[row];p<l.rowPointers[row+1];++p)
        for(unsigned j=0;j<w;++j) panel[j*k+i]-=owner.jacobian[p]*state[l.columnIndices[p]*w+j];
    }
    if(!blockSolve(*block.solver,k,w)) return false;
    for(size_t i=0;i<k;++i) for(unsigned j=0;j<w;++j)
      state[block.layout.columns[i]*w+j]=panel[j*k+i];
    for(auto di:block.affectedDefinitions) if(!definition(di,false)) return false;
  }
  return true;
}

bool ReconstructedResponseBatch::Tile::factors(const Vector *const *rhs,unsigned w) {
  const auto &l=owner.layout;
  size_t n=l.size,m=l.feedbackRows.size();
  std::fill_n(state,n*w,0.0);
  if(!definitions(rhs,w,false)) return false;
  for(size_t i=0;i<m;++i) {
    auto row=l.feedbackRows[i];
    for(unsigned j=0;j<w;++j) panel[j*m+i]=(*rhs[j])[row];
    for(auto p=l.rowPointers[row];p<l.rowPointers[row+1];++p)
      for(unsigned j=0;j<w;++j) panel[j*m+i]-=owner.jacobian[p]*state[l.columnIndices[p]*w+j];
    if(owner.feedbackHealthScalingConfigured)
      for(unsigned j=0;j<w;++j) panel[j*m+i]*=owner.feedbackHealthResidualScale[i];
  }
  if(!std::all_of(state,state+n*w,[](double v){return std::isfinite(v);}) ||
     !std::all_of(panel,panel+m*w,[](double v){return std::isfinite(v);}) ||
     (owner.feedback && !blockSolve(*owner.feedback,m,w))) return false;
  std::fill_n(state,n*w,0.0);
  for(size_t i=0;i<m;++i) for(unsigned j=0;j<w;++j) {
    auto v=panel[j*m+i];
    if(owner.feedbackHealthScalingConfigured) v/=owner.feedbackHealthVariableScale[i];
    state[l.feedbackColumns[i]*w+j]=v;
  }
  return definitions(rhs,w,true);
}

bool ReconstructedResponseBatch::solve(const Core::Trial &trial, const Vector *const *rhs,
                                        Vector *const *out, unsigned w, ThreadPool *pool) {
  if(!owner.matches(trial) || !owner.qualified || !owner.factorized) {
    owner.failure=Core::Failure::StaleTrial; return false;
  }
  const size_t n=owner.layout.size;
  if (!rhs || !out || !w || w>capacity) return fail(Core::Failure::InvalidBinding);
  for(unsigned j=0;j<w;++j) {
    if(!rhs[j] || !out[j] || rhs[j]->size()!=n || out[j]->size()!=n ||
       std::find(out,out+j,out[j])!=out+j) return fail(Core::Failure::InvalidBinding);
    if(!std::all_of(rhs[j]->begin(),rhs[j]->end(),[](double x){return std::isfinite(x);}))
      return fail(Core::Failure::DomainFailure);
  }
  owner.failure=Core::Failure::None;
  owner.lastLinearCorrections=0;
  const auto count=workers(pool,w);
  unsigned corrected[tiles::limit]{};
  auto job=[&](unsigned id, uint64_t first, uint64_t end) {
    const size_t offset=n*first;
    Tile tile{owner,state.data()+offset,panel.data()+offset,solution+first,defect+first,
              count==1 ? size_t(0) : n*(end-first)};
    bool ok=tile.compute(rhs+first,end-first);
    corrected[id]=tile.correctionCount;
    return ok ? 0 : 1;
  };
  int error=count==1 ? job(0,0,w) : tiles::run(*pool,count,w,job);
  for(unsigned i=0;i<count;++i) owner.lastLinearCorrections+=corrected[i];
  if (error) return fail(Core::Failure::NumericalFailure);
  for(unsigned j=0;j<w;++j) *out[j]=solution[j];
  return true;
}

bool ReconstructedResponseBatch::Tile::compute(const Vector *const *rhs, unsigned w) {
  const size_t n=owner.layout.size;
  if(!factors(rhs,w)) return false;
  // 每一列沿原行验证，只有整批合格后才写调用方结果；校正保留原上限。
  // Validate each original row and use the same factors for at most three
  // corrections per direction. No caller's result is touched before all pass.
  unsigned active[maxWidth];
  for(unsigned j=0;j<w;++j) active[j]=j;
  for(size_t i=0;i<n;++i)
    for(unsigned j=0;j<w;++j) solution[j][i]=state[i*w+j];
  for(unsigned step=0,count=w;count;++step) {
    const Vector *corrections[maxWidth];
    unsigned m=0;
    for(unsigned lane=0;lane<count;++lane) {
      const unsigned j=active[lane];
      bool accurate=false;
      if(!owner.evaluateLinearDefect(*rhs[j],solution[j],accurate,defect[m]))
        return false;
      if(accurate) continue;
      if(step==3) return false;
      active[m]=j;
      corrections[m]=&defect[m];
      ++m;
    }
    if(!m) break;
    // 中文：只用本次试探的因子；已收敛列退出面板，其他列保留各自的原始右端。
    // Reuse only the factors of this very trial. Converged columns never
    // re-enter the panel; each other column keeps its own original RHS.
    if(!factors(corrections,m)) return false;
    correctionCount+=m;
    for(unsigned lane=0;lane<m;++lane) {
      auto &x=solution[active[lane]];
      bool progress=false;
      for(size_t i=0;i<n;++i) {
        const double updated=static_cast<double>(static_cast<long double>(x[i])+state[i*m+lane]);
        if(!std::isfinite(updated)) return false;
        progress|=updated!=x[i];
        x[i]=updated;
      }
      if(!progress) return false;
    }
    count=m;
  }
  return true;
}
}
#endif
