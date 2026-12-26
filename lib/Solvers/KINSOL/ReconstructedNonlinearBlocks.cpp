// 中文：按给定层序恢复隐式块和下游定义，只有同一试探中经过完整验证的因子可用于方向回代。
// English: Recover implicit blocks and downstream definitions in the supplied order. Directional solves require factors validated in the same trial.
#include "ReconstructedNonlinearBlocks.h"
#include "IndependentBlock.h"
#ifdef SUNDIALS_ENABLE
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>

namespace marco::runtime::sundials::kinsol {
namespace {
bool multiply(uint64_t a,uint64_t b,uint64_t &out) {
  if (b && a>std::numeric_limits<uint64_t>::max()/b) return false;
  out=a*b;return true;
}
bool add(uint64_t &a,uint64_t b) {
  if (a>std::numeric_limits<uint64_t>::max()-b) return false;
  a+=b;return true;
}
bool finite(const std::vector<double> &x) {
  return std::all_of(x.begin(),x.end(),[](double v){return std::isfinite(v);});
}
}

bool ReconstructedNonlinearSystem::initializeImplicit(
    const HierarchicalLayoutView &l,const HierarchicalCallbacks &callbacks,
    const Charge &charge,Failure &out) {
  uint64_t squares=0,cubes=0,units=0,bytes=0,value=0;
  uint64_t visits=l.original.columnIndices.size(),blockBytes=0;
  for (const auto &block:l.blocks) {
    uint64_t k=block.rows.size(),square=0,cube=0;
    if (!multiply(k,k,square) || !multiply(square,k,cube) ||
        !add(squares,square) || !add(cubes,cube)) {
      out=Failure::ResourceLimit;return false;
    }
  }
  // Prepay real private capacities, metadata closure walks and dense block
  // kernels before constructing any vectors/solver. This is the existing
  // owner's preparation ledger, not an optional or per-trial allowance.
  // 中文：先计私有容量、依赖遍历和块内核，再分配；不借可选额度或按trial重置。
  uint64_t successorVisits=0,successorEntries=0,successorBytes=0;
  if (!add(visits,l.original.size) || !add(visits,l.original.definitions.size()) ||
      !multiply(visits,l.blocks.size(),successorVisits) ||
      !multiply(l.original.definitions.size(),l.blocks.size(),successorEntries) ||
      !add(successorEntries,l.original.definitions.size()) ||
      !multiply(successorEntries,sizeof(uint64_t),successorBytes) ||
      !add(successorBytes,l.original.size) ||
      !add(units,l.original.size) || !add(units,squares) ||
      !multiply(visits,l.blocks.size(),value) || !add(units,value) ||
      !multiply(l.original.size,17,value) || !add(units,value) ||
      !multiply(units,16*sizeof(double),bytes) ||
      !multiply(l.blocks.size(),sizeof(ImplicitState::Block)+16384,blockBytes) ||
      !add(bytes,sizeof(ImplicitState)) || !add(bytes,blockBytes) ||
      !add(bytes,successorBytes) || !add(units,successorVisits) || !add(units,successorEntries) ||
      !add(units,visits) || !add(units,cubes) ||
      !multiply(l.original.size,sizeof(uint64_t),value) || !add(bytes,value) ||
      !multiply(successorVisits,3,value) || !add(units,value) || !charge(units,bytes)) {
    out=Failure::ResourceLimit;return false;
  }
  implicit=std::make_unique<ImplicitState>(*this,callbacks);
  if (!implicit->initialize(l)) {out=failure;implicit.reset();return false;}
  out=Failure::None;return true;
}

ReconstructedNonlinearSystem::ImplicitState::ImplicitState(
    ReconstructedNonlinearSystem &owner,const HierarchicalCallbacks &callbacks)
    :owner(owner),callbacks(callbacks),beforeDefinitions(owner.layout.size),
      beforePolish(owner.layout.size),
      writable(owner.layout.size,false) {}

bool ReconstructedNonlinearSystem::ImplicitState::initialize(const HierarchicalLayoutView &input) {
  const auto &l=owner.layout;
  std::vector<uint64_t> columnDefinition(l.size,0), columnBlock(l.size,0);
  std::vector<uint64_t> origin(l.size);
  blocks.resize(input.blocks.size());
  for (uint64_t i=0;i<blocks.size();++i) {
    blocks[i].layout=input.blocks[i];
    for (auto column:blocks[i].layout.columns) columnBlock[column]=i+1;
  }
  directions.resize(l.size);
  allDefinitions.resize(l.definitions.size());
  std::iota(allDefinitions.begin(),allDefinitions.end(),0);
  for (uint64_t i=0;i<l.definitions.size();++i)
    columnDefinition[l.definitions[i].column]=i+1;
  for (uint64_t i=0;i<blocks.size();++i) {
    auto &block=blocks[i];
    // Trace only the supplied block's real CSR dependencies through the
    // original definition DAG. Future layer dependencies are not silently
    // treated as constants or removed as sampled zeros.
    // 中文：仅沿原CSR／DAG求本块闭包，后续层依赖不能被当常量或数值零忽略。
    std::vector<bool> needed(l.definitions.size(),false);
    auto visit=[&](uint64_t row) {
      for (uint64_t p=l.rowPointers[row];p<l.rowPointers[row+1];++p) {
        auto column=l.columnIndices[p];
        if (columnBlock[column]>i+1) return false;
        if (columnDefinition[column]) needed[columnDefinition[column]-1]=true;
      }
      return true;
    };
    for (auto row:block.layout.rows) if (!visit(row)) return fail(Failure::InvalidBinding);
    for (uint64_t d=l.definitions.size();d>0;--d)
      if (needed[d-1] && !visit(l.definitions[d-1].row)) return fail(Failure::InvalidBinding);
    block.rows=block.layout.rows;
    for (uint64_t d=0;d<needed.size();++d) if (needed[d]) {
      block.definitions.push_back(d);block.rows.push_back(l.definitions[d].row);
    }
    std::sort(block.rows.begin(),block.rows.end());
    block.rows.erase(std::unique(block.rows.begin(),block.rows.end()),block.rows.end());
    // 中文：仅按拓扑序刷新依赖已解列的传递定义；主元是写入目标而非依赖，列表不携带数值。
    // A solved block writes exactly its own columns. Re-evaluate their transitive
    // definition users in the existing topological order. The pivot is a write,
    // not a dependency. This list contains coordinates only and carries no values.
    std::vector<bool> affected(l.size,false);
    for (auto column:block.layout.columns) affected[column]=true;
    size_t count=0;
    for (uint64_t d=0;d<l.definitions.size();++d) {
      const auto &definition=l.definitions[d];
      for (uint64_t p=l.rowPointers[definition.row];p<l.rowPointers[definition.row+1];++p) {
        if (p!=owner.definitionPivots[d] && affected[l.columnIndices[p]]) {
          affected[definition.column]=true;
          ++count;
          break;
        }
      }
    }
    block.affectedDefinitions.reserve(count);
    for (uint64_t d=0;d<l.definitions.size();++d)
      if (affected[l.definitions[d].column]) block.affectedDefinitions.push_back(d);
    uint64_t k=block.layout.columns.size();
    block.independent=independentBlock(l,block,origin);
    block.matrix.resize(block.independent ? k : k*k);
    block.rhs.resize(k);block.solution.resize(k);block.indices.resize(k);
    block.nominals.resize(k);
    block.residualScale.resize(k);
    std::iota(block.indices.begin(),block.indices.end(),0);
    auto config=owner.configuration.solver;config.size=k;config.nonZeros=block.matrix.size();
    block.solver=std::make_unique<SparseNonlinearSystem>(config,
        [this,i,k](N_Vector x,N_Vector f) {
          if (!evaluate(i,x,false)) return owner.recoverableFailure()?1:-1;
          for (uint64_t j=0;j<k;++j) N_VGetArrayPointer(f)[j]=owner.residual[blocks[i].layout.rows[j]];
          return 0;
        },[this,i,k](N_Vector x,N_Vector,SUNMatrix matrix) {
          if (!evaluate(i,x,true)) return owner.recoverableFailure()?1:-1;
          auto rows=SUNSparseMatrix_IndexPointers(matrix),columns=SUNSparseMatrix_IndexValues(matrix);
          auto values=SUNSparseMatrix_Data(matrix);
          if (blocks[i].independent) {
            for (uint64_t r=0;r<k;++r) {
              rows[r]=r;columns[r]=r;values[r]=blocks[i].matrix[r];
            }
            rows[k]=k;return 0;
          }
          for (uint64_t r=0;r<k;++r) {
            rows[r]=r*k;
            for (uint64_t c=0;c<k;++c) {columns[r*k+c]=c;values[r*k+c]=blocks[i].matrix[r*k+c];}
          }
          rows[k]=k*k;return 0;
        });
    if (!block.solver->initialize()) return fail(Failure::ResourceLimit);
    std::vector<double> variableScale(k),residualScale(k);
    for (uint64_t j=0;j<k;++j) {
      block.nominals[j]=owner.configuration.nominals[block.layout.columns[j]];
      variableScale[j]=1.0/block.nominals[j];
      residualScale[j]=owner.configuration.originalResidualScale[block.layout.rows[j]];
    }
    if (!block.solver->setScaling(variableScale,residualScale)) return fail(Failure::InvalidBinding);
  }
  if (l.feedbackColumns.size() >= 4) {
    feedbackSupport[0] = std::move(columnDefinition);
    feedbackSupport[1] = std::move(columnBlock);
  }
  return true;
}

void ReconstructedNonlinearSystem::ImplicitState::invalidate() {
  ready=false;iterations=0;
  for (auto &block:blocks) block.ready=false;
}

bool ReconstructedNonlinearSystem::ImplicitState::applyDefinitions(
    const std::vector<uint64_t> &definitions) {
  std::copy(owner.values.begin(),owner.values.end(),beforeDefinitions.begin());
  std::fill(writable.begin(),writable.end(),false);
  for (auto i:definitions) writable[owner.layout.definitions[i].column]=true;
  if (!owner.accept(callbacks.definitions(owner.trial.time,owner.values.data(),definitions))) return false;
  for (uint64_t i=0;i<owner.values.size();++i)
    if (!writable[i] && std::memcmp(&owner.values[i],&beforeDefinitions[i],sizeof(double)))
      return fail(Failure::InvalidBinding);
  return finite(owner.values) || fail(Failure::DomainFailure);
}

bool ReconstructedNonlinearSystem::ImplicitState::refresh(
    const std::vector<uint64_t> &rows,bool withJacobian) {
  if (!owner.accept(callbacks.residualRows(owner.trial.time,owner.values.data(),rows,owner.residual.data())))
    return false;
  for (auto row:rows) if (!std::isfinite(owner.residual[row])) return fail(Failure::DomainFailure);
  if (!withJacobian) return true;
  if (!owner.accept(callbacks.jacobianRows(owner.trial.time,owner.values.data(),rows,owner.jacobian.data())))
    return false;
  for (auto row:rows)
    for (uint64_t p=owner.layout.rowPointers[row];p<owner.layout.rowPointers[row+1];++p)
      if (!std::isfinite(owner.jacobian[p])) return fail(Failure::DomainFailure);
  return true;
}

// 中文：单方向遍历期间只读借用原 CSR 与真实主元槽，多列右端由批求解器处理。
// A direction is scalar here. Multi-column panels belong to the batch
// solver. Bind one read-only view of the original CSR, including its true
// pivot slots, for the duration of this sweep. No row data are retained.
namespace {
struct DefinitionSweep {
  using System=ReconstructedNonlinearSystem;
  const System::Definition *definitions;
  const uint64_t *rows, *columns, *pivots;
  const double *jacobian;
  double *values;
  const double *rhs;
  System::Failure error=System::Failure::None;

  bool apply(uint64_t id) {
    const auto &d=definitions[id];
    const auto pivot=pivots[id];
    if (jacobian[pivot]!=d.diagonal) {
      error=System::Failure::InvalidBinding;
      return false;
    }
    const auto start=rows[d.row],stop=rows[d.row+1];
    double v=rhs ? rhs[d.row] : 0.;
    // 中文：单源传递除主元外只读一项；较宽模板保留依赖顺序和 IEEE 零的符号。
    // A scalar transfer has just one read besides the pivot. Preserve
    // dependency order for wider stencils and both signs of IEEE zero.
    if (stop-start==2) {
      const auto p=start+(pivot==start);
      v-=jacobian[p]*values[columns[p]];
    } else if (stop-start>2) {
      for (auto p=start;p<pivot;++p) v-=jacobian[p]*values[columns[p]];
      for (auto p=pivot+1;p<stop;++p) v-=jacobian[p]*values[columns[p]];
    }
    // 中文：已核验的定义系数精确为正一或负一。
    // The checked definition coefficients are exactly +1 or -1.
    if (d.diagonal<0.) v=-v;
    if (!std::isfinite(v)) {
      error=System::Failure::NumericalFailure;
      return false;
    }
    values[d.column]=v;
    return true;
  }
};
}

bool ReconstructedNonlinearSystem::ImplicitState::propagate(double *matrix,
    const std::vector<uint64_t> &definitions,const uint64_t *support,uint64_t bit) {
  const auto &l=owner.layout;
  DefinitionSweep sweep{l.definitions.data(),l.rowPointers.data(),l.columnIndices.data(),
      owner.definitionPivots.data(),owner.jacobian.data(),matrix,nullptr};
  for (auto i:definitions) {
    if (support && !(support[l.definitions[i].column]&bit)) continue;
    if (!sweep.apply(i)) return fail(sweep.error);
  }
  return true;
}
bool ReconstructedNonlinearSystem::ImplicitState::propagateDefinition(uint64_t i,double *matrix) {
  const auto &l=owner.layout;
  DefinitionSweep sweep{l.definitions.data(),l.rowPointers.data(),l.columnIndices.data(),
      owner.definitionPivots.data(),owner.jacobian.data(),matrix,nullptr};
  return sweep.apply(i) || fail(sweep.error);
}

bool ReconstructedNonlinearSystem::ImplicitState::evaluate(uint64_t i,N_Vector x,bool withJacobian) {
  auto &block=blocks[i];const uint64_t k=block.layout.columns.size();
  block.ready=false;ready=false;
  for (uint64_t j=0;j<k;++j) owner.values[block.layout.columns[j]]=N_VGetArrayPointer(x)[j];
  if ((!owner.recoveredOnly && !applyDefinitions(block.definitions)) ||
      !refresh(block.rows,withJacobian)) return false;
  if (!withJacobian) return true;
  // The block matrix is still the same bounded local backend; only its
  // independent direction workspace is streamed, with unchanged row order.
  // 中文：块矩阵仍是原有有界后端，仅方向工作区串行复用，原行累加顺序保持。
  // Distinct row supports permit one simultaneous seed. Each row retains
  // its scalar multiply/add order. Only the certified structural zeros vanish.
  const auto lanes=block.independent ? uint64_t(1) : k;
  for (uint64_t j=0;j<lanes;++j) {
    std::fill(directions.begin(),directions.end(),0);
    if (block.independent)
      for(auto c:block.layout.columns) directions[c]=1;
    else directions[block.layout.columns[j]]=1;
    if (!propagate(directions.data(),block.definitions)) return false;
    for (uint64_t r=0;r<k;++r) {
      double value=0;auto row=block.layout.rows[r];
      for (uint64_t p=owner.layout.rowPointers[row];p<owner.layout.rowPointers[row+1];++p)
        value+=owner.jacobian[p]*directions[owner.layout.columnIndices[p]];
      block.matrix[r*lanes+j]=value;
    }
  }
  return finite(block.matrix) || fail(Failure::NumericalFailure);
}

bool ReconstructedNonlinearSystem::ImplicitState::factor(uint64_t i) {
  auto &block=blocks[i];block.ready=false;
  auto x=N_VGetArrayPointer(block.solver->getVariablesVector());
  for (uint64_t j=0;j<block.layout.columns.size();++j) x[j]=owner.values[block.layout.columns[j]];
  auto status=local && local->enabled() ? local->factorBlock(i)
                                       : block.solver->factorizeWithStatus(owner.trial.time);
  if (status!=SparseNonlinearSystem::FactorizationStatus::Success) {
    // A singular setup has already evaluated this trial's complete block F/J.
    // Report independently confirmed rank loss through the existing health
    // consumer before rejecting the private point. No candidate is published,
    // and callback/resource failures cannot masquerade as basis evidence.
    // 中文：奇异setup已算完本trial的块F/J；仅将再次确认的秩缺失送入原健康
    // 消费者，再拒绝私有点。不得发布候选，也不把回调／资源失败当换基依据。
    if (status==SparseNonlinearSystem::FactorizationStatus::Singular) {
      SparseNonlinearSystem::ConditionEstimate estimate;
      if (block.solver->estimateScaledSubmatrixCondition(block.indices,block.indices,estimate) &&
          estimate.rankDeficient)
        callbacks.condition(i,estimate);
    }
    if (owner.failure==Failure::None) {
      if (status==SparseNonlinearSystem::FactorizationStatus::ResourceFailure)
        owner.failure=Failure::ResourceLimit;
      else if (status==SparseNonlinearSystem::FactorizationStatus::EvaluationFailure)
        owner.failure=Failure::CallbackFailure;
      else owner.failure=Failure::NumericalFailure;
    }
    return false;
  }
  if (!block.anchor) {
    if (!block.solver->setScalingFromVariableNominals(block.nominals)) return fail(Failure::NumericalFailure);
    // A block's nominal anchor may weaken an original row's required norm.
    // Enforce both contracts before solving, rather than accepting KINSOL's
    // weaker success and then treating the original-residual rejection as a
    // callback error. The health estimator sees these same actual weights.
    // 中文：锚点不得削弱原行残差权重；内层同时满足两者，健康使用相同尺度。
    for (uint64_t j=0;j<block.layout.rows.size();++j)
      block.residualScale[j]=std::max(block.solver->getResidualScale()[j],
          owner.configuration.originalResidualScale[block.layout.rows[j]]);
    if (!block.solver->setScaling(block.solver->getVariableScale(),block.residualScale))
      return fail(Failure::NumericalFailure);
    block.anchor=true;
  }
  SparseNonlinearSystem::ConditionEstimate estimate;
  if (!block.solver->estimateScaledSubmatrixCondition(block.indices,block.indices,estimate) ||
      !callbacks.condition(i,estimate)) return fail(Failure::NumericalFailure);
  // 中文：凭据只对应本次分解及其缩放矩阵；重新求值、主动失效或刷新失败均撤销可用状态。
  // The receipt is owned by this factorization and its scaled matrix.
  // evaluate(), invalidate() and every failed refresh revoke readiness.
  block.condition=estimate;
  block.ready=true;return true;
}

bool ReconstructedNonlinearSystem::ImplicitState::reconstruct() {
  ready=false;
  for (uint64_t i=0;i<blocks.size();++i) {
    auto &block=blocks[i];
    if (!factor(i)) return false;
    // factor() has JUST refreshed this point's F/J and health. KINSOL's
    // initial-guess shortcut uses 0.01*fnormtol, stricter than its converged
    // iterate rule. Do not force a fresh line search on a representable point
    // already satisfying BOTH current solver and original row norms.
    // 中文：仅复用本次刚刷新F/J的点；已满足两套原门的舍入极限点无需再线搜索。
    bool converged=true;
    for (uint64_t j=0;j<block.layout.rows.size();++j) {
      auto row=block.layout.rows[j];double value=std::abs(owner.residual[row]);
      converged &= std::isfinite(value) && value*std::max(block.solver->getResidualScale()[j],
          owner.configuration.originalResidualScale[row])<=owner.configuration.solver.functionNormTolerance;
    }
    // Try a single diagonal Newton sweep with the current, health-checked
    // factors. Only the original unmodified two norms grant acceptance.
    // 独立标量行沿用本次有效主元，修正未满足双门则恢复并交给原求解器。
    if (!converged && block.independent && !local) {
      const auto k=block.layout.rows.size();
      auto x=N_VGetArrayPointer(block.solver->getVariablesVector());
      std::copy(owner.values.begin(),owner.values.end(),beforePolish.begin());
      bool safe=true;
      for (uint64_t j=0;j<k;++j) {
        const auto r=block.layout.rows[j];
        if (!block.matrix[j]) {safe=false;break;}
        double dx=-owner.residual[r]/block.matrix[j];
        if (!std::isfinite(dx) || std::abs(dx)>block.nominals[j]*0.1 ||
            !std::isfinite(x[j]+dx)) {safe=false;break;}
        block.solution[j]=x[j]+dx;
      }
      if (safe) {
        for (uint64_t j=0;j<k;++j) owner.values[block.layout.columns[j]]=block.solution[j];
        const bool evaluated=applyDefinitions(block.definitions) && refresh(block.rows,false);
        if (!evaluated && owner.failure!=Failure::DomainFailure) return false;
        bool ok=evaluated;
        for (uint64_t j=0;j<k && ok;++j) {
          auto r=block.layout.rows[j];
          ok=std::abs(owner.residual[r])*std::max(block.solver->getResidualScale()[j],
              owner.configuration.originalResidualScale[r])<=owner.configuration.solver.functionNormTolerance;
        }
        if (ok) {
          for (uint64_t j=0;j<k;++j) x[j]=block.solution[j];
          ++iterations;
          if (!factor(i) || !polish(i)) return false;
          continue;
        }
        std::copy(beforePolish.begin(),beforePolish.end(),owner.values.begin());
        owner.failure=Failure::None;
      }
    }
    if (!converged) {
      auto status=block.solver->solve(owner.trial.time);
      iterations+=block.solver->getLastNonlinearIterations();
      if (status!=SparseNonlinearSystem::SolveStatus::Success) {
        if (owner.failure==Failure::None) owner.failure=Failure::NumericalFailure;
        return false;
      }
    }
    auto values=N_VGetArrayPointer(block.solver->getVariablesVector());
    for (uint64_t j=0;j<block.layout.columns.size();++j) owner.values[block.layout.columns[j]]=values[j];
    if (!applyDefinitions(block.definitions) || !refresh(block.rows,false)) return false;
    for (auto row:block.rows)
      if (std::abs(owner.residual[row])*owner.configuration.originalResidualScale[row]>
          owner.configuration.solver.functionNormTolerance) return fail(Failure::OriginalResidualFailure);
    // 中文：仅在未执行求解且全部绑定值保持不变时复用当前块因子；精修或回滚后按原路径重做分解。
    // Reconstructing the definitions can change other private coordinates.
    // Retain this block's still-live factors only when no solver ran and
    // the *entire* bound value vector came back unchanged. A correction
    // or rollback inside polish always re-enters the original factor path.
    const bool unchanged=converged && block.ready &&
        std::memcmp(beforeDefinitions.data(),owner.values.data(),
                    owner.values.size()*sizeof(double))==0;
    if ((!unchanged && !factor(i)) || !polish(i)) return false;
  }
  return applyDefinitions(allDefinitions);
}

bool ReconstructedNonlinearSystem::ImplicitState::polish(uint64_t i) {
  auto &block=blocks[i];const uint64_t k=block.layout.columns.size();
  auto norm=[&]() {
    double result=0;
    for (uint64_t j=0;j<k;++j) {
      auto row=block.layout.rows[j];
      result=std::max(result,std::abs(owner.residual[row])*std::max(
          block.solver->getResidualScale()[j],owner.configuration.originalResidualScale[row]));
    }
    return result;
  };
  const double before=norm();
  if (before==0) return true;
  for (uint64_t j=0;j<k;++j) block.rhs[j]=-owner.residual[block.layout.rows[j]];
  if (!block.solver->solveFactorized(block.rhs,block.solution)) return fail(Failure::NumericalFailure);
  // One safeguarded Newton refinement of an ALREADY converged point. Its
  // purpose is to avoid amplifying a tiny condition error in downstream
  // definitions. This is not a second convergence loop or a relaxed norm.
  // Measure the small correction in the declared nominal scale. A relative
  // test against |x| collapses at zero: an already converged condition then
  // becomes a flat/inexact reconstruction while downstream derivatives still
  // describe the exact root. Keep the original private point unless the
  // original condition norm strictly improves, including all domain checks.
  // 中文：仅作一次原nominal尺度内的Newton精修；不能用接近零的当前值当
  // 尺度使求值变成平台。原条件范数不严格改善就还原，所有原门保持。
  bool changes=false;const double small=std::sqrt(std::numeric_limits<double>::epsilon());
  for (uint64_t j=0;j<k;++j) {
    double x=owner.values[block.layout.columns[j]],delta=block.solution[j],updated=x+delta;
    if (!std::isfinite(updated) || std::abs(delta)>small*block.nominals[j]) return true;
    changes |= updated!=x;
  }
  if (!changes) return true;
  std::copy(owner.values.begin(),owner.values.end(),beforePolish.begin());
  for (uint64_t j=0;j<k;++j) owner.values[block.layout.columns[j]]+=block.solution[j];
  bool evaluated=applyDefinitions(block.definitions) && refresh(block.rows,false);
  if (!evaluated && owner.failure!=Failure::DomainFailure) return false;
  bool acceptable=evaluated && norm()<before;
  if (acceptable)
    for (auto row:block.rows)
      acceptable &= std::isfinite(owner.residual[row]) && std::abs(owner.residual[row])*
          owner.configuration.originalResidualScale[row]<=owner.configuration.solver.functionNormTolerance;
  if (!acceptable) {
    std::copy(beforePolish.begin(),beforePolish.end(),owner.values.begin());
    owner.failure=Failure::None;
  }
  // Both acceptance and numerical rejection revoke the attempted point's
  // old matrix receipt. Refresh the chosen point before any Schur response.
  // 中文：无论接受精修或恢复原点，均重验所选点F/J后才允许Schur使用。
  return factor(i);
}

bool ReconstructedNonlinearSystem::ImplicitState::compose() {
  ready=false;
  // Refresh every block on exactly this private point before transporting
  // derivatives. Full J is then refreshed separately; partial callbacks do
  // not grant a full-Jacobian receipt or reuse an earlier trial's values.
  // 中文：先在同一私有点重分解各块，再重算完整J，不把子集求值当完整资格。
  for (uint64_t i=0;i<blocks.size();++i) if (!factor(i)) return false;
  if (!owner.accept(owner.callbacks.jacobian(owner.trial.time,owner.values.data(),owner.jacobian.data())) ||
      !finite(owner.jacobian)) return fail(owner.failure==Failure::None?Failure::DomainFailure:owner.failure);
  const auto &l=owner.layout;const uint64_t m=l.feedbackColumns.size();
  // 中文：采用结构捷径前仍须校验完整原矩阵，包括所有未改动的定义主元。
  // The original full matrix, including every untouched definition pivot,
  // is still validated at this point before taking structural shortcuts.
  for (uint64_t i=0;i<l.definitions.size();++i)
    if (owner.jacobian[owner.definitionPivots[i]]!=l.definitions[i].diagonal)
      return fail(Failure::InvalidBinding);
  if (local && local->enabled()) {
    if (local->composeForHealth()) return ready=true;
    if (owner.failure!=Failure::NumericalFailure) return false;
    // 中文：回调或健康检查失败均不得进入此重试。
    // No callback or health error is eligible for this retry.
    owner.failure=Failure::None;
  }
  // A structurally singleton feedback row has exactly one possible seed.
  // BLT propagation of the joint seed is therefore an exact scatter.
  // 由完整读闭包证明每行至多一个方向，沿同一层次回代一次。
  if (m>1 && owner.feedbackPatternRows.size()==m+1 &&
      std::adjacent_find(owner.feedbackPatternRows.begin(),owner.feedbackPatternRows.end(),
        [](auto a,auto b){return b!=a+1;})==owner.feedbackPatternRows.end() &&
      std::all_of(blocks.begin(),blocks.end(),[](const auto &b){return b.independent;})) {
    auto &seed=owner.reconstructionJacobian;
    std::fill(seed.begin(),seed.end(),0.);
    for (auto col:l.feedbackColumns) seed[col]=1;
    if (!propagate(seed.data(),allDefinitions)) return false;
    for (auto &block:blocks)
      if (!solveBlockDirection(block) || !propagate(seed.data(),block.affectedDefinitions))
        return false;
    if (!finite(seed)) return fail(Failure::NumericalFailure);
    for (uint64_t i=0;i<m;++i)
      if (!owner.storeFeedbackRow(i,owner.feedbackPatternRows[i])) return false;
    return ready=true;
  }
  if (!owner.directionStarts.empty()) {
    ready=owner.composeDirections();
    return ready;
  }
  // Directions are independent once all blocks have been factorized at this
  // point. Stream through the same layer order with one n-coordinate vector;
  // never refresh a callback or carry a preceding direction's private values.
  // 中文：同点分解后方向独立，按原层序复用n维容量；不新增回调或运输旧方向值。
  for (uint64_t direction=0;direction<m;++direction) {
    const auto &word = feedbackSupport[(direction/64)%2];
    const uint64_t *support = word.empty() ? nullptr : word.data();
    const uint64_t bit = uint64_t{1} << (direction%64);
    std::fill(owner.reconstructionJacobian.begin(),owner.reconstructionJacobian.end(),0);
    owner.reconstructionJacobian[l.feedbackColumns[direction]]=1;
    if (!propagate(owner.reconstructionJacobian.data(),allDefinitions,support,bit)) return false;
    for (auto &block:blocks) {
      // Independent blocks have separate support per lane. A mask collision
      // can only add work. The unindexed path still solves the whole block.
      // 独立列的可达性不同。只有所有列都不可达才允许跳过整块。
      if (support && (block.independent
          ? std::none_of(block.layout.columns.begin(),block.layout.columns.end(),
                         [&](auto c){return support[c]&bit;})
          : !(support[block.layout.columns.front()] & bit))) continue;
      if (!solveBlockDirection(block)) return false;
      if (!propagate(owner.reconstructionJacobian.data(),block.affectedDefinitions,support,bit)) return false;
    }
    if (!owner.storeFeedbackDirection(direction)) return false;
  }
  ready=finite(owner.rawFeedbackJacobian) && finite(owner.reconstructionJacobian);
  return ready || fail(Failure::NumericalFailure);
}

bool ReconstructedNonlinearSystem::ImplicitState::solveBlockDirection(Block &block) {
  const auto &l=owner.layout;
  for(size_t i=0;i<block.layout.rows.size();++i) {
    const auto row=block.layout.rows[i];
    double value=0;
    for(auto p=l.rowPointers[row];p<l.rowPointers[row+1];++p)
      value-=owner.jacobian[p]*owner.reconstructionJacobian[l.columnIndices[p]];
    block.rhs[i]=value;
  }
  if(!block.solver->solveFactorized(block.rhs,block.solution) || !finite(block.solution))
    return fail(Failure::NumericalFailure);
  for(size_t i=0;i<block.layout.columns.size();++i)
    owner.reconstructionJacobian[block.layout.columns[i]]=block.solution[i];
  return true;
}

bool ReconstructedNonlinearSystem::ImplicitState::solveRhsBlock(
    Block &block, const std::vector<double> &rhs) {
  const auto &l=owner.layout;
    if (!block.ready) return fail(Failure::StaleTrial);
    for (uint64_t r=0;r<block.layout.rows.size();++r) {
      auto row=block.layout.rows[r];double value=rhs[row];
      for (uint64_t p=l.rowPointers[row];p<l.rowPointers[row+1];++p)
        value-=owner.jacobian[p]*owner.linearPrivate[l.columnIndices[p]];
      block.rhs[r]=value;
    }
    if (!block.solver->solveFactorized(block.rhs,block.solution)) return fail(Failure::NumericalFailure);
    for (uint64_t c=0;c<block.layout.columns.size();++c)
      owner.linearPrivate[block.layout.columns[c]]=block.solution[c];
  return true;
}

bool ReconstructedNonlinearSystem::ImplicitState::linearRhs(
    const std::vector<double> &rhs, bool back) {
  if (!ready) return fail(Failure::StaleTrial);
  const auto &layout=owner.layout;
  DefinitionSweep sweep{layout.definitions.data(),layout.rowPointers.data(),layout.columnIndices.data(),
      owner.definitionPivots.data(),owner.jacobian.data(),owner.linearPrivate.data(),rhs.data()};
  if (externalSchedule && exteriorRhs == &rhs) {
    const auto &dir = back ? externalSchedule->backward : externalSchedule->forward;
    const size_t ndef = owner.layout.definitions.size();
    for (auto k = dir.offsets[exteriorColumn]; k < dir.offsets[exteriorColumn+1]; ++k) {
      auto operation = dir.operations[k];
      if (operation < ndef) {
        if (!sweep.apply(operation)) return fail(sweep.error);
      } else if (!solveRhsBlock(blocks[operation-ndef], rhs)) return false;
    }
    return finite(owner.linearPrivate) || fail(Failure::NumericalFailure);
  }
  for (size_t i=0;i<layout.definitions.size();++i)
    if (!sweep.apply(i)) return fail(sweep.error);
  for (auto &block:blocks) {
    if (!solveRhsBlock(block,rhs)) return false;
    for (auto id:block.affectedDefinitions)
      if (!sweep.apply(id)) return fail(sweep.error);
  }
  return finite(owner.linearPrivate) || fail(Failure::NumericalFailure);
}

uint64_t ReconstructedNonlinearSystem::getImplicitNonlinearIterations() const {
  return implicit?implicit->iterations:0;
}
uint64_t ReconstructedNonlinearSystem::getImplicitBlockCount() const {
  return implicit?implicit->blocks.size():0;
}
bool ReconstructedNonlinearSystem::estimateImplicitCondition(
    uint64_t i,SparseNonlinearSystem::ConditionEstimate &estimate) const {
  if (!implicit || !jacobianAvailable || i>=implicit->blocks.size() || !implicit->blocks[i].ready)
    return false;
  estimate=implicit->blocks[i].condition;
  return true;
}
} // namespace marco::runtime::sundials::kinsol
#endif
