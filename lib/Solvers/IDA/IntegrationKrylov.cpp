// 中文：依据活动方程和真实稀疏图选择迭代路径，单场向量优化与多场准入分别判定。
// English: Route iterative solves by active equations and the actual sparse graph. Assess single-field vector optimizations separately from multifield eligibility.
#include "IntegrationKrylov.h"
#include "KrylovVectors.h"

#ifdef SUNDIALS_ENABLE
#include "FixedTimeExecution.h"
#include "StructuredInvocation.h"
#include "StructuredColoring.h"
#include "../SolverTiles.h"
#include "marco/Runtime/Simulation/Options.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <optional>
#include <stdexcept>
#ifdef MARCO_HAS_KRYLOV
#include <sunlinsol/sunlinsol_spgmr.h>
#include <sunlinsol/sunlinsol_spbcgs.h>
#endif

namespace marco::runtime::sundials::ida {

// IDAInit clones the prototype, so every subsequent solve must see the
// same layout. Only a pure, unswitched, single state field can enter here.
// 中文：只调整无局部闭包、无事件、单状态场的构造次序。线性路由仍由 configure 唯一决定。
bool IntegrationKrylov::stageVectors(IDAInstance &x) {
#ifdef MARCO_HAS_KRYLOV
  return vectors::available() && x.scalarVariablesNumber>=16384 &&
      x.structuredFrame && x.stateVariablesMapping.size()==1 &&
      x.variablesDimensions.size()==1 && x.variablesDimensions[0].rank()>=2 &&
      x.variablesDimensions[0].rank()<=3 && x.constraintComponents.empty() &&
      x.constraintComponentExecutions.empty() && x.constraintStateSets.empty() &&
      x.constraintExecutionEpochs.empty() && !x.pendingBasisSwitch &&
      !x.evaluatingBasisCandidate && !x.modelEvents.isConfigured() &&
      linearOptions().method!=LinearMethod::KLU;
#else
  return false;
#endif
}

// 中文：自动选择可以保留直接解。显式请求无法满足时必须报告原因。
// English: Automatic selection may keep the direct solver. An unsupported explicit request must report a failure.
bool IntegrationKrylov::configure(IDAInstance &x) {
  auto &slot = x.fixedTimeExecution->krylov;
  slot.reset();
  const auto request = linearOptions();
  if (request.method == LinearMethod::KLU) return true;
#ifndef MARCO_HAS_KRYLOV
  if (request.method == LinearMethod::Automatic) return true;
  std::cerr << "[IDA] This build has no SUNDIALS SPGMR/SPBCGS pair.\n";
  return false;
#else
  const bool safe = x.constraintComponents.empty() &&
      x.constraintComponentExecutions.empty() && x.constraintStateSets.empty() &&
      // An epoch domain may switch without a legacy state-set descriptor.
      // 有实际 epoch 登记时也不允许越过换基隔离，即便没有旧 state-set。
      x.constraintExecutionEpochs.empty() &&
      !x.pendingBasisSwitch && !x.evaluatingBasisCandidate &&
      !x.fixedTimeExecution->integrationCorrector;
  if (!safe) {
    if (request.method == LinearMethod::Automatic) return true;
    std::cerr << "[IDA] Iterative solve unavailable for constraints or basis switching.\n";
    return false;
  }

  const auto n = x.scalarVariablesNumber;
  const auto nnz = x.nonZeroValuesNumber;
  // Conservative automatic route: scalar families, small arrays and 1-D
  // systems stay direct. Scan only the actual registered multidimensional
  // candidate, not a row/column Cartesian product.
  // 自动路由只检查具备多维候选的实际稀疏行，不猜模型类型或外包支撑。
  uint64_t line = 1, widest = 0;
  bool grid = false;
  for (const auto &shape : x.variablesDimensions) {
    if (shape.rank() < 2 || shape.rank() > 3) continue;
    grid = true;
    line = std::max(line, std::min<uint64_t>(32, shape[shape.rank()-1]));
  }
  if (request.method == LinearMethod::Automatic) {
    if (!grid || n < 4096 || x.modelEvents.isConfigured() ||
        !x.batchPreparedAcrossFamilies || nnz / n > 64) return true;
    if (!x.chargeRequiredPreparation(n + nnz)) return false;
    for (uint64_t r = 0; r < n; ++r) {
      // Dense balance rows defeat the cheap diagonal projection.
      // 宽汇总行需整矩阵装配，自动策略保留直接解。
      if (x.jacobianMatrixData[r].size() > 64) return true;
      for (const auto &[column, value] : x.jacobianMatrixData[r]) {
        if (column < 0 || uint64_t(column) >= n) return false;
        uint64_t c = column;
        widest = std::max(widest, r < c ? c-r : r-c);
      }
    }
    if (widest < 64) return true;
  }

  // Include sparse layout, preconditioner and bounded Krylov workspace.
  // 预付稀疏工作区、预条件与迭代向量上界，显式失败不改走另一条路径。
  if (!n || n > UINT32_MAX || nnz > UINT32_MAX ||
      !x.chargeRequiredPreparation(80*n + 4*nnz + 1,
          sizeof(IntegrationKrylov) + 1024*n + 64*nnz + 65536))
    return false;
  auto plan = std::make_shared<IntegrationKrylov>(x);
  plan->method = request.method == LinearMethod::Automatic ?
      LinearMethod::GMRES : request.method;
  plan->conditioning = request.preconditioner.value_or(Conditioning::Diagonal);
  plan->observing = marco::runtime::simulation::getOptions().profiling;
  plan->tangent = x.batchPreparedAcrossFamilies && !x.directFamilies.empty() &&
      x.directFamilies.size() == x.batchJacobianFunctions.size();
  if (plan->tangent)
    for (auto &family : x.directFamilies) {
      const auto eq = family.equation;
      auto &jac = x.batchJacobianFunctions[eq];
      if (!jac.enabled || !jac.pureTangent || !jac.function ||
          jac.offsets.size() != jac.variables.size() ||
          family.rows != jac.count || family.rows > n ||
          x.equationOffsets[eq] > n-family.rows)
        return false;
    }
  // Scope the hint to the registered immutable graph, not a numerical
  // sample. Charge this solver's bounded symbolic setup before allocation.
  // 只有单场、全覆盖、纯方向且确实选择对角预条件时才建立投影。
  if (plan->tangent && plan->conditioning == Conditioning::Diagonal &&
      grid && x.variablesDimensions.size()==1 && x.directFamilies.size()==1 &&
      x.stateVariablesMapping.size()==1 && x.batchDirection.size()==n &&
      x.batchValues.size()==n && !x.modelEvents.isConfigured() &&
      (x.batchJacobianFunctions[0].colors.size()>4 ||
       (x.structuredFrame && x.structuredFrame->stream.ready()))) {
    structured::Coloring pattern;
    pattern.rank=x.variablesDimensions.front().rank();
    std::copy(x.variablesDimensions.front().begin(),
              x.variablesDimensions.front().end(),pattern.extent.begin());
    if (!x.chargeRequiredPreparation(5*n+nnz,9*n)) return false;
    auto status=pattern.isolate(x.jacobianMatrixData,plan->groups);
    if (status==structured::Coloring::Invalid) return false;
    if (status==structured::Coloring::Ready) plan->pivots.resize(n);
  }
  plan->preconditioner.allocate(plan->conditioning, n, nnz, line);
  if (stageVectors(x)) {
    const auto workers=tiles::capacity(&x.threadPool);
    if (!x.chargeRequiredPreparation(4,8192) ||
        !vectors::bind({&x.variablesVector, &x.derivativesVector,
                       &x.idVector, &x.tolerancesVector}, workers))
      return false;
    x.structuredFrame->vectorTeam=workers>1;
    if (plan->observing)
      std::cerr << "[ida-krylov] vector=openmp fixed_tiles=" << tiles::limit
                << " workers=" << workers << "\n";
  }
  const int side = plan->conditioning == Conditioning::None ?
      SUN_PREC_NONE : SUN_PREC_LEFT;
#if SUNDIALS_VERSION_MAJOR >= 6
  x.sparseMatrix = SUNSparseMatrix(n,n,nnz,CSR_MAT,x.ctx);
  if (plan->method == LinearMethod::GMRES)
    x.linearSolver = SUNLinSol_SPGMR(x.variablesVector,side,24,x.ctx);
  else
    x.linearSolver = SUNLinSol_SPBCGS(x.variablesVector,side,80,x.ctx);
#else
  x.sparseMatrix = SUNSparseMatrix(n,n,nnz,CSR_MAT);
  if (plan->method == LinearMethod::GMRES)
    x.linearSolver = SUNLinSol_SPGMR(x.variablesVector,side,24);
  else
    x.linearSolver = SUNLinSol_SPBCGS(x.variablesVector,side,80);
#endif
  if (!x.sparseMatrix || !x.linearSolver) return false;
  if (plan->method == LinearMethod::GMRES &&
      SUNLinSol_SPGMRSetMaxRestarts(x.linearSolver,2)) return false;
  if (plan->observing)
    std::cerr << "[ida-krylov] method="
              << (plan->method == LinearMethod::GMRES ? "spgmr" : "spbcgs")
              << " precond=" << int(plan->conditioning) << " n=" << n
              << " nnz=" << nnz << " automatic=" << (request.method == LinearMethod::Automatic)
              << " tangent=" << plan->tangent << " width=" << line << "\n";
  slot = std::move(plan);
  return true;
#endif
}

bool IntegrationKrylov::attach() {
  auto mem = owner.idaMemory;
  if (IDASetJacTimes(mem, bind, apply) != IDALS_SUCCESS) return false;
  if (conditioning != Conditioning::None &&
      IDASetPreconditioner(mem, prepare, solve) != IDALS_SUCCESS) return false;
  // Tighter than the IDA iterative default. Integration tolerances are not changed.
  // 仅收紧内层迭代，绝不替换模型容差。
  return IDASetEpsLin(mem, 0.01) == IDALS_SUCCESS;
}

IntegrationKrylov::~IntegrationKrylov() {
  if (observing)
    std::cerr << "[ida-krylov] builds=" << builds << " products=" << products
              << " setups=" << setups << " solves=" << solves << " probes=" << probes
              << " permuted=" << preconditioner.moved() << "\n";
}

IntegrationKrylov &IntegrationKrylov::state(void *data) {
  auto *x = static_cast<IDAInstance *>(data);
  if (!x || !x->fixedTimeExecution || !x->fixedTimeExecution->krylov)
    throw std::logic_error("Unbound IDA iterative linear solve");
  return *x->fixedTimeExecution->krylov;
}

int IntegrationKrylov::refresh(double time, double cj, N_Vector y,
                               N_Vector yp, N_Vector residual) {
  ++builds;
  return owner.jacobianMatrix(time,cj,y,yp,residual,owner.sparseMatrix,
                              &owner,nullptr,nullptr,nullptr);
}

int IntegrationKrylov::diagonal(double t, double cj, N_Vector y,
                                 N_Vector yp, N_Vector residual) {
  if (int code=bind(t,y,yp,residual,cj,&owner)) return code;
  auto &p=owner.batchJacobianFunctions[0];
  auto &seed=owner.batchDirection;
  auto &values=owner.batchValues;
  std::optional<structured::Invocation> scope;
  if (owner.structuredFrame) scope.emplace(*owner.structuredFrame,owner.threadPool);
  struct Reset {
    std::vector<double> &v;
    ~Reset() { std::fill(v.begin(),v.end(),0.); }
  } clear{seed};
  for (unsigned group=0;group<4;++group) {
    for (uint64_t i=0;i<seed.size();++i) seed[i]=groups[i]==group;
    ++probes;
    int result=p.function(t,cj,seed.data(),p.offsets.data(),values.data(),p.count);
    if (result) return result<0?-1:1;
    for (uint64_t i=0;i<seed.size();++i) {
      if (!std::isfinite(values[i])) return 1;
      if (groups[i]==group) pivots[i]=values[i];
    }
  }
  if (preconditioner.factorDiagonal(pivots)) return 0;
  // A missing numerical pivot can still admit a legal row permutation.
  // 真实零主元只表示自然次序失效，退回完整预条件装配，不伪造数值。
  groups.clear();
  scope.reset();
  if (int status=refresh(t,cj,y,yp,residual)) return status;
  return preconditioner.factor(owner.jacobianMatrixData) ? 0 : 1;
}

int IntegrationKrylov::prepare(realtype t, N_Vector y, N_Vector yp,
                                N_Vector r, realtype cj, void *data) try {
  auto &s = state(data);
  ++s.setups;
  if (!s.groups.empty()) return s.diagonal(t,cj,y,yp,r);
  if (int result = s.refresh(t,cj,y,yp,r)) return result;
  return s.preconditioner.factor(s.owner.jacobianMatrixData) ? 0 : 1;
} catch (...) { return -1; }

int IntegrationKrylov::solve(realtype, N_Vector, N_Vector, N_Vector,
                              N_Vector r, N_Vector z, realtype, realtype,
                              void *data) try {
  auto &s = state(data);
  ++s.solves;
  return s.preconditioner.solve(s.owner.threadPool, N_VGetArrayPointer(r),
                                N_VGetArrayPointer(z),
                                s.owner.structuredFrame &&
                                s.owner.structuredFrame->vectorTeam);
} catch (...) { return -1; }

// IDA binds one *current* linearization before its products, independently
// of the freshness schedule of the left preconditioner. Never use a stale
// preconditioner matrix to approximate Jv.
// IDA 在本次线性解前绑定当前点。不得把较早预条件器的系数当作 Jv。
int IntegrationKrylov::bind(realtype t, N_Vector y, N_Vector yp, N_Vector r,
                            realtype cj, void *data) try {
  auto &s = state(data);
  auto &x = s.owner;
  if (x.pendingBasisSwitch || x.evaluatingBasisCandidate ||
      !std::isfinite(t) || !std::isfinite(cj)) return -1;
  if (!s.tangent) return s.refresh(t,cj,y,yp,r);
  if (!x.validateBatchRegistration() || x.batchPreparedScopeActive) return -1;
  x.copyVariablesIntoMARCO(y,yp);
  if (x.modelEvents.isConfigured() && !x.modelEvents.update(t)) return -1;
  return 0;
} catch (...) { return -1; }

int IntegrationKrylov::apply(realtype t, N_Vector, N_Vector, N_Vector,
                             N_Vector v, N_Vector out, realtype cj,
                             void *data, N_Vector, N_Vector) try {
  return state(data).multiply(t,cj,v,out);
} catch (...) { return -1; }

int IntegrationKrylov::multiply(double t,double cj,N_Vector v,N_Vector out) {
  auto *input = N_VGetArrayPointer(v);
  auto *output = N_VGetArrayPointer(out);
  const auto n = owner.scalarVariablesNumber;
  if (!input || !output || input == output) return -1;
  ++products;
  if (tangent) {
    // Certified pure V2 turns a whole arbitrary seed into Jv, not one
    // forward pass per colour. Never carry a V3 ready bit across invocations.
    // 纯方向核一次吃掉真实向量，不传递其他方向的 ready 或种子。
    std::optional<structured::Invocation> scope;
    if (owner.structuredFrame) scope.emplace(*owner.structuredFrame,owner.threadPool);
    for (const auto &f : owner.directFamilies) {
      auto eq = f.equation;
      const auto &p = owner.batchJacobianFunctions[eq];
      int status = p.function(t,cj,input,p.offsets.data(),
                              output + owner.equationOffsets[eq],p.count);
      if (status) return status < 0 ? -1 : 1;
    }
    for (uint64_t r=0;r<n;++r)
      if (!std::isfinite(output[r])) return 1;
    return 0;
  }
  auto &pool = owner.threadPool;
  unsigned jobs = std::max<uint64_t>(1, std::min<uint64_t>(tiles::capacity(&pool),
                                                    owner.nonZeroValuesNumber/65536));
  return tiles::run(pool,jobs,n,[&](unsigned,uint64_t lo,uint64_t hi) {
    for (auto r=lo;r<hi;++r) {
      double sum = 0;
      for (const auto &[col,a]:owner.jacobianMatrixData[r])
        sum += a * input[col];
      if (!std::isfinite(sum)) return 1;
      output[r] = sum;
    }
    return 0;
  });
}
} // namespace marco::runtime::sundials::ida
#endif
