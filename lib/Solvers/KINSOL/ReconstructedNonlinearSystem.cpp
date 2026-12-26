// 中文：按已验证的定义图与反馈布局恢复局部解；只有原残差和线性缺陷达标的结果才能传给调用者。
// English: Reconstruct local solutions using the validated definition graph and feedback layout. Check original residuals and linear defects before returning the corresponding results.
#include "marco/Runtime/Solvers/KINSOL/ReconstructedNonlinearSystem.h"
#ifdef SUNDIALS_ENABLE
#include "ReconstructedNonlinearBlocks.h"
#include "ReconstructedConditionalStart.h"
#include "AnchoredMatrixEquilibration.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>

namespace marco::runtime::sundials::kinsol {
namespace {
bool product(uint64_t a, uint64_t b, uint64_t &out) {
  if (b && a > std::numeric_limits<uint64_t>::max() / b) return false;
  out = a * b;
  return true;
}
bool sum(uint64_t &a, uint64_t b) {
  if (a > std::numeric_limits<uint64_t>::max() - b) return false;
  a += b;
  return true;
}
bool finite(const std::vector<double> &values) {
  return std::all_of(values.begin(), values.end(),
                     [](double value) { return std::isfinite(value); });
}
} // namespace

std::unique_ptr<ReconstructedNonlinearSystem>
ReconstructedNonlinearSystem::create(const Layout &l, const Configuration &c,
                                     Callbacks callbacks, const Charge &charge,
                                     Failure &failure) {
  return createImpl(l,c,std::move(callbacks),charge,failure,nullptr,nullptr);
}

std::unique_ptr<ReconstructedNonlinearSystem>
ReconstructedNonlinearSystem::createHierarchical(
    const HierarchicalLayout &l,const Configuration &c,
    HierarchicalCallbacks callbacks,const Charge &charge,Failure &failure) {
  return createHierarchical(HierarchicalLayoutView{l.original,l.blocks},c,std::move(callbacks),charge,failure);
}

std::unique_ptr<ReconstructedNonlinearSystem>
ReconstructedNonlinearSystem::createHierarchical(
    const HierarchicalLayoutView &l,const Configuration &c,
    HierarchicalCallbacks callbacks,const Charge &charge,Failure &failure) {
  return createImpl(l.original,c,std::move(callbacks.original),charge,failure,&l,&callbacks);
}

std::unique_ptr<ReconstructedNonlinearSystem>
ReconstructedNonlinearSystem::createImpl(
    const Layout &l,const Configuration &c,Callbacks callbacks,const Charge &charge,
    Failure &failure,const HierarchicalLayoutView *hierarchy,
    const HierarchicalCallbacks *hierarchicalCallbacks) {
  failure = Failure::InvalidBinding;
  const uint64_t n = l.size, m = l.feedbackColumns.size();
  uint64_t implicitCount=0,implicitSquares=0;
  if (hierarchy) {
    if (hierarchy->blocks.empty() || hierarchy->blocks.size()>n ||
        !hierarchicalCallbacks || !hierarchicalCallbacks->definitions ||
        !hierarchicalCallbacks->residualRows || !hierarchicalCallbacks->jacobianRows ||
        !hierarchicalCallbacks->condition) return nullptr;
    for (const auto &block:hierarchy->blocks) {
      if (block.rows.empty() || block.rows.size()!=block.columns.size() ||
          !sum(implicitCount,block.rows.size())) return nullptr;
      uint64_t square;
      if(!product(block.rows.size(),block.columns.size(),square) || !sum(implicitSquares,square)) {
        failure=Failure::ResourceLimit;
        return nullptr;
      }
    }
  }
  // A source-bound publication view may be all definitions or all feedback.
  // The same complete row/column partition and DAG validation still apply.
  // 中文：发布视图可全定义或全反馈，仍完整验证分区与依赖顺序。
  if (!n || m>n || (hierarchy && m==n) || l.feedbackRows.size() != m ||
      n>static_cast<uint64_t>(std::numeric_limits<sunindextype>::max()) ||
      l.columnIndices.size()>static_cast<uint64_t>(std::numeric_limits<sunindextype>::max()) ||
      implicitCount>n-m || l.definitions.size() != n-m-implicitCount ||
      l.rowPointers.size() != n + 1 ||
      l.rowPointers.front() || l.rowPointers.back() != l.columnIndices.size() ||
      c.nominals.size() != n || c.originalResidualScale.size() != n ||
      !callbacks.reconstruct || !callbacks.residual || !callbacks.jacobian ||
      !charge || !(c.solver.functionNormTolerance > 0) ||
      !(c.solver.scaledStepTolerance > 0) ||
      !std::isfinite(c.solver.functionNormTolerance) ||
      !std::isfinite(c.solver.scaledStepTolerance)) return nullptr;
  // 中文：原owner先付结构验证、复制、矩阵及内核容量的累计费用。失败不返还。
  // 不按候选或trial重置，也不使用可选批量优化额度。
  // Precharge validation, copies, matrices and kernel capacity to the existing
  // owner. Failure never refunds work; no per-candidate/trial reset or optional
  // batch allowance is used here.
  // The m² allowance remains for possible sparse-factor fill, not a dense
  // direction/feedback payload. Direction searches are still charged work.
  // 中文：m²保留为稀疏分解可能fill的上界，不分配密集方向／反馈；查找仍计费。
  uint64_t lookupLevels=1;
  for (auto width=m;width>1;width>>=1) ++lookupLevels;
  uint64_t nm, mm, nWork, mWork, healthWork, responseWork, passes,extra,
      capacity=0,units=0,bytes;
  if (!product(n, m, nm) || !product(m, m, mm) ||
      !product(n, 10, nWork) || !product(m, 20, mWork) ||
      !sum(capacity,n) || !sum(capacity,n) || !sum(capacity,nWork) || !sum(capacity,mWork) ||
      !sum(capacity,l.protectedRows.size()) || !sum(capacity,l.protectedColumns.size()) ||
      !sum(capacity,l.columnIndices.size()) || !sum(capacity,mm) ||
      !product(capacity,16*sizeof(double),bytes) ||
      !product(l.definitions.size(),sizeof(uint64_t),extra) || !sum(bytes,extra) ||
      !sum(bytes,sizeof(ReconstructedNonlinearSystem)+sizeof(SparseNonlinearSystem)+16384) ||
      !sum(units,capacity) || !sum(units,nm) ||
      !product(mm,lookupLevels,extra) || !sum(units,extra) ||
      !product(mm,3,healthWork) || !sum(units,healthWork) ||
      !product(hierarchy?hierarchy->blocks.size()+1:1,2,passes) || !sum(passes,2) ||
      !product(l.columnIndices.size(),passes,responseWork) ||
      !product(implicitSquares,4,extra) || !sum(responseWork,extra) ||
      !product(mm,2,extra) || !sum(responseWork,extra) ||
      !product(responseWork,4,extra) || !sum(units,extra) ||
      !charge(units, bytes)) {
    failure = Failure::ResourceLimit;
    return nullptr;
  }
  std::vector<int64_t> rows(n, -1), columns(n, -1);
  std::vector<uint64_t> pivots(l.definitions.size());
  for (uint64_t i = 0; i < m; ++i) {
    if (l.feedbackRows[i] >= n || l.feedbackColumns[i] >= n ||
        rows[l.feedbackRows[i]] != -1 || columns[l.feedbackColumns[i]] != -1)
      return nullptr;
    rows[l.feedbackRows[i]] = columns[l.feedbackColumns[i]] = -2;
  }
  for (uint64_t i = 0; i < l.definitions.size(); ++i) {
    const auto &d = l.definitions[i];
    if (d.row >= n || d.column >= n || rows[d.row] != -1 ||
        columns[d.column] != -1 || (d.diagonal != 1 && d.diagonal != -1))
      return nullptr;
    rows[d.row] = columns[d.column] = i;
  }
  if (hierarchy) {
    for (uint64_t i=0;i<hierarchy->blocks.size();++i) {
      const auto &block=hierarchy->blocks[i];
      for (uint64_t j=0;j<block.rows.size();++j) {
        auto row=block.rows[j],column=block.columns[j];
        if (row>=n || column>=n || rows[row]!=-1 || columns[column]!=-1) return nullptr;
        rows[row]=columns[column]=-3-static_cast<int64_t>(i);
      }
    }
  }
  if (std::find(rows.begin(),rows.end(),-1)!=rows.end() ||
      std::find(columns.begin(),columns.end(),-1)!=columns.end()) return nullptr;
  for (uint64_t row : l.protectedRows)
    if (row >= n || (rows[row] != -2 && !(hierarchy && rows[row]<-2))) return nullptr;
  for (uint64_t column : l.protectedColumns)
    if (column >= n || (columns[column] != -2 && !(hierarchy && columns[column]<-2))) return nullptr;
  for (uint64_t row = 0; row < n; ++row) {
    if (l.rowPointers[row] > l.rowPointers[row + 1] ||
        l.rowPointers[row + 1] > l.columnIndices.size()) return nullptr;
    uint64_t previous = n;
    bool diagonal = false;
    for (uint64_t k = l.rowPointers[row]; k < l.rowPointers[row + 1]; ++k) {
      uint64_t column = l.columnIndices[k];
      if (column >= n || (previous != n && column <= previous)) return nullptr;
      previous = column;
      if (rows[row] >= 0 && columns[column] >= rows[row] &&
          column != l.definitions[rows[row]].column) return nullptr;
      if (rows[row] >= 0 && column == l.definitions[rows[row]].column) {
        diagonal = true;
        pivots[rows[row]] = k;
      }
    }
    if (rows[row] >= 0 && !diagonal) return nullptr;
  }
  for (uint64_t i = 0; i < n; ++i)
    if (!(c.nominals[i] > 0) || !std::isfinite(c.nominals[i]) ||
        !std::isfinite(1.0/c.nominals[i]) ||
        !(c.originalResidualScale[i] > 0) ||
        !std::isfinite(c.originalResidualScale[i])) return nullptr;
  try {
    auto result = std::unique_ptr<ReconstructedNonlinearSystem>(
        new ReconstructedNonlinearSystem(l, c, std::move(callbacks)));
    result->definitionPivots = std::move(pivots);
    if (hierarchy && !result->initializeImplicit(*hierarchy,*hierarchicalCallbacks,charge,failure))
      return nullptr;
    if (!result->initialize(hierarchy,charge,failure)) {
      return nullptr;
    }
    failure = Failure::None;
    return result;
  } catch (const std::bad_alloc &) {
    failure = Failure::ResourceLimit;
    return nullptr;
  }
}

ReconstructedNonlinearSystem::ReconstructedNonlinearSystem(
    const Layout &l, const Configuration &c, Callbacks callbacks)
    : layout(l), configuration(c), callbacks(std::move(callbacks)),
      feedbackRowIndex(l.size, -1), feedbackColumnIndex(l.size, -1),
      values(l.size), residual(l.size), jacobian(l.columnIndices.size()),
      reconstructionJacobian(l.size),
      feedbackBefore(l.feedbackColumns.size()), linearPrivate(l.size),
      reducedRhs(l.feedbackRows.size()), reducedSolution(l.feedbackRows.size()),
      completeResponse(l.size), feedbackIndices(l.feedbackRows.size()), originalIndices(l.size),
      originalRowPointers(l.rowPointers.begin(),l.rowPointers.end()),
      originalColumnIndices(l.columnIndices.begin(),l.columnIndices.end()),
      originalVariableScale(l.size),feedbackNominals(l.feedbackColumns.size()),
      responseCandidate(l.size),responseDefect(l.size),
      feedbackColumnMaxima(l.feedbackColumns.size()), evaluatedPoint(l.size) {
  for (uint64_t i = 0; i < l.feedbackRows.size(); ++i) {
    feedbackRowIndex[l.feedbackRows[i]] = i;
    feedbackColumnIndex[l.feedbackColumns[i]] = i;
    feedbackNominals[i]=c.nominals[l.feedbackColumns[i]];
  }
  std::iota(feedbackIndices.begin(), feedbackIndices.end(), 0);
  std::iota(originalIndices.begin(), originalIndices.end(), 0);
  for (uint64_t i=0;i<l.size;++i) originalVariableScale[i]=1.0/c.nominals[i];
  chartRows.reserve(l.feedbackRows.size());
  chartColumns.reserve(l.feedbackColumns.size());
}
ReconstructedNonlinearSystem::~ReconstructedNonlinearSystem() = default;

bool ReconstructedNonlinearSystem::initialize(
    const HierarchicalLayoutView *hierarchy,const Charge &charge,Failure &creationFailure) {
  auto c = configuration.solver;
  const uint64_t m = layout.feedbackColumns.size();
  // The complete validated definition DAG also has a legitimate zero-width
  // feedback boundary. Its original residual/Jacobian and response checks
  // below remain mandatory; do not invent a nonlinear unknown or solver.
  // 中文：全定义DAG无需伪造反馈，仍消费完整原式、J及回代响应。
  if (!m) return true;
  if(!prepareFeedbackPattern(hierarchy,charge,creationFailure))return false;
  creationFailure=Failure::ResourceLimit;
  c.size = m;
  c.nonZeros = feedbackPatternColumns.size();
  feedback = std::make_unique<SparseNonlinearSystem>(c,
      [this, m](N_Vector x, N_Vector f) {
        if (!evaluate(x, false)) return recoverableFailure() ? 1 : -1;
        for (uint64_t i = 0; i < m; ++i)
          N_VGetArrayPointer(f)[i] = residual[layout.feedbackRows[i]] *
              (feedbackHealthScalingConfigured?feedbackHealthResidualScale[i]:1);
        return 0;
      },
      [this, m](N_Vector x, N_Vector, SUNMatrix j) {
        if (!evaluate(x, true)) return recoverableFailure() ? 1 : -1;
        // Composition has checked every direction, including outside-pattern
        // values. Transport the original CSR without a second dense copy.
        // 中文：组合时已逐方向检查模式外值；这里只运输原CSR，不复制密集矩阵。
        auto pointers = SUNSparseMatrix_IndexPointers(j);
        auto columns = SUNSparseMatrix_IndexValues(j);
        auto data = SUNSparseMatrix_Data(j);
        std::copy(feedbackPatternRows.begin(),feedbackPatternRows.end(),pointers);
        std::copy(feedbackPatternColumns.begin(),feedbackPatternColumns.end(),columns);
        for (uint64_t i = 0; i < m; ++i) {
          for (auto position=feedbackPatternRows[i];
               position<feedbackPatternRows[i+1];++position) {
            const auto k=feedbackPatternColumns[position];
            long double value=rawFeedbackJacobian[position];
            if(feedbackHealthScalingConfigured)
              value=value*feedbackHealthResidualScale[i]/feedbackHealthVariableScale[k];
            data[position]=static_cast<double>(value);
            if(!std::isfinite(data[position]) ||
                (data[position]==0 && value!=0)) {
              failure=Failure::NumericalFailure;
              return -1;
            }
          }
        }
        return 0;
      });
  if (!feedback->initialize()) return false;
  std::vector<double> variableScale(m), residualScale(m);
  for (uint64_t i = 0; i < m; ++i) {
    variableScale[i] = 1.0 / configuration.nominals[layout.feedbackColumns[i]];
    residualScale[i] = configuration.originalResidualScale[layout.feedbackRows[i]];
  }
  feedbackHealthVariableScale = variableScale;
  feedbackHealthResidualScale = residualScale;
  feedbackOriginalVariableScale = variableScale;
  feedbackOriginalResidualScale = residualScale;
  return feedback->setScaling(variableScale, residualScale);
}

void ReconstructedNonlinearSystem::invalidate() {
  active = qualified = factorized = jacobianAvailable = false;
  evaluationCurrent = evaluationJacobianCurrent = false;
  failure = Failure::None;
  if (implicit) implicit->invalidate();
}
bool ReconstructedNonlinearSystem::matches(const Trial &t) const {
  return active && trial.epoch == t.epoch && trial.generation == t.generation &&
         trial.side == t.side && std::memcmp(&trial.time, &t.time, sizeof(double)) == 0;
}
bool ReconstructedNonlinearSystem::accept(Evaluation status) {
  if (status == Evaluation::Success) return true;
  failure = status == Evaluation::DomainFailure ? Failure::DomainFailure
                                               : Failure::CallbackFailure;
  qualified = factorized = jacobianAvailable = false;
  evaluationCurrent = evaluationJacobianCurrent = false;
  return false;
}
bool ReconstructedNonlinearSystem::recoverableFailure() const {
  // A nested nonlinear trial may be numerically rejected without being an
  // invalid callback. Preserve that distinction through the outer KINSOL.
  // 中文：内层数值拒绝保持可恢复身份；绑定／回调错误仍为致命失败。
  return failure==Failure::DomainFailure || (implicit &&
      (failure==Failure::NumericalFailure || failure==Failure::OriginalResidualFailure));
}
bool ReconstructedNonlinearSystem::reconstruct() {
  if (recoveredOnly) return finite(values);
  for (uint64_t i = 0; i < feedbackBefore.size(); ++i)
    feedbackBefore[i] = values[layout.feedbackColumns[i]];
  if (implicit ? !implicit->reconstruct() :
      !accept(callbacks.reconstruct(trial.time, values.data()))) return false;
  for (uint64_t i = 0; i < feedbackBefore.size(); ++i)
    if (std::memcmp(&values[layout.feedbackColumns[i]], &feedbackBefore[i], sizeof(double))) {
      failure = Failure::InvalidBinding;
      return false;
    }
  if (!finite(values)) {
    failure = Failure::DomainFailure;
    return false;
  }
  return true;
}
bool ReconstructedNonlinearSystem::begin(const Trial &t,
                                        const std::vector<double> &acceptedValues) {
  return beginImpl(t,acceptedValues,false);
}
bool ReconstructedNonlinearSystem::beginRecovered(const Trial &t,
    const std::vector<double> &acceptedValues) {
  return beginImpl(t,acceptedValues,true);
}
bool ReconstructedNonlinearSystem::beginImpl(const Trial &t,
    const std::vector<double> &acceptedValues,bool recovered) {
  invalidate();
  recoveredOnly=recovered;
  lastNonlinearIterations=0;
  if (t.epoch != layout.epoch || !std::isfinite(t.time) ||
      acceptedValues.size() != layout.size || !finite(acceptedValues)) {
    failure = Failure::InvalidBinding;
    return false;
  }
  trial = t;
  active = true;
  std::copy(acceptedValues.begin(), acceptedValues.end(), values.begin());
  try {
    if (!reconstruct()) { active = false; return false; }
  } catch (...) {
    failure = Failure::CallbackFailure;
    active = false;
    return false;
  }
  for (uint64_t i = 0; i < layout.feedbackColumns.size(); ++i)
    N_VGetArrayPointer(feedback->getVariablesVector())[i] = values[layout.feedbackColumns[i]] *
        (feedbackHealthScalingConfigured?feedbackHealthVariableScale[i]:1);
  return true;
}

bool ReconstructedNonlinearSystem::composeDirectDefinition(uint64_t index) {
  const auto &d=layout.definitions[index];
  double value=0;
  // 中文：保留原 CSR 次序，非分层求值仍逐项除以已认证的带符号单位主元。
  // Keep the source CSR order, including the per-term division by the
  // certified signed unit pivot in the non-hierarchical evaluator.
  for (auto k=layout.rowPointers[d.row];k<layout.rowPointers[d.row+1];++k)
    if (k!=definitionPivots[index])
      value-=jacobian[k]*reconstructionJacobian[layout.columnIndices[k]]/d.diagonal;
  if (!std::isfinite(value)) {failure=Failure::NumericalFailure;return false;}
  reconstructionJacobian[d.column]=value;
  return true;
}

bool ReconstructedNonlinearSystem::composeJacobian() {
  if (directionStarts.empty())
    std::copy_n(feedbackPatternRows.begin(),layout.feedbackRows.size(),feedbackSlots.begin());
  if (implicit) return implicit->compose();
  for (size_t i=0;i<layout.definitions.size();++i) {
    if (jacobian[definitionPivots[i]]!=layout.definitions[i].diagonal) {
      failure=Failure::InvalidBinding;
      return false;
    }
  }
  if (!directionStarts.empty()) return composeDirections();
  for (size_t j=0;j<layout.feedbackColumns.size();++j) {
    std::fill(reconstructionJacobian.begin(),reconstructionJacobian.end(),0);
    reconstructionJacobian[layout.feedbackColumns[j]]=1;
    for (size_t i=0;i<layout.definitions.size();++i)
      if (!composeDirectDefinition(i)) return false;
    if (!storeFeedbackDirection(j)) return false;
  }
  return true;
}

// 中文：回退时按列递增顺序推进每行游标；模式外条目仍须求值，非零时必须拒绝。
// Bounded fallback. Both the direction traversal and each feedback CSR row
// are in ascending column order. Advance one cursor per row without searching.
// An off-pattern entry must still be evaluated and rejected if nonzero.
bool ReconstructedNonlinearSystem::storeFeedbackDirection(uint64_t direction) {
  if (!finite(reconstructionJacobian)) {
    failure=Failure::NumericalFailure;
    return false;
  }
  for (size_t row=0;row<layout.feedbackRows.size();++row) {
    auto &at=feedbackSlots[row];
    const auto end=uint64_t(feedbackPatternRows[row+1]);
    const bool stored=at<end && uint64_t(feedbackPatternColumns[at])==direction;
    if (!storeFeedbackRow(row,stored ? at++ : rawFeedbackJacobian.size())) return false;
    if (direction+1==layout.feedbackColumns.size() && at!=end) {
      failure=Failure::InvalidBinding;
      return false;
    }
  }
  return true;
}

bool ReconstructedNonlinearSystem::storeFeedbackRow(uint64_t i,uint64_t slot) {
  const auto row=layout.feedbackRows[i];
  double value=0;
  for (auto k=layout.rowPointers[row];k<layout.rowPointers[row+1];++k)
    value+=jacobian[k]*reconstructionJacobian[layout.columnIndices[k]];
  if (!std::isfinite(value)) {failure=Failure::NumericalFailure;return false;}
  if (slot<rawFeedbackJacobian.size()) rawFeedbackJacobian[slot]=value;
  else if (value!=0) {failure=Failure::InvalidBinding;return false;}
  return true;
}
bool ReconstructedNonlinearSystem::evaluate(N_Vector x, bool withJacobian) {
  qualified = factorized = jacobianAvailable = false;
  // The private values can be written by hierarchical recovery as well as by
  // feedback updates. Compare the COMPLETE point, and the exact incoming
  // physical feedback values, before borrowing a same-trial result. Never
  // use time equality or a small numerical difference as a cache key.
  // 中文：层次恢复也会写私有量，须逐位比较全点和实际反馈输入，不按时间
  // 或容差命中。这里只省重复求值，不授予候选、健康或发布资格。
  bool unchanged = active && failure == Failure::None && evaluationCurrent &&
      std::memcmp(values.data(),evaluatedPoint.data(),values.size()*sizeof(double))==0;
  for (uint64_t i=0;unchanged && !recoveredOnly && i<layout.feedbackColumns.size();++i) {
    double value=N_VGetArrayPointer(x)[i]/
        (feedbackHealthScalingConfigured?feedbackHealthVariableScale[i]:1);
    unchanged=std::memcmp(&value,&values[layout.feedbackColumns[i]],sizeof(double))==0;
  }
  if (unchanged && (!withJacobian || evaluationJacobianCurrent)) return true;
  evaluationCurrent = evaluationJacobianCurrent = false;
  failure = Failure::None;
  if (!active) { failure = Failure::StaleTrial; return false; }
  // Imported completed coordinates are authoritative for validation. The
  // feedback vector only supplies a factorization workspace in this mode;
  // Dc*x followed by division is not bit-preserving and must not change the
  // very point whose source-bound completion is being checked. Ordinary NLS
  // still transports its evolving scaled unknowns through the original path.
  // 中文：已完成导入点只读验证；乘除缩放可变1 ULP，不能因此改写被验点。
  // 普通NLS仍按原路径运输不断变化的缩放未知量。
  for (uint64_t i = 0; !recoveredOnly && i < layout.feedbackColumns.size(); ++i)
    values[layout.feedbackColumns[i]] = N_VGetArrayPointer(x)[i] /
        (feedbackHealthScalingConfigured?feedbackHealthVariableScale[i]:1);
  if (!reconstruct() || !accept(callbacks.residual(trial.time, values.data(), residual.data())))
    return false;
  if (!finite(residual)) { failure = Failure::DomainFailure; return false; }
  if (!withJacobian) {
    std::copy(values.begin(),values.end(),evaluatedPoint.begin());
    evaluationCurrent=true;
    return true;
  }
  // Hierarchical composition refreshes every block's required rows and then
  // produces the complete original J itself. Its block propagation reads
  // only that block's certified row closure, so a whole-J evaluation here is
  // redundant and is overwritten before the feedback consumer can read it.
  // Keep the final full-J/finiteness/health checks on a cache miss. A hit above
  // already binds this complete result to the identical private input.
  // 中文：层次compose先刷新各块所需原行，再独立生产完整J。块传播只读
  // 已认证的本块行闭包，此处整J会在反馈消费前被覆盖；保留末次完整J、
  // 有限性与健康检查；上方同trial命中已绑定完全相同输入，绝不跨trial。
  if (!implicit) {
    if (!accept(callbacks.jacobian(trial.time, values.data(), jacobian.data()))) return false;
    if (!finite(jacobian)) { failure = Failure::DomainFailure; return false; }
  }
  if (!composeJacobian()) return false;
  std::copy(values.begin(),values.end(),evaluatedPoint.begin());
  evaluationCurrent=evaluationJacobianCurrent=true;
  return true;
}
bool ReconstructedNonlinearSystem::checkOriginalResidual() {
  for (uint64_t i = 0; i < layout.size; ++i)
    if (!std::isfinite(residual[i]) ||
        std::abs(residual[i]) * configuration.originalResidualScale[i] >
            configuration.solver.functionNormTolerance) {
      failure = Failure::OriginalResidualFailure;
      return false;
    }
  return true;
}
ReconstructedConditionalStart::ReconstructedConditionalStart(ReconstructedNonlinearSystem &core,
    void *data,Prepare initializer):context(data),callback(initializer) {
  if (!core.implicit || !callback || core.implicit->conditionalStart) {
    core.failure=ReconstructedNonlinearSystem::Failure::InvalidBinding;
    return;
  }
  owner=&core;
  core.implicit->conditionalStart=this;
}
ReconstructedConditionalStart::~ReconstructedConditionalStart() {
  if (owner) owner->implicit->conditionalStart=nullptr;
}

SparseNonlinearSystem::SolveStatus ReconstructedNonlinearSystem::solve() {
  using Status = SparseNonlinearSystem::SolveStatus;
  lastNonlinearIterations=0;
  if (!active) { failure = Failure::StaleTrial; return Status::FatalFailure; }
  if (recoveredOnly) { failure = Failure::InvalidBinding; return Status::FatalFailure; }
  qualified = factorized = jacobianAvailable = false;
  try {
    if (!feedback) {
      if (!evaluate(nullptr,false) || !checkOriginalResidual()) return Status::RecoverableFailure;
      qualified=true;
      return Status::Success;
    }
    if (!anchorScalingConfigured && !inspectImpl(trial,false))
      return failure==Failure::CallbackFailure || failure==Failure::InvalidBinding
                 ? Status::FatalFailure : Status::RecoverableFailure;
    if (implicit) {
      // Revalidate all rows on the current input; a receipt from a preceding
      // solve/trial is insufficient. Keep the same original/feedback norms.
      // 中文：在当前输入重验全部原行；不运输前一次trial的收敛回执。
      if (!inspectImpl(trial,false)) return recoverableFailure()?Status::RecoverableFailure:Status::FatalFailure;
      bool converged=true;
      for (uint64_t i=0;i<layout.size;++i)
        converged &= std::isfinite(residual[i]) && std::abs(residual[i])*configuration.originalResidualScale[i]
            <=configuration.solver.functionNormTolerance;
      for (uint64_t i=0;i<layout.feedbackRows.size();++i)
        converged &= std::abs(residual[layout.feedbackRows[i]])*feedback->getResidualScale()[i]*
            (feedbackHealthScalingConfigured?feedbackHealthResidualScale[i]:1)
            <=configuration.solver.functionNormTolerance;
      if (converged) {
        // A small residual alone does not justify skipping KINSOL: a weakly
        // scaled row can still require a resolvable complete correction.
        // Inspect already prepared these exact factors. Reuse their prepaid
        // RHS/response scratch without certifying or changing the private point.
        // 中文：仅小R不能证明无需求解；复用同点因子／预付空间检查完整修正，
        // 不追加F/J或状态写入，也不伪造qualified/factorized回执。
        for (uint64_t i=0;i<layout.size;++i) responseDefect[i]=-residual[i];
        if (!applyLinearFactors(responseDefect))
          return recoverableFailure()?Status::RecoverableFailure:Status::FatalFailure;
        bool negligible=true;
        for (uint64_t row=0;row<layout.size;++row) {
          long double sum=0,magnitude=std::abs(responseDefect[row]);
          for (auto p=layout.rowPointers[row];p<layout.rowPointers[row+1];++p) {
            long double term=static_cast<long double>(jacobian[p])*
                completeResponse[layout.columnIndices[p]];
            sum+=term;magnitude+=std::abs(term);
          }
          long double defect=static_cast<long double>(responseDefect[row])-sum;
          if (!std::isfinite(defect) || !std::isfinite(magnitude)) {
            failure=Failure::NumericalFailure;
            return Status::RecoverableFailure;
          }
          // The no-op proof needs a roundoff-relative backward check. The
          // ordinary response's absolute fnorm allowance would accept a zero
          // response for any small RHS and cannot certify this shortcut.
          // 中文：无操作证明只容许求积舍入；普通响应的绝对fnorm不适用于此。
          long double bound=(layout.rowPointers[row+1]-layout.rowPointers[row]+2)*
              std::numeric_limits<double>::epsilon()*magnitude;
          negligible &= std::abs(defect)<=bound;
          long double stepBound=configuration.solver.scaledStepTolerance*
              (static_cast<long double>(configuration.nominals[row])+std::abs(values[row]));
          negligible &= std::abs(completeResponse[row])<=stepBound;
        }
        // Insufficient finite evidence only declines this optional shortcut;
        // the original KINSOL route and all original-row checks remain below.
        // 中文：有限但证明不足时执行原KINSOL，不放宽停止精度或隐藏失败。
        if (negligible) {qualified=true;return Status::Success;}
        // The unchanged point needs a resolvable correction. If its owner
        // has a source-bound conditional start, prepare it before the single
        // native solve. A starting value never grants a nonlinear receipt.
        // 原有无操作证明未过时才准备源初值，原生非线性求解仍只调用一次。
        if (const auto *start=implicit->conditionalStart) {
          const auto prepared=start->prepare(values);
          if (prepared!=Status::Success) return prepared;
        }
      }
    }
    auto status = feedback->solve(trial.time);
    lastNonlinearIterations=feedback->getLastNonlinearIterations();
    if (status != Status::Success) {
      qualified = factorized = jacobianAvailable = false;
      if (failure == Failure::None) failure = Failure::NumericalFailure;
      return status;
    }
    if (!evaluate(feedback->getVariablesVector(), false) || !checkOriginalResidual())
      return failure == Failure::DomainFailure || failure == Failure::OriginalResidualFailure
                 ? Status::RecoverableFailure : Status::FatalFailure;
    qualified = true;
    return Status::Success;
  } catch (...) {
    failure = Failure::CallbackFailure;
    qualified = factorized = jacobianAvailable = false;
    return Status::FatalFailure;
  }
}
bool ReconstructedNonlinearSystem::qualifyRecovered(const Trial &t) {
  if (!matches(t) || !recoveredOnly || !jacobianAvailable) {
    failure=Failure::StaleTrial;return false;
  }
  if (!checkOriginalResidual()) return false;
  qualified=factorized=true;
  return true;
}
bool ReconstructedNonlinearSystem::factorize(const Trial &t) {
  return factorizeImpl(t,true);
}
bool ReconstructedNonlinearSystem::factorizeCurrent(const Trial &t) {
  return factorizeImpl(t,false);
}
bool ReconstructedNonlinearSystem::factorizeImpl(const Trial &t,bool refresh) {
  if (!matches(t) || !qualified) { failure = Failure::StaleTrial; return false; }
  if (!inspectImpl(t,refresh) || !checkOriginalResidual()) return false;
  qualified = factorized = true;
  return true;
}
bool ReconstructedNonlinearSystem::inspect(const Trial &t) {
  return inspectImpl(t,true);
}
bool ReconstructedNonlinearSystem::inspectImpl(const Trial &t,bool refresh) {
  if (!matches(t)) { failure = Failure::StaleTrial; return false; }
  // A failed refresh revokes the old factorization before any callback. Even
  // an early allocation/backend failure cannot leave a reusable old receipt.
  // 中文：刷新开始即撤销旧资格，早期分配／后端失败也不能留下旧分解回执。
  qualified = factorized = jacobianAvailable = false;
  if (refresh || failure!=Failure::None)
    evaluationCurrent=evaluationJacobianCurrent=false;
  try {
    if (!feedback) {
      if (!evaluate(nullptr,true) || !checkOriginalResidual()) return false;
      jacobianAvailable=true;
      return true;
    }
    if (!feedbackHealthScalingConfigured) {
      // 中文：NM-08b的原行下界约束停止精度，不是跨量纲矩阵的坐标。
      // 在同一原J／组合J上一次建立参考尺度；以后每次仍估计当前J。
      // 失败不授予健康或发布资格，物理chart及原残差义务均保留。
      // The original-row floor protects stopping accuracy. Anchor from the
      // actual J before factorization, then solve in v=Dc*w, Ft=Dr*F. Physical
      // chart and full original-residual obligations remain independent.
      if (!evaluate(feedback->getVariablesVector(),true)) return false;
      // Reproduce the original nominal/row-anchor norm on the ORIGINAL J.
      // 中文：原停止锚点仍按原J／nominal计算，不按平衡后的矩阵重定义。
      for(uint64_t row=0;row<layout.feedbackRows.size();++row) {
        double magnitude=0;
        for(auto p=feedbackPatternRows[row];p<feedbackPatternRows[row+1];++p)
          magnitude+=std::abs(rawFeedbackJacobian[p])*
              feedbackNominals[feedbackPatternColumns[p]];
        if(!std::isfinite(magnitude)) {failure=Failure::NumericalFailure;return false;}
        feedbackOriginalResidualScale[row]=std::max(1.0/std::max(1.0,magnitude),
            configuration.originalResidualScale[layout.feedbackRows[row]]);
      }
      // Reset unpublished scratch after an earlier failed preparation.
      // 中文：前次失败的私有尺度不是有效锚点，从原配置重新准备。
      for (uint64_t i=0;i<layout.feedbackColumns.size();++i) {
        feedbackHealthVariableScale[i]=1.0/feedbackNominals[i];
        feedbackHealthResidualScale[i]=
            configuration.originalResidualScale[layout.feedbackRows[i]];
      }
      if (!equilibrateReferenceMatrix(layout.feedbackColumns.size(),
              feedbackPatternRows,feedbackPatternColumns,rawFeedbackJacobian,
              feedbackHealthVariableScale,feedbackHealthResidualScale,
              feedbackColumnMaxima)) {
        failure = Failure::NumericalFailure;
        return false;
      }
      feedbackHealthScalingConfigured = true;
      for (uint64_t i=0;i<layout.feedbackColumns.size();++i) {
        auto *x=N_VGetArrayPointer(feedback->getVariablesVector());
        x[i]=values[layout.feedbackColumns[i]]*feedbackHealthVariableScale[i];
        if (!std::isfinite(x[i])) {failure=Failure::NumericalFailure;return false;}
      }
    }
    if (!anchorScalingConfigured) {
      // Same nominal/anchor policy, applied to the actual composed feedback
      // matrix. Original full residual weights remain independently enforced.
      // 中文：复用原nominal／锚点规则，输入为真实组合反馈J；
      // 原完整残差权重独立保留，不能借新表示放宽原式检查。
      // The feedback solve must enforce the same original-row floor as the
      // implicit blocks. Otherwise a weakened anchor norm can declare the
      // unchanged warm start converged while checkOriginalResidual rejects it.
      // 中文：反馈锚点也不能削弱原行；此时分解已撤销，借用已预付RHS容量，
      // 不保存跨trial数值，也不放宽健康／原式验收。
      // 中文：Dr/Dc只改变执行坐标。把原停止权重逆向运输，不能因平衡
      // 放宽NM-08b；这里借用已预付RHS／solution容量，不新增临时矩阵。
      // Transport the original stopping weights contravariantly; balancing
      // cannot relax NM-08b. Reuse precharged RHS/solution storage.
      for (uint64_t i=0;i<layout.feedbackRows.size();++i) {
        reducedRhs[i]=feedbackOriginalResidualScale[i]/
            feedbackHealthResidualScale[i];
        reducedSolution[i]=1.0/feedbackNominals[i]/feedbackHealthVariableScale[i];
      }
      if (!feedback->setScaling(reducedSolution,reducedRhs)) {
        failure=Failure::NumericalFailure;
        return false;
      }
      anchorScalingConfigured=true;
    }
    const bool fresh = implicit && implicit->local && implicit->local->enabled() && recoveredOnly
        ? implicit->local->factorFeedback() : feedback->factorize(trial.time);
    if (!fresh) {
      if (failure == Failure::None) failure = Failure::NumericalFailure;
      return false;
    }
    jacobianAvailable = true;
    return true;
  } catch (...) {
    failure = Failure::CallbackFailure;
    qualified = factorized = jacobianAvailable = false;
    return false;
  }
}
bool ReconstructedNonlinearSystem::applyInspectedLinear(
    const Trial &t, const std::vector<double> &rhs, std::vector<double> &response) {
  return applyInspectedLinear(t,rhs,response,{});
}

bool ReconstructedNonlinearSystem::applyInspectedLinear(
    const Trial &t, const std::vector<double> &rhs, std::vector<double> &response,
    const LinearAcceptance &acceptance) {
  if (!matches(t) || !jacobianAvailable) {
    failure = Failure::StaleTrial;
    return false;
  }
  if (rhs.size() != layout.size || response.size() != layout.size) {
    failure = Failure::InvalidBinding;
    return false;
  }
  if (!finite(rhs)) { failure = Failure::DomainFailure; return false; }
  failure = Failure::None;
  try {
    if (implicit && implicit->local && implicit->local->solve(rhs,response,acceptance))
      return true;
    return refineLinearResponse(rhs,response,acceptance);
  }
  catch (...) {
    failure=Failure::CallbackFailure;
    qualified=factorized=false;
    return false;
  }
}

bool ReconstructedNonlinearSystem::solveLinear(
    const Trial &t, const std::vector<double> &rhs, std::vector<double> &response) {
  if (!matches(t) || !qualified || !factorized) {
    failure = Failure::StaleTrial;
    return false;
  }
  if (rhs.size() != layout.size || response.size() != layout.size) {
    failure = Failure::InvalidBinding;
    return false;
  }
  if (!finite(rhs)) { failure = Failure::DomainFailure; return false; }
  failure=Failure::None;
  if (implicit && implicit->local && implicit->local->solve(rhs,response,{}))
    return true;
  return refineLinearResponse(rhs,response,{});
}

bool ReconstructedNonlinearSystem::refineLinearResponse(
    const std::vector<double> &rhs,std::vector<double> &response,
    const LinearAcceptance &acceptance) {
  lastLinearCorrections=0;
  if (!applyLinearFactors(rhs)) {qualified=factorized=false;return false;}
  std::copy(completeResponse.begin(),completeResponse.end(),responseCandidate.begin());
  // 中文：线性分解返回成功并不证明完整原行已满足。用原J检查同点缺陷，
  // 仅复用当前因子作至多3次校正；不追加F/J、NLS迭代或模型setter。
  // 原输出只在完整检查通过后发布；失败撤销本次分解使用资格。
  // A backend success does not certify the complete original linear rows.
  // Check their defect and reuse these same factors for at most 3 corrections.
  // No F/J, nonlinear iteration or setter is added. Publish only after the
  // original-row check; failure revokes the response/factorization receipt.
  for(unsigned step=0;step<=3;++step) {
    bool accurate=false;
    if(!linearDefect(rhs,responseCandidate,accurate)) break;
    if(acceptance) accurate=acceptance(responseCandidate);
    if(accurate) {
      std::copy(responseCandidate.begin(),responseCandidate.end(),response.begin());
      return true;
    }
    if(step==3) break;
    ++lastLinearCorrections;
    if(!applyLinearFactors(responseDefect)) break;
    bool progress=false;
    for(uint64_t i=0;i<layout.size;++i) {
      double updated=static_cast<double>(static_cast<long double>(responseCandidate[i])+completeResponse[i]);
      if(!std::isfinite(updated)) {failure=Failure::NumericalFailure;break;}
      progress |= updated!=responseCandidate[i];
      responseCandidate[i]=updated;
    }
    if(!progress || failure!=Failure::None) break;
  }
  if(failure==Failure::None) failure=Failure::NumericalFailure;
  qualified=factorized=false;
  return false;
}

bool ReconstructedNonlinearSystem::linearDefect(
    const std::vector<double> &rhs,const std::vector<double> &candidate,bool &accurate) {
  if (evaluateLinearDefect(rhs,candidate,accurate,responseDefect)) return true;
  failure=Failure::NumericalFailure;
  return false;
}

bool ReconstructedNonlinearSystem::evaluateLinearDefect(
    const std::vector<double> &rhs,const std::vector<double> &candidate,
    bool &accurate,std::vector<double> &error) const {
  accurate=true;
  for(uint64_t row=0;row<layout.size;++row) {
    long double sum=0,magnitude=0;
    for(uint64_t p=layout.rowPointers[row];p<layout.rowPointers[row+1];++p) {
      long double term=static_cast<long double>(jacobian[p])*candidate[layout.columnIndices[p]];
      sum+=term;magnitude+=std::abs(term);
    }
    long double defect=static_cast<long double>(rhs[row])-sum;
    error[row]=static_cast<double>(defect);
    if(!std::isfinite(error[row])) return false;
    // Original relative/absolute norm plus the standard floating-point dot
    // product error envelope. It cannot exempt a violated zero/identity row.
    // 中文：原绝对／相对停止精度加浮点求积误差界；不是按最大行统一放宽。
    long double bound=configuration.solver.functionNormTolerance*std::max(1.0,std::abs(rhs[row]))+
        (layout.rowPointers[row+1]-layout.rowPointers[row]+2)*
        std::numeric_limits<double>::epsilon()*magnitude;
    accurate &= std::abs(defect)<=bound;
  }
  return true;
}

bool ReconstructedNonlinearSystem::applyLinearFactors(const std::vector<double> &rhs) {
  std::fill(linearPrivate.begin(), linearPrivate.end(), 0);
  // p = D^-1 b_def contains the direct input/derivative-seed contribution.
  // Omitting it would drop h_u even when the feedback solve is correct.
  // 中文：p含直接输入及导数seed的贡献，不能只传播h_w而丢失h_u。
  if (implicit) {
    if (!implicit->linearRhs(rhs,false)) return false;
  } else for (const auto &d : layout.definitions) {
    double value = rhs[d.row];
    for (uint64_t k = layout.rowPointers[d.row]; k < layout.rowPointers[d.row + 1]; ++k)
      if (layout.columnIndices[k] != d.column)
        value -= jacobian[k] * linearPrivate[layout.columnIndices[k]];
    linearPrivate[d.column] = value / d.diagonal;
  }
  const uint64_t m = layout.feedbackRows.size();
  for (uint64_t i = 0; i < m; ++i) {
    uint64_t row = layout.feedbackRows[i];
    reducedRhs[i] = rhs[row];
    for (uint64_t k = layout.rowPointers[row]; k < layout.rowPointers[row + 1]; ++k)
      reducedRhs[i] -= jacobian[k] * linearPrivate[layout.columnIndices[k]];
    if (feedbackHealthScalingConfigured) reducedRhs[i]*=feedbackHealthResidualScale[i];
  }
  if (!finite(linearPrivate) || !finite(reducedRhs) ||
      (feedback && !feedback->solveFactorized(reducedRhs, reducedSolution))) {
    failure = Failure::NumericalFailure;
    qualified = factorized = false;
    return false;
  }
  if (feedbackHealthScalingConfigured)
    for (uint64_t i=0;i<m;++i) reducedSolution[i]/=feedbackHealthVariableScale[i];
  // 中文：已知反馈方向后，沿原定义／条件块直接回代同一个RHS，
  // 不以p+H*w的两个巨大中间量相加恢复小坐标。分解、原J及实际M不变；
  // H仍用于组合反馈Jacobian，不能删除原外部输入或导数seed贡献。
  // With the feedback response known, back-substitute the same original RHS
  // through the existing definition/condition factors. Avoid recovering small
  // coordinates as the sum of huge p and H*w terms. H still composes the
  // feedback Jacobian; original input/derivative-seed contributions remain.
  std::fill(linearPrivate.begin(),linearPrivate.end(),0);
  for(uint64_t i=0;i<m;++i)linearPrivate[layout.feedbackColumns[i]]=reducedSolution[i];
  if(implicit) {
    if(!implicit->linearRhs(rhs,true))return false;
  } else for(const auto &d:layout.definitions) {
    long double value=rhs[d.row];
    for(auto p=layout.rowPointers[d.row];p<layout.rowPointers[d.row+1];++p)
      if(layout.columnIndices[p]!=d.column)
        value-=static_cast<long double>(jacobian[p])*linearPrivate[layout.columnIndices[p]];
    linearPrivate[d.column]=static_cast<double>(value/d.diagonal);
  }
  std::copy(linearPrivate.begin(),linearPrivate.end(),completeResponse.begin());
  if (!finite(completeResponse)) { failure = Failure::NumericalFailure; return false; }
  return true;
}
bool ReconstructedNonlinearSystem::copyCandidate(const Trial &t, std::vector<double> &out) const {
  if (!matches(t) || !qualified || out.size() != layout.size) return false;
  std::copy(values.begin(), values.end(), out.begin());
  return true;
}
bool ReconstructedNonlinearSystem::estimateFeedbackCondition(
    SparseNonlinearSystem::ConditionEstimate &estimate) const {
  if (!feedback && jacobianAvailable) {
    estimate={0,1,1,1,1,false,false};
    return true;
  }
  return jacobianAvailable && feedbackHealthScalingConfigured &&
      feedback->estimateScaledSubmatrixCondition(feedbackHealthView(),
          feedbackIndices, feedbackIndices, estimate);
}
SparseNonlinearSystem::ScaledJacobianView
ReconstructedNonlinearSystem::feedbackHealthView() const {
  auto matrix = feedback->getJacobianMatrix();
  return {layout.feedbackColumns.size(), rawFeedbackJacobian.size(),
      SUNSparseMatrix_IndexPointers(matrix), SUNSparseMatrix_IndexValues(matrix),
      rawFeedbackJacobian.data(), feedbackHealthVariableScale.data(),
      feedbackHealthResidualScale.data()};
}
bool ReconstructedNonlinearSystem::estimateChartCondition(
    const std::vector<uint64_t> &rows,const std::vector<uint64_t> &columns,
    SparseNonlinearSystem::ConditionEstimate &estimate) const {
  // The estimator consumes an explicit original-matrix view. A completely
  // reconstructed closure has no feedback solver; use an existing block's
  // estimator workspace without manufacturing a feedback unknown or matrix.
  // 中文：完整原矩阵估计复用现有块工作区；零反馈时不伪造未知量。
  auto *estimator=feedback?feedback.get():implicit && !implicit->blocks.empty()?
      implicit->blocks.front().solver.get():nullptr;
  return jacobianAvailable && estimator && estimator->estimateScaledSubmatrixCondition(
      originalView(),rows,columns,estimate);
}
bool ReconstructedNonlinearSystem::estimateOriginalCondition(
    SparseNonlinearSystem::ConditionEstimate &estimate) const {
  return estimateChartCondition(originalIndices,originalIndices,estimate);
}
SparseNonlinearSystem::ScaledJacobianView ReconstructedNonlinearSystem::originalView() const {
  // Checked signed-index transport of the immutable original CSR. This is a
  // numeric view only; it neither overwrites the solver matrix nor gives an
  // old full-closure certificate to the reduced matrix.
  // 中文：只是原CSR的有界索引运输及数值视图，不改写求解器矩阵，
  // 也不把反馈J伪装成V1完整闭包证书。
  return {layout.size,static_cast<uint64_t>(jacobian.size()),
      originalRowPointers.data(),originalColumnIndices.data(),jacobian.data(),
      originalVariableScale.data(),configuration.originalResidualScale.data()};
}
bool ReconstructedNonlinearSystem::estimateReducedChartCondition(
    const std::vector<uint64_t> &rows, const std::vector<uint64_t> &columns,
    SparseNonlinearSystem::ConditionEstimate &estimate) const {
  if (!jacobianAvailable || rows.size() != columns.size() ||
      rows.size() > layout.feedbackRows.size()) return false;
  chartRows.clear();
  chartColumns.clear();
  for (auto row : rows) {
    if (row >= layout.size || feedbackRowIndex[row] < 0) return false;
    chartRows.push_back(feedbackRowIndex[row]);
  }
  for (auto column : columns) {
    if (column >= layout.size || feedbackColumnIndex[column] < 0) return false;
    chartColumns.push_back(feedbackColumnIndex[column]);
  }
  // Physical chart coordinates retain their original nominal/row weights.
  // 中文：物理chart不采用局部数值反馈的参考平衡，保留原健康义务。
  auto view=feedbackHealthView();
  // The original physical view uses original nominal and residual weights,
  // independent of the numerical coordinate transformation above.
  // 中文：物理视图消费预付的原权重目录，不变更求解器的停止权重。
  view.variableScale=feedbackOriginalVariableScale.data();
  view.residualScale=feedbackOriginalResidualScale.data();
  return feedback->estimateScaledSubmatrixCondition(view,chartRows, chartColumns, estimate);
}
} // namespace marco::runtime::sundials::kinsol
#endif
