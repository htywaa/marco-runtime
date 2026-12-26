// 中文：按反馈算子的块三角结构推导参考尺度；替换尺度前仍须检查完整算子的秩和条件数。
// English: Derive reference scales from the block triangular feedback operator. Check rank and conditioning of the full operator before adopting them.
#ifdef SUNDIALS_ENABLE
#include "FeedbackBlockAnchor.h"
#include <btf.h>
#include <klu.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <new>
#include <numeric>

namespace marco::runtime::sundials::kinsol {
namespace {
using Result = FeedbackBlockAnchor::Result;
using Charge = ReconstructedNonlinearSystem::Charge;

bool reserve(const Charge &charge, uint64_t count, uint64_t work, uint64_t bytes) {
  const auto limit = std::numeric_limits<uint64_t>::max();
  return (!count || (work <= limit/count && bytes <= limit/count)) &&
         charge(count*work, count*bytes);
}

bool usable(double x) {
  return x > 0 && std::isfinite(x) && std::isfinite(1/x);
}

// 中文：仅对已被拒绝的数值坐标提出一次调整，保留块间入边，每次只持有一个逆列；最终仍核验完整物理坐标系。
// This is a one-time proposal for an already rejected numerical coordinate
// system. It uses the existing BTF order, including incoming block edges.
// Only one inverse column is held at a time. The caller subsequently checks
// the complete physical chart and the full feedback operator in the new units.
struct AnchorFactor {
  klu_l_common common{};
  klu_l_symbolic *symbolic = nullptr;
  klu_l_numeric *numeric = nullptr;

  ~AnchorFactor() {
    if (numeric) klu_l_free_numeric(&numeric, &common);
    if (symbolic) klu_l_free_symbolic(&symbolic, &common);
  }

  Result failure() const {
    switch (common.status) {
    case KLU_OUT_OF_MEMORY: return Result::Allocation;
    case KLU_TOO_LARGE: return Result::Budget;
    case KLU_SINGULAR: return Result::Unchanged;
    default: return Result::Invalid;
    }
  }
};

Result wideBlockUnits(int64_t first, int64_t end,
    const std::vector<int64_t> &starts, const std::vector<int64_t> &rows,
    const std::vector<double> &h, const std::vector<int64_t> &p,
    const std::vector<int64_t> &q, const std::vector<int64_t> &rowPosition,
    const std::vector<long double> &magnitude, std::vector<long double> &units) {
  const int64_t width=end-first;
  std::vector<int64_t> localStarts(width+1), localRows;
  std::vector<double> entries, solution(width);
  std::vector<long double> weights(width);
  for (int64_t k=0;k<width;++k) {
    const auto column=q[first+k];
    weights[k]=magnitude[column];
    for (auto z=starts[column];z<starts[column+1];++z) {
      const auto row=rows[z], position=rowPosition[row];
      if (position<first) {
        weights[k]+=std::abs(h[z])*units[row];
      } else if (position>=end) {
        return Result::Invalid;
      } else if (h[z]!=0) {
        localRows.push_back(position-first);
        entries.push_back(h[z]);
      }
    }
    localStarts[k+1]=static_cast<int64_t>(entries.size());
    if (!std::isfinite(weights[k])) return Result::Numerical;
  }
  if (entries.empty()) return Result::Unchanged;

  AnchorFactor factor;
  if (!klu_l_defaults(&factor.common)) return Result::Invalid;
  factor.common.tol=1.0;
  factor.common.halt_if_singular=1;
  factor.symbolic=klu_l_analyze(width,localStarts.data(),localRows.data(),&factor.common);
  if (!factor.symbolic) return factor.failure();
  factor.numeric=klu_l_factor(localStarts.data(),localRows.data(),entries.data(),
                              factor.symbolic,&factor.common);
  if (!factor.numeric) return factor.failure();

  // 中文：对角块逆矩阵每列的加权绝对值和给出对应物理行的尺度。
  // For diagonal block B and weights g, compute |B^{-T}| g. The physical
  // row i carries the weighted absolute sum of column i of B^{-1}.
  for (int64_t i=0;i<width;++i) {
    std::fill(solution.begin(),solution.end(),0.0);
    solution[i]=1.0;
    if (!klu_l_solve(factor.symbolic,factor.numeric,width,1,solution.data(),&factor.common))
      return factor.failure();
    long double unit=0;
    for (int64_t j=0;j<width;++j) unit+=weights[j]*std::abs(solution[j]);
    if (!(unit>0) || !std::isfinite(unit)) return Result::Numerical;
    units[p[first+i]]=unit;
  }
  return Result::Applied;
}

Result derive(const std::vector<sunindextype> &rp, const std::vector<sunindextype> &col,
              const std::vector<double> &a, std::vector<double> &rowScale,
              std::vector<double> &colScale, const Charge &charge) {
  const uint64_t n = rowScale.size(), nz = a.size();
  if (n < 2) return Result::Unchanged;
  if (n>static_cast<uint64_t>(std::numeric_limits<int64_t>::max()/5) ||
      nz>static_cast<uint64_t>(std::numeric_limits<sunindextype>::max()))
    return Result::Budget;
  if (!reserve(charge,n,nz,20*sizeof(int64_t)+10*sizeof(double)+3*sizeof(long double)) ||
      !reserve(charge,nz,8,2*sizeof(int64_t)+sizeof(double)))
    return Result::Budget;
  if (rp.size()!=n+1 || col.size()!=nz || colScale.size()!=n ||
      rp.front()!=0 || rp.back()!=static_cast<sunindextype>(nz) ||
      !std::is_sorted(rp.begin(),rp.end()))
    return Result::Invalid;

  // 中文：转置时保留原 CSR 中已存储的零项，不为每个数组元素单独建图。
  // Transpose the already certified CSR pattern, including stored zeros.
  // No graph or work object is allocated per element of a Modelica array.
  std::vector<int64_t> cp(n+1), ri(nz), p(n), q(n), block(n+1), btfWork(5*n);
  for (auto j : col) {
    if (j<0 || static_cast<uint64_t>(j)>=n) return Result::Invalid;
    ++cp[j+1];
  }
  std::partial_sum(cp.begin(),cp.end(),cp.begin());
  auto cursor=cp;
  std::vector<double> h(nz);
  std::vector<long double> magnitude(n), rowUnits(n);
  for (uint64_t i=0;i<n;++i) {
    for (auto k=rp[i];k<rp[i+1];++k) {
      const auto j=col[k];
      const auto at=cursor[j]++;
      ri[at]=i;
      h[at]=rowScale[i]*a[k]/colScale[j];
      if (!std::isfinite(h[at]) || (h[at]==0 && a[k]!=0))
        return Result::Numerical;
      magnitude[j]+=std::abs(h[at]);
    }
  }
  double inspected=0;
  int64_t matched=0;
  const auto blocks=btf_l_order(n,cp.data(),ri.data(),static_cast<double>(n),
      &inspected,p.data(),q.data(),block.data(),&matched,btfWork.data());
  if (inspected<0) return Result::Budget;
  if (matched!=static_cast<int64_t>(n) || blocks<=1) return Result::Unchanged;
  if (blocks>static_cast<int64_t>(n) || block[0]!=0 ||
      block[blocks]!=static_cast<int64_t>(n)) return Result::Invalid;
  std::vector<int64_t> rowPosition(n,-1);
  std::vector<bool> seenColumn(n,false);
  for (uint64_t i=0;i<n;++i) {
    if (p[i]<0 || q[i]<0 || static_cast<uint64_t>(p[i])>=n ||
        static_cast<uint64_t>(q[i])>=n || rowPosition[p[i]]!=-1 || seenColumn[q[i]])
      return Result::Invalid;
    rowPosition[p[i]]=i;
    seenColumn[q[i]]=true;
  }
  uint64_t largest=0, wideWork=0;
  constexpr uint64_t wideWorkLimit=1000000000;
  constexpr uint64_t wideStorageLimit=64*1024*1024;
  for (int64_t b=0;b<blocks;++b) {
    const auto size=block[b+1]-block[b];
    if (size<=0) return Result::Invalid;
    const auto width=static_cast<uint64_t>(size);
    if (width>smallInverseColumnLimit) {
      // 中文：创建稀疏因子前预留最坏稠密填充额度，超出可选预算则保留原健康判定。
      // Reserve for dense fill before creating any sparse factor. A problem
      // outside this optional scope keeps the original health decision.
      if (width>wideStorageLimit/96/width) return Result::Unchanged;
      const auto cells=width*width;
      if (width>(wideWorkLimit-wideWork)/(8*cells)) return Result::Unchanged;
      wideWork+=8*cells*width;
      if (!reserve(charge,cells,8*width,96)) return Result::Budget;
    } else {
      largest=std::max(largest,width);
      if (!reserve(charge,width,8*width*width,0)) return Result::Budget;
    }
  }
  if (!reserve(charge,largest*largest,1,5*sizeof(double)) ||
      !reserve(charge,largest,1,4*sizeof(long double))) return Result::Budget;

  // 中文：以转置块回代传播入边带来的尺度界；小块共用临时空间，不可约宽块沿用原策略。
  // For H=Dr*A/Dc and c0=|H|^T*1, transpose block substitution bounds
  // |H^-T|*c0. Incoming edges are all retained. A single scratch buffer
  // serves every small block. Irreducible wide cores keep the original rule.
  SmallInverseWorkspace scratch;
  std::vector<double> diagonal;
  std::vector<long double> rhs;
  diagonal.reserve(largest*largest);
  rhs.reserve(largest);
  scratch.lu.reserve(largest*largest);
  scratch.inverse.reserve(largest*largest);
  scratch.rhs.reserve(largest);
  scratch.forward.reserve(largest);
  scratch.permutation.reserve(largest);
  for (int64_t b=0;b<blocks;++b) {
    const int64_t first=block[b], end=block[b+1], size=end-first;
    if (static_cast<uint64_t>(size)>smallInverseColumnLimit) {
      const auto result=wideBlockUnits(first,end,cp,ri,h,p,q,rowPosition,magnitude,rowUnits);
      if (result!=Result::Applied) return result;
      continue;
    }
    diagonal.assign(size*size,0);
    rhs.resize(size);
    double maximum=0;
    for (int64_t k=0;k<size;++k) {
      const int64_t j=q[first+k];
      rhs[k]=magnitude[j];
      for (auto z=cp[j];z<cp[j+1];++z) {
        const auto i=ri[z], pos=rowPosition[i];
        if (pos<first)
          rhs[k]+=std::abs(h[z])*rowUnits[i];
        else if (pos<end) {
          diagonal[k*size+pos-first]=h[z];
          maximum=std::max(maximum,std::abs(h[z]));
        } else return Result::Invalid;
      }
    }
    if (!maximum) return Result::Unchanged;
    for (double &v : diagonal) v/=maximum;
    if (!smallBlockInverse(diagonal,size,scratch)) return Result::Unchanged;
    for (int64_t i=0;i<size;++i) {
      long double u=0;
      for (int64_t j=0;j<size;++j)
        u+=std::abs(scratch.inverse[i*size+j])*rhs[j];
      rowUnits[p[first+i]]=u/maximum;
    }
  }
  for (uint64_t j=0;j<n;++j) {
    long double v=0;
    for (auto z=cp[j];z<cp[j+1];++z) v+=std::abs(h[z])*rowUnits[ri[z]];
    colScale[j]=static_cast<double>(colScale[j]*v);
    if (!usable(colScale[j])) return Result::Numerical;
  }
  for (uint64_t i=0;i<n;++i) {
    rowScale[i]=static_cast<double>(rowScale[i]*rowUnits[i]);
    if (!usable(rowScale[i])) return Result::Numerical;
  }
  return Result::Applied;
}
} // namespace

FeedbackBlockAnchor::Result FeedbackBlockAnchor::prepare(
    ReconstructedNonlinearSystem &core, const ReconstructedNonlinearSystem::Trial &trial,
    const ReconstructedNonlinearSystem::Charge &charge,
    const std::function<bool(const Estimate &)> &admit, Estimate &actual) try {
  if (!core.matches(trial) || !core.jacobianAvailable || !core.feedback ||
      !core.feedbackHealthScalingConfigured || !core.anchorScalingConfigured ||
      core.qualified || core.factorized) return Result::Invalid;
  const uint64_t n=core.feedbackIndices.size();
  if (!reserve(charge,n,12,8*sizeof(double))) return Result::Budget;
  auto r=core.feedbackHealthResidualScale, c=core.feedbackHealthVariableScale;
  const auto decision=derive(core.feedbackPatternRows,core.feedbackPatternColumns,
                             core.rawFeedbackJacobian,r,c,charge);
  if (decision!=Result::Applied) return decision;

  // 中文：校验候选与实际算子时累计计入可能的 LU 填充；整体验收门限及坐标系由调用者决定。
  // Same full-operator rank and condition check before touching private
  // numerical state. The caller owns the acceptance threshold and chart.
  // Upper bound for inspecting the proposed and installed full sparse
  // operators, including possible LU fill; no per-block budget reset.
  const auto limit=std::numeric_limits<uint64_t>::max();
  if (n>limit/(4*sizeof(double)) || (n && n>limit/(4*n)))
    return Result::Budget;
  auto view=core.feedbackHealthView();
  view.residualScale=r.data();
  auto certify=[&](const std::vector<double> &columns) {
    if (!reserve(charge,n,2*n*n,2*n*sizeof(double))) return Result::Budget;
    view.variableScale=columns.data();
    Estimate proposed;
    if (!core.feedback->estimateScaledSubmatrixCondition(view,core.feedbackIndices,
            core.feedbackIndices,proposed)) return Result::Numerical;
    return admit(proposed)?Result::Applied:Result::Unchanged;
  };
  // Newton and recovery see the same physical unknown. Scaling by an exact
  // radix power introduces no second rounding when the feedback vector is
  // encoded and decoded. A multiplier >= 1 preserves subnormal inputs;
  // for an expanding anchor round down, preserving its overflow domain.
  // 中文：二进制幂只移动指数；无需放大时选1，避免丢失次正规物理量。
  // 准入仍检查整算子；若该坐标未通过，重验原有参考坐标。
  if (!reserve(charge,n,3,sizeof(double))) return Result::Budget;
  std::vector<double> binary(n);
  bool representable=true;
  for (uint64_t i=0;i<n;++i) {
    binary[i]=c[i]>1?std::ldexp(1.,std::ilogb(c[i])):1.;
    const double u=core.values[core.layout.feedbackColumns[i]];
    const double encoded=u*binary[i];
    representable &= std::isfinite(encoded) && encoded/binary[i]==u &&
                     usable((1/core.feedbackNominals[i])/binary[i]);
  }
  Result admitted=Result::Unchanged;
  if (representable && binary!=c) {
    admitted=certify(binary);
    if (admitted==Result::Applied) c.swap(binary);
  }
  if (admitted==Result::Unchanged) admitted=certify(c);
  if (admitted!=Result::Applied) return admitted;
  if (!reserve(charge,n,2*n*n,2*n*sizeof(double))) return Result::Budget;
  std::vector<double> encoded(n),oldEncoded(n),ws(n),wr(n);
  auto *x=N_VGetArrayPointer(core.feedback->getVariablesVector());
  for (uint64_t i=0;i<n;++i) {
    oldEncoded[i]=x[i];
    encoded[i]=core.values[core.layout.feedbackColumns[i]]*c[i];
    ws[i]=(1/core.feedbackNominals[i])/c[i];wr[i]=core.feedbackOriginalResidualScale[i]/r[i];
    if (!std::isfinite(encoded[i]) || !usable(ws[i]) || !usable(wr[i])) return Result::Numerical;
  }
  if (!core.feedback->setScaling(ws,wr)) return Result::Numerical;
  core.feedbackHealthResidualScale.swap(r);core.feedbackHealthVariableScale.swap(c);
  std::copy(encoded.begin(),encoded.end(),x);
  Result rejected=Result::Numerical;
  try {
    if (core.inspectImpl(trial,false) && core.estimateFeedbackCondition(actual) && admit(actual))
      return Result::Applied;
  } catch (const std::bad_alloc &) {
    rejected=Result::Allocation;
  } catch (...) {
    rejected=Result::Invalid;
  }

  // 中文：失败时不得发表部分换算的坐标，由所有者按原事务恢复模型状态。
  // Failed preparation cannot publish a partially transported coordinate
  // system. The owner's existing transaction restores all model state.
  core.feedbackHealthResidualScale.swap(r);core.feedbackHealthVariableScale.swap(c);
  std::copy(oldEncoded.begin(),oldEncoded.end(),x);
  for (uint64_t i=0;i<n;++i) {
    ws[i]=(1/core.feedbackNominals[i])/core.feedbackHealthVariableScale[i];
    wr[i]=core.feedbackOriginalResidualScale[i]/core.feedbackHealthResidualScale[i];
  }
  core.invalidate();
  if (!core.feedback->setScaling(ws,wr)) return Result::Invalid;
  return rejected;
} catch (const std::bad_alloc &) {
  return Result::Allocation;
} catch (...) {
  return Result::Invalid;
}
} // namespace marco::runtime::sundials::kinsol
#endif
