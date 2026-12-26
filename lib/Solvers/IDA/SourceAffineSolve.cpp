// 中文：以源端给定的稀疏系数求解固定输入下的仿射块，恢复后再次核对试探身份和存储行。
// English: Solve the source-supplied sparse affine block at fixed inputs. Recheck trial identity and stored rows after recovery.
#include "SourceAffineSolve.h"
#include "StoredAffineRow.h"
#ifdef SUNDIALS_ENABLE
#include <algorithm>
#include <cmath>
#include <cfenv>
#include <cstring>
#include <limits>

namespace marco::runtime::sundials::ida {
std::unique_ptr<SourceAffineSolve> SourceAffineSolve::create(
    const Layout &layout, Source source, Charge charge, std::string &error) {
  error.clear();
  auto reject = [&](const char *text) -> std::unique_ptr<SourceAffineSolve> {
    error = text; return nullptr;
  };
  const auto n = layout.columns.size(), nnz = layout.columnIndices.size();
  if (!source || !charge || !n || n > layout.pointSize ||
      layout.rowPointers.size() != n + 1 || layout.rowPointers.front() != 0 ||
      layout.rowPointers.back() < 0 ||
      uint64_t(layout.rowPointers.back()) != nnz)
    return reject("invalid source-affine layout");
  // Precharge both validation and capacity before copying or allocating.
  // The original owner keeps the cumulative ledger; this object never resets it.
  // 中文：验证与容量在复制前计原owner账本，不按块重置预算。
  __uint128_t work = __uint128_t(n) * n + nnz + layout.definitions.size() + layout.independentEntries.size() + 1;
  __uint128_t bytes = sizeof(SourceAffineSolve) + 4096 +
      __uint128_t(layout.pointSize) * (2 * sizeof(double) + sizeof(uint8_t)) +
      __uint128_t(n) * (10 * sizeof(double) + 4 * sizeof(sunindextype)) +
      __uint128_t(nnz) * (2 * sizeof(double) + 4 * sizeof(sunindextype)) +
      __uint128_t(n) * (sizeof(Reconstruction::Definition) + 32);
  // The shared reconstruction factory charges the actual feedback/fill
  // capacity. Do not charge or allocate a second full-closure solver here.
  // 中文：反馈与fill由原重构工厂按真实布局计费，不另造全闭包求解器。
  const auto maximum = std::numeric_limits<uint64_t>::max();
  if (work > maximum || bytes > maximum || !charge(uint64_t(work), uint64_t(bytes)))
    return reject("resource_limit: source-affine preparation");
  for (size_t i = 0; i < n; ++i) {
    if (layout.columns[i] >= layout.pointSize ||
        std::find(layout.columns.begin(), layout.columns.begin() + i,
                  layout.columns[i]) != layout.columns.begin() + i ||
        layout.rowPointers[i] < 0 ||
        layout.rowPointers[i + 1] < layout.rowPointers[i] ||
        uint64_t(layout.rowPointers[i + 1]) > nnz)
      return reject("invalid source-affine coordinate binding");
    sunindextype previous = -1;
    for (auto j = layout.rowPointers[i]; j < layout.rowPointers[i + 1]; ++j) {
      auto column = layout.columnIndices[j];
      if (column <= previous || column < 0 || uint64_t(column) >= n)
        return reject("invalid source-affine CSR");
      previous = column;
    }
  }
  for(size_t i=0;i<layout.independentEntries.size();++i)
    if(layout.independentEntries[i]>=nnz ||
       (i && layout.independentEntries[i]<=layout.independentEntries[i-1]))
      return reject("invalid source-affine independence binding");
  try {
    auto result = std::unique_ptr<SourceAffineSolve>(
        new SourceAffineSolve(layout, std::move(source), std::move(charge)));
    if (!result->initializeKernel()) { error=result->error(); return nullptr; }
    return result;
  } catch (...) { return reject("resource_limit: source-affine allocation"); }
}

SourceAffineSolve::SourceAffineSolve(Layout layout, Source source, Charge charge)
    : layout(std::move(layout)), source(std::move(source)), charge(std::move(charge)) {
  const auto n = this->layout.columns.size(), nnz = this->layout.columnIndices.size();
  coefficients.resize(nnz); rhs.resize(n); solution.resize(n);
  entry.resize(this->layout.pointSize); accepted.resize(this->layout.pointSize);
  selected.resize(this->layout.pointSize,0);
  for(auto column:this->layout.columns) selected[column]=1;
}

bool SourceAffineSolve::initializeKernel() {
  const auto n=layout.columns.size();
  Reconstruction::Layout numeric;
  numeric.epoch=layout.epoch; numeric.size=n;
  numeric.rowPointers.push_back(0);
  auto independent=layout.independentEntries.begin();
  for(uint64_t row=0;row<n;++row) {
    for(auto k=layout.rowPointers[row];k<layout.rowPointers[row+1];++k) {
      if(independent!=layout.independentEntries.end() && *independent==uint64_t(k)) {
        ++independent;continue;
      }
      numericEntries.push_back(k);
      numeric.columnIndices.push_back(layout.columnIndices[k]);
    }
    numeric.rowPointers.push_back(numeric.columnIndices.size());
  }
  numeric.definitions=layout.definitions;
  std::vector<uint8_t> rows(n,0),columns(n,0);
  for (const auto &d:numeric.definitions) {
    if (d.row>=n || d.column>=n || rows[d.row] || columns[d.column]) {
      failure="invalid source-affine definition partition"; return false;
    }
    rows[d.row]=columns[d.column]=1;
  }
  for (uint64_t i=0;i<n;++i) {
    if (!rows[i]) numeric.feedbackRows.push_back(i);
    if (!columns[i]) numeric.feedbackColumns.push_back(i);
  }
  Reconstruction::Configuration config;
  config.solver={n,layout.columnIndices.size(),1,1,1,false,true};
  config.nominals.assign(n,1); config.originalResidualScale.assign(n,1);
  Reconstruction::Callbacks callbacks;
  callbacks.reconstruct=[this](double,double *values) {
    for (const auto &d:layout.definitions) {
      double value=rhs[d.row];
      for (auto k=layout.rowPointers[d.row];k<layout.rowPointers[d.row+1];++k)
        if (uint64_t(layout.columnIndices[k])!=d.column)
          value-=coefficients[k]*values[layout.columnIndices[k]];
      values[d.column]=value/d.diagonal;
      if (!std::isfinite(values[d.column])) return Reconstruction::Evaluation::DomainFailure;
    }
    return Reconstruction::Evaluation::Success;
  };
  callbacks.residual=[this,n](double,const double *values,double *f) {
        for (size_t row = 0; row < n; ++row) {
          double sum = 0;
          for (auto j = this->layout.rowPointers[row];
               j < this->layout.rowPointers[row + 1]; ++j)
            sum += coefficients[j] * values[this->layout.columnIndices[j]];
          f[row] = sum - rhs[row];
          if (!std::isfinite(f[row])) return Reconstruction::Evaluation::DomainFailure;
        }
        return Reconstruction::Evaluation::Success;
  };
  callbacks.jacobian=[this](double,const double *,double *out) {
    for(size_t i=0;i<numericEntries.size();++i) out[i]=coefficients[numericEntries[i]];
    return Reconstruction::Evaluation::Success;
  };
  Reconstruction::Failure why;
  kernel=Reconstruction::create(numeric,config,std::move(callbacks),charge,why);
  if (!kernel) failure="source-affine reconstruction layout: "+std::to_string(unsigned(why));
  return bool(kernel);
}

bool SourceAffineSolve::solve(const Trial &trial, N_Vector point) {
  if (active) { reentered=true; failure="reentrant source-affine trial"; return false; }
  valid = false;
  failure.clear();
  const double time=trial.time;
  if (!std::isfinite(time) || std::fegetround()!=FE_TONEAREST || trial.epoch!=layout.epoch ||
      !trial.generation || trial.generation<=currentTrial.generation || !point ||
      uint64_t(N_VGetLength(point)) != layout.pointSize) {
    failure = "invalid source-affine trial"; return false;
  }
  struct Guard { bool &active; Guard(bool &a):active(a){a=true;} ~Guard(){active=false;} } guard(active);
  currentTrial=trial;
  reentered=false;
  auto *values = N_VGetArrayPointer(point);
  std::copy(values, values + layout.pointSize, entry.begin());
  auto reject = [&](const char *text) {
    std::copy(entry.begin(), entry.end(), values);
    failure = text; return false;
  };
  const uint64_t n = layout.columns.size(), nnz = coefficients.size();
  const uint64_t m=kernel->getLayout().feedbackColumns.size();
  __uint128_t work = __uint128_t(m) * m * m + __uint128_t(m+4)*nnz + layout.sourceWork +
                    4*(12*__uint128_t(nnz)+__uint128_t(m)*m+6*__uint128_t(n)) +
                    4 * __uint128_t(layout.pointSize) + 1;
  if (work > std::numeric_limits<uint64_t>::max() || !charge(uint64_t(work), 0))
    return reject("resource_limit: source-affine trial");
  try {
    // A partially filled callback must not reuse coefficients from a previous
    // trial or acquire zeros from value-initialized storage.
    // 中文：缺写的源载荷不得借用前次值或默认零。
    std::fill(coefficients.begin(),coefficients.end(),std::numeric_limits<double>::quiet_NaN());
    std::fill(rhs.begin(),rhs.end(),std::numeric_limits<double>::quiet_NaN());
    if (!std::all_of(entry.begin(),entry.end(),[](double x){return std::isfinite(x);}) ||
        source(time, values, coefficients.data(), rhs.data()) != 0 || reentered ||
        !std::all_of(coefficients.begin(),coefficients.end(),[](double x){return std::isfinite(x);}) ||
        !std::all_of(rhs.begin(),rhs.end(),[](double x){return std::isfinite(x);}))
      return reject("source-affine callback or nonfinite data");
    if (std::memcmp(values, entry.data(), layout.pointSize * sizeof(double)))
      return reject("source-affine callback changed fixed inputs");
    for(auto k:layout.independentEntries)
      if(coefficients[k]!=0)
        return reject("source-affine original Jacobian contradicts fixed-role dependency proof");
    for (uint64_t i=0;i<n;++i) solution[i]=entry[layout.columns[i]];
    Reconstruction::Trial numericTrial{trial.epoch,trial.generation,trial.side,time};
    // One factorization; use the SAME existing bounded defect-correction loop
    // as complete Schur responses, with this consumer's stored-A/b predicate.
    // No additional F/J, NLS, source precision or correction count is introduced.
    // 中文：统一原校正循环及次数，提前计费；源求值和发布门不变。
    auto acceptedStoredBlock=[&](const std::vector<double> &candidate) {
      std::copy(candidate.begin(),candidate.end(),solution.begin());
      return checkStoredSolution();
    };
    if (!kernel->begin(numericTrial,solution) || !kernel->inspect(numericTrial) ||
        !kernel->applyInspectedLinear(numericTrial,rhs,solution,acceptedStoredBlock)) {
      std::copy(entry.begin(),entry.end(),values);
      if(failure.empty()) failure="source-affine factorization or checked direct solve failed";
      return false;
    }
    failure.clear();
    accepted=entry;
    for (uint64_t i=0;i<n;++i) {
      if (!std::isfinite(solution[i])) return reject("nonfinite source-affine solution");
      accepted[layout.columns[i]]=solution[i];
    }
    std::copy(accepted.begin(),accepted.end(),values);
    valid=true;
    return true;
  } catch (...) { return reject("source-affine callback exception"); }
}

bool SourceAffineSolve::checkStoredSolution() {
  backwardErrorBound=0;
  // Only the current solution vector belongs to A x = b.
  // 本轮候选与恢复后各自取范数，不从更大的物理点借用尺度。
  StoredAffineScale scale;
  for (size_t j=0;j<solution.size();++j)
    if (!scale.include(solution[j],rhs[j])) {
      failure="nonfinite source-affine block scale";
      return false;
    }
  for(uint64_t row=0;row<layout.columns.size();++row) {
    const auto first=layout.rowPointers[row];
    auto entry=[&](uint64_t i) {
      const auto j=first+i;
      return std::make_pair(coefficients[j],solution[layout.columnIndices[j]]);
    };
    if(const auto *reason=checkStoredAffineRow(rhs[row],layout.rowPointers[row+1]-first,
                                               entry,scale,backwardErrorBound)) {
      failure=reason;return false;
    }
  }
  return true;
}

bool SourceAffineSolve::matchesTrial(const Trial &trial) const {
  return trial.epoch==currentTrial.epoch && trial.generation==currentTrial.generation &&
      trial.side==currentTrial.side &&
      std::memcmp(&trial.time,&currentTrial.time,sizeof(double))==0;
}

bool SourceAffineSolve::validateRecovered(const Trial &trial,N_Vector point) {
  auto reject=[&](const char *message){valid=false;failure=message;return false;};
  if(!valid || active || !matchesTrial(trial) || std::fegetround()!=FE_TONEAREST ||
      !point || uint64_t(N_VGetLength(point))!=layout.pointSize)
    return reject("invalid source-affine recovery binding");
  valid=false;
  failure.clear();
  struct Guard { bool &active; Guard(bool &a):active(a){a=true;} ~Guard(){active=false;} } guard(active);
  __uint128_t work=__uint128_t(layout.pointSize)*2+3*__uint128_t(layout.columns.size())+
      __uint128_t(coefficients.size())*8+1;
  if(work>std::numeric_limits<uint64_t>::max() || !charge(uint64_t(work),0))
    return reject("resource_limit: source-affine recovery validation");
  auto *values=N_VGetArrayPointer(point);
  for(uint64_t i=0;i<layout.pointSize;++i) {
    if(!std::isfinite(values[i])) return reject("nonfinite source-affine recovered value");
    if(!selected[i] && std::memcmp(values+i,accepted.data()+i,sizeof(double)))
      return reject("source-affine recovery changed fixed inputs");
  }
  for(size_t i=0;i<layout.columns.size();++i) solution[i]=values[layout.columns[i]];
  if(!checkStoredSolution()) {valid=false;return false;}
  std::copy(values,values+layout.pointSize,accepted.begin());
  valid=true;
  return true;
}

bool SourceAffineSolve::isCurrent(const Trial &trial, N_Vector point) const {
  return valid && !active && std::fegetround()==FE_TONEAREST && point &&
      uint64_t(N_VGetLength(point))==layout.pointSize &&
      matchesTrial(trial) &&
      std::memcmp(N_VGetArrayPointer(point),accepted.data(),layout.pointSize*sizeof(double))==0;
}
} // namespace marco::runtime::sundials::ida
#endif
