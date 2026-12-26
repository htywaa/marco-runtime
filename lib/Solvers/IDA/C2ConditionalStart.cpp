// 中文：只有在固定外部输入且已证依赖方向时才改进局部初猜，最终仍按原方程验收。
// English: Improve a local guess only with fixed exterior inputs and proven dependency direction. Acceptance still uses the original equations.
#include "ConstraintExecutionRuntime.h"
#include "FixedTimeExecution.h"
#include <algorithm>
#include <cmath>
#include <limits>

namespace marco::runtime::sundials::ida {

// At fixed external inputs, the certified rows have F_R=A(W)R-b(W).
// If the other rows do not read R, the already inspected full Jacobian is
// block triangular. Applying its factors to (b,0) supplies the R part of a
// starting value. Keep W bit-identical; the caller still performs ordinary
// reconstruction, health, native nonlinear, full-row and response checks.
// 固定外部输入，W行无R读边时借用现有因子。只取R作为初猜，W及外层
// 输入不改；没有第二个矩阵、匹配、非线性求解器或接受检查点。
int IDAInstance::prepareC2ConditionalStart(ConstraintComponentExecutionRuntime &group,
    const std::vector<double> &point,bool &applied) try {
  applied=false;
  auto &frame=*group.reconstruction;
  auto &view=frame.conditionalStart;
  const auto *proof=fixedTimeExecution->publication.get();
  const auto &layout=frame.layout;
  const uint64_t n=layout.size;
  // 中文：使用本组登记的代次及其视图和因子。普通组的作用域标记与协调器的零代次不同。
  // The private trial uses its registered C2 epoch. An ordinary group has
  // the ordinary-scope sentinel even when the coordinator's epoch is zero.
  // Its view and factor are owned by this prepared execution layout.
  if (!proof || !frame.registration || frame.trial.epoch!=layout.epoch ||
      layout.epoch!=frame.registration->descriptor.epoch || n!=point.size()) return -1;
  if (!view.proof) {
    const auto &familyColumns=proof->sourceVariables();
    const auto &familyRows=proof->sourceEquations();
    const __uint128_t families=__uint128_t(familyColumns.size())+familyRows.size();
    const __uint128_t work=(families+n+1)*(families+2)+layout.columnIndices.size();
    const __uint128_t bytes=families*sizeof(uint64_t)+__uint128_t(n)*
        (4*sizeof(uint64_t)+sizeof(double)+2*sizeof(uint8_t));
    if (work>UINT64_MAX || bytes>UINT64_MAX ||
        !chargeRequiredPreparation(uint64_t(work),uint64_t(bytes))) return -2;
    auto variables=familyColumns;
    auto equations=familyRows;
    std::sort(variables.begin(),variables.end());
    std::sort(equations.begin(),equations.end());
    std::vector<uint8_t> selected(n);
    std::vector<uint64_t> rows,columns;
    rows.reserve(n);columns.reserve(n);
    if (frame.localForPrivate.size()!=n || group.localScalarRows.size()!=n ||
        group.localScalarColumns.size()!=n) return -1;
    for (uint64_t i=0;i<n;++i) {
      const auto id=frame.localForPrivate[i];
      if (id>=n) return -1;
      const auto variable=group.localScalarColumns[id].first;
      if (std::binary_search(variables.begin(),variables.end(),variable)) {
        if (stateVariablesMapping.count(variable)) return -1;
        columns.push_back(i);
        selected[i]=1;
      }
      if (std::binary_search(equations.begin(),equations.end(),group.localScalarRows[i].first))
        rows.push_back(i);
    }
    bool eligible=!rows.empty() && rows.size()==columns.size() && rows.size()<n;
    auto retained=rows.begin();
    for (uint64_t row=0;eligible && row<n;++row) {
      if (retained!=rows.end() && *retained==row) {
        ++retained;
        continue;
      }
      for (auto k=layout.rowPointers[row];k<layout.rowPointers[row+1];++k)
        if (selected[layout.columnIndices[k]]) { eligible=false;break; }
    }
    if (eligible) {
      // A single RHS uses the existing factors and the original bounded
      // linear defect check. Count the directions, local layers and source
      // callbacks before using their scratch; no per-coordinate solver.
      // 按原反馈、条件层及稀疏行给单右端的原有界校正计费。
      const __uint128_t m=layout.feedbackColumns.size();
      __uint128_t linear=8*__uint128_t(layout.columnIndices.size())+8*__uint128_t(n)+(2*__uint128_t(n)+m)*m;
      for (const auto &block:frame.conditionBlocks) {
        const __uint128_t k=block.columns.size();
        linear+=k*(2*__uint128_t(n)+k);
      }
      const auto perStart=4*linear+rows.size()+4*__uint128_t(n);
      if (perStart>UINT64_MAX) return -2;
      view.workPerStart=uint64_t(perStart);
      view.rows=std::move(rows);
      view.columns=std::move(columns);
      view.rhs.assign(n,0.);
    }
    view.proof=proof;
  }
  if (view.proof!=proof) return -1;
  if (view.rows.empty()) return 0;
  if (!chargeRequiredPreparation(view.workPerStart) || view.attempts==UINT64_MAX) return -2;
  ++view.attempts;
  frame.warm=point;
  for (auto col:view.columns) frame.warm[col]=0.;
  std::fill(view.rhs.begin(),view.rhs.end(),0.);
  for (auto row:view.rows) {
    const auto &indices=group.localScalarRows[row].second;
    view.rhs[row]=-frame.rowValue(row,frame.trial.time,frame.warm.data(),indices.data());
    if (!std::isfinite(view.rhs[row])) return 1;
  }
  if (!frame.core->applyInspectedLinear(frame.trial,view.rhs,frame.response)) {
    auto why=frame.core->getFailure();
    using Failure=kinsol::ReconstructedNonlinearSystem::Failure;
    return why==Failure::NumericalFailure || why==Failure::DomainFailure?1:-1;
  }
  frame.warm=point;
  for (auto col:view.columns) frame.warm[col]=frame.response[col];
  applied=true;
  return 0;
} catch (const std::bad_alloc &) {
  return -2;
}
} // namespace marco::runtime::sundials::ida
