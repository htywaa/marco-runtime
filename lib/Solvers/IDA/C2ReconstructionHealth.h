// 中文：区分坐标图、反馈和辅助量的敏感性，只有适用的健康指标参与切基决策。
// English: Distinguish chart, feedback and auxiliary sensitivities. Only applicable health measures may drive a basis switch.
#ifndef MARCO_RUNTIME_IDA_C2RECONSTRUCTIONHEALTH_H
#define MARCO_RUNTIME_IDA_C2RECONSTRUCTIONHEALTH_H

#include "marco/Runtime/Solvers/IDA/Instance.h"
#include <cmath>
#include <optional>
#include <vector>

namespace marco::runtime::sundials::ida::reconstruction_health {

// Consume existing numerical facts; this policy does not build a chart,
// choose a basis, infer an owner or grant a factorization/commit receipt.
// The selected physical-state chart remains an obligation after its dependent
// coordinates move into private condition blocks. Scalar block condition
// numbers cannot see the coupling between derivative orders of that chart.
// 中文：这里只消费已有健康事实，不建图／选基／推导owner或授予发布资格。
// 依赖坐标移入私有层不取消物理状态图义务；逐阶标量条件数看不到跨阶耦合。
inline ConstraintConditionEstimate worst(
    const ConstraintReconstructionHealthCertificate &health,
    const std::vector<ConstraintConditionEstimate> &layers,
    bool hierarchical, bool hasChart) {
  auto result=health.feedback;
  auto include=[&](const ConstraintConditionEstimate &value) {
    if(value.rankDeficient || value.oneNormCondition>result.oneNormCondition)
      result=value;
  };
  if(hierarchical) {
    for(const auto &value:layers)include(value);
    if(hasChart)include(health.originalChart);
  } else if(hasChart)include(health.composedChart);
  return result;
}

inline ConstraintBasisHealthAction classify(
    const ConstraintReconstructionHealthCertificate &health,
    const std::vector<ConstraintConditionEstimate> &layers,
    bool hierarchical, bool failed, bool hasChart,
    std::optional<double> chartResponse=std::nullopt) {
  // This private assessment projects only the response obligation. The
  // original certificate still records the complete retained/auxiliary
  // responses. Legacy and chart-free closures keep their existing policy.
  // 中文：仅为本次分类建立响应视图，不改原证书／公开接口含义；
  // 层式物理图采用角色绑定的图响应，旧路线及无图闭包保留原政策。
  auto applicable=health;
  if(hierarchical && hasChart && health.responseAvailable) {
    if(!chartResponse || !std::isfinite(*chartResponse) || *chartResponse<0 ||
       !std::isfinite(health.originalResponseAmplification) ||
       !std::isfinite(health.feedbackResponseAmplification))
      return ConstraintBasisHealthAction::Unsafe;
    applicable.feedbackResponseAmplification=*chartResponse;
  }
  auto result=classifyConstraintReconstructionHealth(applicable,failed,hasChart && !hierarchical);
  auto include=[&](const ConstraintConditionEstimate &value) {
    if(!value.scaled || requiresDynamicStateSelection(value,failed))
      result=ConstraintBasisHealthAction::Unsafe;
    else if(result==ConstraintBasisHealthAction::Accept &&
            shouldRequestConstraintStateSetSwitch(value,failed))
      result=ConstraintBasisHealthAction::RequestSwitch;
  };
  if(hierarchical && hasChart)include(health.originalChart);
  for(const auto &value:layers)include(value);
  // Full auxiliary sensitivity remains diagnostic; it is deliberately NOT
  // substituted for the physical chart or actual feedback representation.
  // 中文：完整辅助量敏感性仍为诊断，不偷换物理图或实际反馈健康。
  return result;
}
} // namespace marco::runtime::sundials::ida::reconstruction_health
#endif
