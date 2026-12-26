#include "marco/Runtime/Solvers/IDA/Instance.h"
#include "../lib/Solvers/IDA/C2ReconstructionHealth.h"
#include "../lib/Solvers/IDA/SchurProjection.h"
#include "gtest/gtest.h"
#include <cmath>
#include <limits>

using namespace marco::runtime::sundials::ida;

TEST(IDAConstraintConditionTest, ResponseProjectionBorrowsOneDirectionAndRebindsComponents) {
  struct Group {
    size_t localScalars=2;
    std::map<int,std::vector<int>> componentOuterCouplingColumns{{1,{1,2}},{3,{2,4}},{8,{7}}};
    std::map<int,std::vector<double>> totalResponses{{1,{5,6}},{2,{9,8}},{4,{3,2}}};
  } g;
  SchurProjection<int> projection;
  auto flat=[](int key){return 10-key;};
  std::set<uint64_t> columns{1};
  ASSERT_TRUE(projection.bind(g,columns,flat));
  ASSERT_EQ(projection.slots.size(),2u);
  EXPECT_EQ(projection.slots[0].column,9);
  EXPECT_EQ(projection.slots[1].response,&g.totalResponses[2]);
  columns={1};
  ASSERT_TRUE(projection.bind(g,columns,flat));
  columns={3,1};
  ASSERT_TRUE(projection.bind(g,columns,flat));
  ASSERT_EQ(projection.slots.size(),3u);
  EXPECT_EQ(projection.slots[2].column,6);
  columns={8};
  EXPECT_FALSE(projection.bind(g,columns,flat));
  columns={3,1};
  ASSERT_TRUE(projection.bind(g,columns,flat));
  EXPECT_EQ(projection.slots.size(),3u);
  SchurProjection<int> next;
  g.totalResponses[4].clear();
  columns={3};
  EXPECT_FALSE(next.bind(g,columns,flat));
  columns={11};
  EXPECT_FALSE(next.bind(g,columns,flat));
}

TEST(IDAConstraintConditionTest, BlockResponseKeepsPermutationAndChecksOriginalRows) {
  struct Frame {
    struct {
      std::vector<unsigned> rowPointers{0,1,3,5};
      std::vector<unsigned> columnIndices{2,0,1,0,1};
    } layout;
    std::vector<unsigned> localForPrivate{2,0,1};
  } frame;
  // Isolated first row and a pivoted 2x2 block. Row zero of the latter
  // has a structural zero, so numeric pruning would change the support.
  std::vector<double> a{4,0,2,1,3}, rhs{0,4,0};
  ActiveBlockResponses p;
  ASSERT_TRUE(p.factor.build(3,frame.layout.rowPointers,frame.layout.columnIndices,a));
  ActiveBlockResponses::Column col;
  auto emit=[&](unsigned j,double x){col.entries.emplace_back(j,x);};
  const std::vector<unsigned> support{1,2};
  ASSERT_TRUE(p.factor.scatter(frame,a,support,rhs,emit,1.e-12));
  ASSERT_EQ(col.entries.size(),2u);
  EXPECT_EQ(col.at(0),2);
  EXPECT_EQ(col.at(1),0);
  EXPECT_EQ(col.at(2),-6);
  // Never accept a response evaluated against changed original rows.
  a[2]=1;
  EXPECT_FALSE(p.factor.scatter(frame,a,support,rhs,emit,1.e-12));
  a[0]=0;
  EXPECT_FALSE(p.factor.build(3,frame.layout.rowPointers,frame.layout.columnIndices,a));
}

TEST(IDAConstraintConditionTest, BlockProjectionRequiresBoundExternalKey) {
  struct Group {
    size_t localScalars=3;
    std::vector<int> outerCouplingColumns{2,5};
    std::map<int,std::vector<int>> componentOuterCouplingColumns{{1,{2}},{2,{4}}};
    std::map<int,std::vector<double>> totalResponses;
  } g;
  ActiveBlockResponses p;
  p.columns.resize(2);
  p.columns[0].entries={{2,9}};
  SchurProjection<int> projection;
  std::set<uint64_t> ids{1};
  auto flat=[](int key){return key;};
  ASSERT_TRUE(projection.bind(g,ids,flat,&p));
  ASSERT_EQ(projection.slots.size(),1u);
  EXPECT_EQ(projection.slots[0].block->at(2),9);
  ids={2};
  EXPECT_FALSE(projection.bind(g,ids,flat,&p));
}

TEST(IDAConstraintConditionTest, HierarchicalCoordinatesKeepPhysicalChartObligation) {
  ConstraintReconstructionHealthCertificate health;
  health.feedback.oneNormCondition=1;
  health.originalChart.oneNormCondition=1e4;
  health.originalChart.scaled=true;
  ConstraintConditionEstimate scalarLayer;
  scalarLayer.oneNormCondition=1;
  scalarLayer.scaled=true;
  std::vector<ConstraintConditionEstimate> layers(3,scalarLayer);
  EXPECT_EQ(reconstruction_health::classify(health,layers,true,false,true),
            ConstraintBasisHealthAction::RequestSwitch);
  EXPECT_DOUBLE_EQ(reconstruction_health::worst(health,layers,true,true).oneNormCondition,1e4);
  health.originalChart.oneNormCondition=1e8;
  EXPECT_EQ(reconstruction_health::classify(health,layers,true,false,true),
            ConstraintBasisHealthAction::Unsafe);
}

TEST(IDAConstraintConditionTest, RawAuxiliarySensitivityIsNotThePhysicalChart) {
  ConstraintReconstructionHealthCertificate health;
  health.feedback.oneNormCondition=2;
  health.originalChart.oneNormCondition=3;
  health.originalChart.scaled=true;
  health.originalSensitivity.oneNormCondition=1e20;
  health.originalSensitivityAvailable=true;
  EXPECT_EQ(reconstruction_health::classify(health,{},true,false,true),
            ConstraintBasisHealthAction::Accept);
  health.originalChart.oneNormCondition=1e20;
  EXPECT_EQ(reconstruction_health::classify(health,{},true,false,false),
            ConstraintBasisHealthAction::Accept);
}

TEST(IDAConstraintConditionTest, HierarchicalChartRequiresAValidScaledFact) {
  ConstraintReconstructionHealthCertificate health;
  health.feedback.oneNormCondition=1;
  health.originalChart.oneNormCondition=1;
  health.originalChart.scaled=false;
  EXPECT_EQ(reconstruction_health::classify(health,{},true,false,true),
            ConstraintBasisHealthAction::Unsafe);
  health.originalChart.scaled=true;
  ConstraintConditionEstimate layer;
  layer.scaled=true;layer.rankDeficient=true;
  EXPECT_EQ(reconstruction_health::classify(health,{layer},true,false,true),
            ConstraintBasisHealthAction::Unsafe);
}

TEST(IDAConstraintConditionTest, NonHierarchicalComposedChartPolicyIsPreserved) {
  ConstraintReconstructionHealthCertificate health;
  health.feedback.oneNormCondition=2;
  health.composedChart.oneNormCondition=3;
  health.originalChart.oneNormCondition=1e20;
  EXPECT_EQ(reconstruction_health::classify(health,{},false,false,true),
            ConstraintBasisHealthAction::Accept);
  health.composedChart.oneNormCondition=1e4;
  EXPECT_EQ(reconstruction_health::classify(health,{},false,false,true),
            ConstraintBasisHealthAction::RequestSwitch);
}

TEST(IDAConstraintConditionTest, PhysicalResponseDoesNotUseAuxiliaryMagnitude) {
  ConstraintReconstructionHealthCertificate health;
  health.feedback.oneNormCondition=2;
  health.feedback.scaled=true;
  health.originalChart.oneNormCondition=3;
  health.originalChart.scaled=true;
  health.responseAvailable=true;
  health.feedbackResponseAmplification=1e20;
  health.originalResponseAmplification=1e30;
  EXPECT_EQ(reconstruction_health::classify(health,{},true,false,true,425.),
            ConstraintBasisHealthAction::Accept);
  EXPECT_EQ(reconstruction_health::classify(health,{},true,false,true,1e4),
            ConstraintBasisHealthAction::RequestSwitch);
  EXPECT_EQ(reconstruction_health::classify(health,{},true,false,true,1e8),
            ConstraintBasisHealthAction::Unsafe);
  // The assessment cannot rewrite the raw facts or cancel feedback/layer
  // obligations just because the physical chart has a small response.
  // 中文：分类视图不篡改原响应，也不因图响应小就放过反馈或层的秩／条件。
  EXPECT_DOUBLE_EQ(health.feedbackResponseAmplification,1e20);
  EXPECT_DOUBLE_EQ(health.originalResponseAmplification,1e30);
  health.feedback.oneNormCondition=1e8;
  EXPECT_EQ(reconstruction_health::classify(health,{},true,false,true,0.),
            ConstraintBasisHealthAction::Unsafe);
  health.feedback.oneNormCondition=2;
  ConstraintConditionEstimate layer;
  layer.oneNormCondition=1;
  layer.scaled=true;
  layer.rankDeficient=true;
  EXPECT_EQ(reconstruction_health::classify(health,{layer},true,false,true,0.),
            ConstraintBasisHealthAction::Unsafe);
}

TEST(IDAConstraintConditionTest, PhysicalResponseRequiresCurrentFiniteFact) {
  ConstraintReconstructionHealthCertificate health;
  health.feedback.oneNormCondition=2;
  health.originalChart.oneNormCondition=3;
  health.originalChart.scaled=true;
  EXPECT_EQ(reconstruction_health::classify(health,{},true,false,true),
            ConstraintBasisHealthAction::Accept); // Pre-response inspection.
  health.responseAvailable=true;
  EXPECT_EQ(reconstruction_health::classify(health,{},true,false,true),
            ConstraintBasisHealthAction::Unsafe);
  for(double value:{-1.,std::numeric_limits<double>::quiet_NaN(),
                    std::numeric_limits<double>::infinity()})
    EXPECT_EQ(reconstruction_health::classify(health,{},true,false,true,value),
              ConstraintBasisHealthAction::Unsafe);
  EXPECT_EQ(reconstruction_health::classify(health,{},true,false,true,0.),
            ConstraintBasisHealthAction::Accept);
  health.originalResponseAmplification=std::numeric_limits<double>::infinity();
  EXPECT_EQ(reconstruction_health::classify(health,{},true,false,true,0.),
            ConstraintBasisHealthAction::Unsafe);
  health.originalResponseAmplification=0;
  health.feedbackResponseAmplification=std::numeric_limits<double>::infinity();
  EXPECT_EQ(reconstruction_health::classify(health,{},true,false,true,0.),
            ConstraintBasisHealthAction::Unsafe);
}

TEST(IDAConstraintConditionTest, AuxiliaryAndLegacyResponsePoliciesAreUnchanged) {
  ConstraintReconstructionHealthCertificate health;
  health.feedback.oneNormCondition=2;
  health.originalChart.oneNormCondition=3;
  health.originalChart.scaled=true;
  health.composedChart.oneNormCondition=3;
  health.responseAvailable=true;
  health.feedbackResponseAmplification=1e20;
  EXPECT_EQ(reconstruction_health::classify(health,{},true,false,false,0.),
            ConstraintBasisHealthAction::Unsafe);
  EXPECT_EQ(reconstruction_health::classify(health,{},false,false,true,0.),
            ConstraintBasisHealthAction::Unsafe);
  health.feedbackResponseAmplification=1;
  EXPECT_EQ(reconstruction_health::classify(health,{},true,false,false),
            ConstraintBasisHealthAction::Accept);
  EXPECT_EQ(reconstruction_health::classify(health,{},false,false,true),
            ConstraintBasisHealthAction::Accept);
}

// 中文：覆盖局部 chart condition 的秩阈值、硬切换边界及重启恢复策略。
// English: Cover local-chart rank thresholds, the hard switch boundary, and
// IDA restart-recovery policy.
TEST(IDAConstraintConditionTest, WellConditionedMatrix) {
  ConstraintConditionEstimate estimate =
      estimateConstraintCondition({2.0, 0.0, 0.0, 0.5}, 2);

  EXPECT_EQ(estimate.rank, 2);
  EXPECT_FALSE(estimate.rankDeficient);
  EXPECT_DOUBLE_EQ(estimate.minimumPivot, 0.5);
  EXPECT_DOUBLE_EQ(estimate.maximumPivot, 2.0);
  EXPECT_DOUBLE_EQ(estimate.oneNormCondition, 4.0);
}

TEST(IDAConstraintConditionTest, RankDeficientMatrix) {
  ConstraintConditionEstimate estimate =
      estimateConstraintCondition({1.0, 2.0, 2.0, 4.0}, 2);

  EXPECT_EQ(estimate.rank, 1);
  EXPECT_TRUE(estimate.rankDeficient);
  EXPECT_TRUE(std::isinf(estimate.oneNormCondition));
}

TEST(IDAConstraintConditionTest, RejectsPivotBelowScaledThreshold) {
  double epsilon = std::numeric_limits<double>::epsilon();
  ConstraintConditionEstimate estimate =
      estimateConstraintCondition({1.0, 0.0, 0.0, 50.0 * epsilon}, 2);

  EXPECT_EQ(estimate.rank, 1);
  EXPECT_TRUE(estimate.rankDeficient);
}

TEST(IDAConstraintConditionTest, RejectsHardConditionBoundary) {
  ConstraintConditionEstimate below =
      estimateConstraintCondition({1.0, 0.0, 0.0, 2e-8}, 2);
  ConstraintConditionEstimate boundary =
      estimateConstraintCondition({1.0, 0.0, 0.0, 1e-8}, 2);

  EXPECT_FALSE(requiresDynamicStateSelection(below, false));
  EXPECT_TRUE(requiresDynamicStateSelection(boundary, false));
}

TEST(IDAConstraintConditionTest, EscalatesIllConditionedFailedTrial) {
  ConstraintConditionEstimate estimate =
      estimateConstraintCondition({1.0, 0.0, 0.0, 2e-8}, 2);

  EXPECT_FALSE(requiresDynamicStateSelection(estimate, false));
  EXPECT_TRUE(requiresDynamicStateSelection(estimate, true));
}

TEST(IDAConstraintConditionTest, RequestsSwitchAtSafeChartHysteresis) {
  ConstraintConditionEstimate below =
      estimateConstraintCondition({1.0, 0.0, 0.0, 1.0001e-3}, 2);
  ConstraintConditionEstimate boundary =
      estimateConstraintCondition({1.0, 0.0, 0.0, 1e-3}, 2);

  EXPECT_FALSE(shouldRequestConstraintStateSetSwitch(below, false));
  EXPECT_TRUE(shouldRequestConstraintStateSetSwitch(boundary, false));
}

TEST(IDAConstraintConditionTest, BasisHealthIncludesLocalClosureCondition) {
  ConstraintBasisHealthCertificate certificate;
  certificate.chart.oneNormCondition = 2;
  certificate.localClosure.oneNormCondition = 1e4;

  EXPECT_EQ(classifyConstraintBasisHealth(certificate, false),
            ConstraintBasisHealthAction::RequestSwitch);
}

TEST(IDAConstraintConditionTest, BasisHealthIncludesDomainResponse) {
  ConstraintBasisHealthCertificate certificate;
  certificate.chart.oneNormCondition = 2;
  certificate.localClosure.oneNormCondition = 3;
  certificate.responseAvailable = true;
  certificate.responseAmplification = 1e4;

  EXPECT_EQ(classifyConstraintBasisHealth(certificate, false),
            ConstraintBasisHealthAction::RequestSwitch);
  certificate.responseAmplification = 1e8;
  EXPECT_EQ(classifyConstraintBasisHealth(certificate, false),
            ConstraintBasisHealthAction::Unsafe);
}

TEST(IDAConstraintConditionTest, MissingResponseDoesNotInvalidateChart) {
  ConstraintBasisHealthCertificate certificate;
  certificate.chart.oneNormCondition = 2;
  certificate.localClosure.oneNormCondition = 3;

  EXPECT_EQ(classifyConstraintBasisHealth(certificate, false),
            ConstraintBasisHealthAction::Accept);
}

TEST(IDAConstraintConditionTest, AcceptsSafeStateSetBoundary) {
  EXPECT_TRUE(isSafeConstraintStateSetCandidate(true, 1e4, 1e-10, 1e-9));
}

TEST(IDAConstraintConditionTest, RejectsUnsafeStateSetCandidates) {
  EXPECT_FALSE(isSafeConstraintStateSetCandidate(false, 1.0, 0.0, 0.0));
  EXPECT_FALSE(isSafeConstraintStateSetCandidate(true, 1e4 + 1.0, 0.0, 0.0));
  EXPECT_FALSE(isSafeConstraintStateSetCandidate(true, 1.0, 1.1e-10, 0.0));
  EXPECT_FALSE(isSafeConstraintStateSetCandidate(true, 1.0, 0.0, 1.1e-9));
  EXPECT_FALSE(isSafeConstraintStateSetCandidate(
      true, std::numeric_limits<double>::infinity(), 0.0, 0.0));
}

TEST(IDAConstraintConditionTest,
     RequiresCompleteMergedDomainResidualCertificate) {
  ConstraintResidualRoleCounts domainExpected{/*position=*/2,
                                               /*tangent=*/2,
                                               /*highest=*/2,
                                               /*support=*/4};
  ConstraintResidualRoleCounts complete{/*position=*/2,
                                        /*tangent=*/2,
                                        /*highest=*/2,
                                        /*support=*/4};
  ConstraintResidualRoleCounts oneSemanticComponent{/*position=*/1,
                                                     /*tangent=*/1,
                                                     /*highest=*/1,
                                                     /*support=*/2};
  ConstraintResidualRoleCounts roleMismatch{/*position=*/2,
                                            /*tangent=*/2,
                                            /*highest=*/1,
                                            /*support=*/5};

  EXPECT_TRUE(hasCompleteConstraintResidualCertificate(domainExpected,
                                                       complete));
  EXPECT_FALSE(hasCompleteConstraintResidualCertificate(
      domainExpected, oneSemanticComponent));
  EXPECT_FALSE(hasCompleteConstraintResidualCertificate(domainExpected,
                                                        roleMismatch));
}

TEST(IDAConstraintConditionTest,
     KeepsExecutionDomainAndSemanticConditionsDisjoint) {
  ConstraintSwitchScope domain{ConstraintSwitchScopeKind::ExecutionDomain, 4};
  ConstraintSwitchScope semantic{
      ConstraintSwitchScopeKind::SemanticComponent, 4};
  std::vector<ConstraintSwitchHealthSample> samples = {
      {domain, 3.0}, {semantic, 100.0}, {domain, 7.0}};

  EXPECT_DOUBLE_EQ(
      getMaximumConstraintSwitchScopeCondition(samples, domain).value(), 7.0);
  EXPECT_DOUBLE_EQ(
      getMaximumConstraintSwitchScopeCondition(samples, semantic).value(),
      100.0);
  EXPECT_FALSE(getMaximumConstraintSwitchScopeCondition(
                   samples,
                   {ConstraintSwitchScopeKind::ExecutionDomain, 5})
                   .has_value());
}

TEST(IDAConstraintConditionTest, SelectsSafeEpochByStateSelectCost) {
  std::vector<ConstraintExecutionEpochCandidate> candidates = {
      {4, 1, 0, 9, 1.0, true},
      {3, 0, 2, 0, 4.0, true},
      {2, 0, 1, 0, 9.0, true},
      {1, 0, 0, 0, 20.0, false},
  };

  EXPECT_EQ(selectConstraintExecutionEpoch(candidates), 2);
}

TEST(IDAConstraintConditionTest, UsesAvoidThenConditionThenStableId) {
  std::vector<ConstraintExecutionEpochCandidate> candidates = {
      {5, 0, 0, 1, 2.0, true},
      {4, 0, 0, 2, 8.0, true},
      {3, 0, 0, 2, 1.0, true},
      {2, 0, 0, 2, 1.0, true},
  };

  EXPECT_EQ(selectConstraintExecutionEpoch(candidates), 2);
}

TEST(IDAConstraintConditionTest, RejectsUnsafeEpochSet) {
  std::vector<ConstraintExecutionEpochCandidate> candidates = {
      {0, 0, 0, 0, 1.0, false},
      {1, 0, 0, 0, 2.0, false},
  };

  EXPECT_EQ(selectConstraintExecutionEpoch(candidates), std::nullopt);
}

TEST(IDAConstraintConditionTest, SuppressesOnlyExpectedResidualFailures) {
  EXPECT_TRUE(shouldSuppressIDAError(IDA_RES_FAIL, true, false));
  EXPECT_TRUE(shouldSuppressIDAError(IDA_REP_RES_ERR, false, true));
  EXPECT_FALSE(shouldSuppressIDAError(IDA_RES_FAIL, false, false));
  EXPECT_FALSE(shouldSuppressIDAError(IDA_REP_RES_ERR, false, false));
  EXPECT_FALSE(shouldSuppressIDAError(IDA_CONV_FAIL, true, true));
  EXPECT_FALSE(shouldSuppressIDAError(IDA_LSETUP_FAIL, true, true));
}

TEST(IDAConstraintConditionTest, RestartRecoveryUsesAcceptedStepAndRamps) {
  IDARestartRecoveryState state = createIDARestartRecoveryState(
      /*acceptedStep=*/0.08, /*outputStep=*/0.01,
      /*configuredInitialStep=*/0, /*configuredMinimumStep=*/0,
      /*configuredMaximumStep=*/0);
  ASSERT_TRUE(state.active);
  EXPECT_DOUBLE_EQ(state.initialStep, 0.02);
  EXPECT_DOUBLE_EQ(state.currentStepLimit, 0.04);
  EXPECT_EQ(state.currentMaximumOrder, 1);

  EXPECT_FALSE(advanceIDARestartRecoveryState(state));
  EXPECT_DOUBLE_EQ(state.currentStepLimit, 0.08);
  EXPECT_EQ(state.currentMaximumOrder, 2);
  EXPECT_FALSE(advanceIDARestartRecoveryState(state));
  EXPECT_FALSE(advanceIDARestartRecoveryState(state));
  EXPECT_TRUE(advanceIDARestartRecoveryState(state));
  EXPECT_FALSE(state.active);
  EXPECT_EQ(state.currentMaximumOrder, 5);
}

TEST(IDAConstraintConditionTest, RestartRecoveryHonorsConfiguredBounds) {
  IDARestartRecoveryState state = createIDARestartRecoveryState(
      /*acceptedStep=*/1.0, /*outputStep=*/0.1,
      /*configuredInitialStep=*/0, /*configuredMinimumStep=*/0.05,
      /*configuredMaximumStep=*/0.1);
  ASSERT_TRUE(state.active);
  EXPECT_DOUBLE_EQ(state.initialStep, 0.05);
  EXPECT_DOUBLE_EQ(state.targetStep, 0.1);
  EXPECT_DOUBLE_EQ(state.currentStepLimit, 0.1);
}
