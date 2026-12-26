#include "marco/Runtime/Solvers/KINSOL/ReconstructedNonlinearSystem.h"
#include "../lib/Solvers/KINSOL/FeedbackBlockAnchor.h"
#include "../lib/Solvers/KINSOL/ReconstructedChord.h"
#include "gtest/gtest.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

using namespace marco::runtime::sundials::kinsol;
namespace {
using System = ReconstructedNonlinearSystem;
using E = System::Evaluation;
using F = System::Failure;
using Status = SparseNonlinearSystem::SolveStatus;
System::Layout layout() {
  return {7, 3, {0,2,4,6}, {0,2,0,1,1,2}, {2}, {2},
          {{0,0,1},{1,1,1}}, {2}, {2}};
}
System::Configuration configuration() {
  return {{0,0,1e-12,1e-12,1e8,true,true}, {1,1,1}, {1,1,1}};
}
System::Charge charge() {
  return [](uint64_t, uint64_t) { return true; };
}
System::Callbacks linear(double scale, const double &u) {
  return {
    [scale,&u](double, double *z) { z[0]=scale*z[2]+u; z[1]=z[0]/scale+2*u; return E::Success; },
    [scale,&u](double, const double *z, double *f) {
      f[0]=z[0]-(scale*z[2]+u); f[1]=z[1]-(z[0]/scale+2*u);
      f[2]=z[2]+z[1]-3; return E::Success;
    },
    [scale](double, const double *, double *j) {
      j[0]=1; j[1]=-scale; j[2]=-1/scale; j[3]=1; j[4]=1; j[5]=1;
      return E::Success;
    }};
}
TEST(ReconstructedNonlinearSystem, BorrowedEndpointCorrectsWithoutMutatingIt) {
  double u=.125;
  F failure;
  auto callbacks=linear(1.,u);
  const auto original=callbacks.residual;
  unsigned mode=0;
  callbacks.residual=[&](double t,const double *x,double *r) {
    if (mode==1) return E::CallbackFailure;
    if (mode==2) return E::DomainFailure;
    auto status=original(t,x,r);
    if (mode==3) r[0]=std::numeric_limits<double>::infinity();
    if (mode==4) r[2]=1.; // Inconsistent trial never gets a receipt.
    return status;
  };
  auto system=System::create(layout(),configuration(),callbacks,charge(),failure);
  ASSERT_NE(system,nullptr);
  System::Trial end{7,1,0,2.};
  ASSERT_TRUE(system->begin(end,{0.,0.,0.}));
  ASSERT_EQ(system->solve(),Status::Success);
  ASSERT_TRUE(system->factorize(end));
  std::vector<double> endpoint(3),after(3),tmp(3),delta(3);
  ASSERT_TRUE(system->copyCandidate(end,endpoint));
  auto candidate=endpoint;
  unsigned n=0;
  using Result=ReconstructedChord::Result;
  auto run=[&](const System::Trial &tag) {
    return ReconstructedChord::solve(*system,tag,1.,candidate,tmp,delta,n);
  };
  EXPECT_EQ(run(end),Result::Pass);
  EXPECT_EQ(n,1u);
  u=.25;
  ASSERT_EQ(run(end),Result::Pass);
  EXPECT_EQ(n,2u);
  EXPECT_DOUBLE_EQ(candidate[2],1.125);
  EXPECT_DOUBLE_EQ(candidate[0],1.375);
  EXPECT_DOUBLE_EQ(candidate[1],1.875);
  for (mode=1;mode<=4;++mode) {
    candidate=endpoint;
    EXPECT_EQ(run(end),mode==1 ? Result::Invalid : Result::Retry);
    if (mode==4) EXPECT_EQ(n,4u);
  }
  auto stale=end;
  ++stale.generation;
  EXPECT_EQ(run(stale),Result::Invalid);
  EXPECT_EQ(n,0u);
  EXPECT_TRUE(system->copyCandidate(end,after));
  EXPECT_EQ(after,endpoint);
}

TEST(ReconstructedNonlinearSystem, ScaledAuxiliariesKeepOriginalValuesAndAllRows) {
  for (double scale : {1.0, 1e15}) {
    double u=.125;
    F failure;
    auto system=System::create(layout(),configuration(),linear(scale,u),charge(),failure);
    ASSERT_NE(system,nullptr);
    System::Trial t{7,1,0,.37};
    std::vector<double> warm{0,0,0}, out(3,-99);
    ASSERT_TRUE(system->begin(t,warm));
    ASSERT_EQ(system->solve(),Status::Success);
    ASSERT_TRUE(system->copyCandidate(t,out));
    double w=(3-(2+1/scale)*u)/2;
    EXPECT_NEAR(out[2],w,1e-12);
    EXPECT_NEAR(out[0]/scale,w+u/scale,1e-12);
    EXPECT_NEAR(out[1],w+(2+1/scale)*u,1e-12);
    EXPECT_EQ(warm,(std::vector<double>{0,0,0})); // No physical/model setter.
    ASSERT_TRUE(system->factorize(t));
    SparseNonlinearSystem::ConditionEstimate estimate;
    ASSERT_TRUE(system->estimateFeedbackCondition(estimate));
    EXPECT_FALSE(estimate.rankDeficient);
    EXPECT_NEAR(estimate.oneNormCondition,1,1e-12);
    ASSERT_TRUE(system->estimateChartCondition({2},{2},estimate));
    ASSERT_TRUE(system->estimateReducedChartCondition({2},{2},estimate));
    EXPECT_FALSE(system->estimateReducedChartCondition({0},{0},estimate));
    ASSERT_TRUE(system->estimateOriginalCondition(estimate));
    if (scale>1e12)
      EXPECT_TRUE(estimate.rankDeficient || estimate.oneNormCondition>1e12);
    ASSERT_NE(system->getOriginalJacobian(t),nullptr);
    EXPECT_EQ((*system->getOriginalJacobian(t))[1],-scale);
  }
}
TEST(ReconstructedNonlinearSystem, CompleteResponseIncludesDefinitionInputAndAlphaSeed) {
  double u=.125, scale=1e15;
  F failure;
  auto system=System::create(layout(),configuration(),linear(scale,u),charge(),failure);
  ASSERT_NE(system,nullptr);
  System::Trial t{7,9,1,30};
  ASSERT_TRUE(system->begin(t,{0,0,0}));
  ASSERT_EQ(system->solve(),Status::Success);
  ASSERT_TRUE(system->factorize(t));
  for (double alpha : {-3.,0.,1.,17.}) {
    std::vector<double> rhs{1+alpha,2-alpha,alpha}, response(3,-99);
    ASSERT_TRUE(system->solveLinear(t,rhs,response));
    // Independent elimination of the original 3x3 equations, including b_def.
    double dw=(rhs[2]-rhs[1]-rhs[0]/scale)/2;
    double dr=rhs[0]+scale*dw;
    double ds=rhs[1]+dr/scale;
    EXPECT_NEAR(response[2],dw,1e-12);
    EXPECT_NEAR(response[0]/scale,dr/scale,1e-12);
    EXPECT_NEAR(response[1],ds,1e-12);
  }
  std::vector<double> zero(3), response(3,-99);
  ASSERT_TRUE(system->solveLinear(t,zero,response));
  EXPECT_EQ(response,zero);
}

TEST(ReconstructedNonlinearSystem, RecoveredPointIsValidatedWithoutASecondSolve) {
  double input=0;auto callbacks=linear(1,input);unsigned reconstructs=0;
  callbacks.reconstruct=[&](double,double *) {++reconstructs;return E::CallbackFailure;};
  F failure;
  auto system=System::create(layout(),configuration(),callbacks,charge(),failure);
  ASSERT_TRUE(system);
  System::Trial trial{7,1,0,.01};
  ASSERT_TRUE(system->beginRecovered(trial,{1.5,1.5,1.5}));
  EXPECT_FALSE(system->qualifyRecovered(trial));
  ASSERT_TRUE(system->inspect(trial));
  ASSERT_TRUE(system->qualifyRecovered(trial));
  EXPECT_EQ(reconstructs,0u);
  std::vector<double> point(3),response(3);
  ASSERT_TRUE(system->copyCandidate(trial,point));
  EXPECT_EQ(point,(std::vector<double>{1.5,1.5,1.5}));
  ASSERT_TRUE(system->solveLinear(trial,{1,2,0},response));
  EXPECT_NEAR(response[2],-1.5,1e-12);
  EXPECT_NEAR(response[0],-.5,1e-12);EXPECT_NEAR(response[1],1.5,1e-12);
  trial.generation=2;
  ASSERT_TRUE(system->beginRecovered(trial,{1.5,1.5001,1.5}));
  ASSERT_TRUE(system->inspect(trial));
  EXPECT_FALSE(system->qualifyRecovered(trial));
  EXPECT_EQ(system->getFailure(),F::OriginalResidualFailure);
  EXPECT_FALSE(system->copyCandidate(trial,point));
  EXPECT_EQ(reconstructs,0u);
  ++trial.generation;
  EXPECT_FALSE(system->begin(trial,{1.5,1.5,1.5}));
  EXPECT_EQ(reconstructs,1u); // ordinary trial retains original reconstruction.
}
TEST(ReconstructedNonlinearSystem, CheckedInspectedResponseDoesNotPublishOnRejection) {
  double input=.125; F failure;
  auto system=System::create(layout(),configuration(),linear(1,input),charge(),failure);
  ASSERT_TRUE(system);
  System::Trial trial{7,1,0,.01};
  ASSERT_TRUE(system->begin(trial,{0,0,0}));
  ASSERT_TRUE(system->inspect(trial));
  std::vector<double> response(3,-99),candidate(3,-99);
  unsigned checks=0;
  ASSERT_TRUE(system->applyInspectedLinear(trial,{1,2,0},response,
      [&](const std::vector<double> &x) {
        ++checks;
        return x[0]-x[2]==1 && x[1]-x[0]==2 && x[1]+x[2]==0;
      }));
  EXPECT_EQ(checks,1u);
  EXPECT_EQ(response,(std::vector<double>{-.5,1.5,-1.5}));
  EXPECT_FALSE(system->copyCandidate(trial,candidate));
  EXPECT_EQ(candidate,(std::vector<double>(3,-99))); // Linear use is not qualification.
  response.assign(3,-99); checks=0;
  EXPECT_FALSE(system->applyInspectedLinear(trial,{1,2,0},response,
      [&](const std::vector<double> &) {++checks;return false;}));
  EXPECT_LE(checks,4u); // Existing three-correction bound; no retry stack.
  EXPECT_EQ(response,(std::vector<double>(3,-99)));
  ++trial.generation;
  ASSERT_TRUE(system->begin(trial,{0,0,0}));
  ASSERT_TRUE(system->inspect(trial));
  EXPECT_FALSE(system->applyInspectedLinear(trial,{1,2,0},response,
      [](const std::vector<double> &) -> bool {throw std::runtime_error("acceptance failure");}));
  EXPECT_EQ(system->getFailure(),F::CallbackFailure);
  EXPECT_EQ(response,(std::vector<double>(3,-99)));
}
TEST(ReconstructedNonlinearSystem, RecoveredPointIsNotRoundedThroughFeedbackScaling) {
  System::Layout l{7,2,{0,2,3},{0,1,0},{1},{1},{{0,0,1}},{},{}};
  System::Configuration config{{0,0,1e-12,1e-12,1e8,true,true},{1,1},{1,1}};
  unsigned reconstructs=0;
  System::Callbacks callbacks{
    [&](double,double *z) {++reconstructs;z[0]=3*z[1];return E::Success;},
    [](double,const double *z,double *f) {f[0]=z[0]-3*z[1];f[1]=z[0]-.3;return E::Success;},
    [](double,const double *,double *j) {j[0]=1;j[1]=-3;j[2]=1;return E::Success;}};
  F failure;auto system=System::create(l,config,callbacks,charge(),failure);
  ASSERT_TRUE(system);System::Trial t{7,1,0,.01};
  const std::vector<double> original{.3,.1};std::vector<double> point(2),response(2);
  ASSERT_TRUE(system->beginRecovered(t,original));ASSERT_TRUE(system->inspect(t));
  ASSERT_TRUE(system->qualifyRecovered(t));ASSERT_TRUE(system->copyCandidate(t,point));
  EXPECT_EQ(point,original);EXPECT_EQ(reconstructs,0u);
  ASSERT_TRUE(system->solveLinear(t,{1,0},response));
  EXPECT_NEAR(response[0],0,1e-14);EXPECT_NEAR(response[1],-1./3,1e-14);
  // Preserving an imported point does not certify an inconsistent one.
  // 中文：只读导入不能使错误点获证，完整原行仍必须通过。
  ++t.generation;
  ASSERT_TRUE(system->beginRecovered(t,{.3,.100001}));ASSERT_TRUE(system->inspect(t));
  EXPECT_FALSE(system->qualifyRecovered(t));EXPECT_EQ(system->getFailure(),F::OriginalResidualFailure);
  EXPECT_FALSE(system->copyCandidate(t,point));EXPECT_EQ(point,original);
  EXPECT_FALSE(system->solveLinear(t,{1,0},response));EXPECT_EQ(reconstructs,0u);
}
// 中文：改变方程单位和未知量尺度不应削弱原残差或完整响应义务；
// 健康参考坐标与原NLS停止范数分开，原始J仍逐项保留。
// A change of equation units/unknown scales must preserve full residuals and
// complete responses. Reference coordinates do not relax stopping accuracy.
TEST(ReconstructedNonlinearSystem, ReferenceScalingPreservesOriginalSolveAndResponse) {
  System::Layout l{7,3,{0,2,4,6},{0,1,1,2,1,2},{1,2},{1,2},
                   {{0,0,1}},{},{}};
  System::Callbacks cb{
    [](double,double *z) {z[0]=z[1];return E::Success;},
    [](double,const double *z,double *f) {
      f[0]=z[0]-z[1];
      f[1]=2e12*z[1]+1e-3*z[2]-4.5;
      f[2]=3e12*z[1]-2e-3*z[2]+.25;
      return E::Success;
    },
    [](double,const double *,double *j) {
      j[0]=1;j[1]=-1;j[2]=2e12;j[3]=1e-3;j[4]=3e12;j[5]=-2e-3;
      return E::Success;
    }};
  F failure;
  auto system=System::create(l,configuration(),cb,charge(),failure);
  ASSERT_NE(system,nullptr);
  System::Trial t{7,1,0,.37};
  ASSERT_TRUE(system->begin(t,{0,0,0}));
  ASSERT_TRUE(system->inspect(t));
  SparseNonlinearSystem::ConditionEstimate estimate;
  ASSERT_TRUE(system->estimateFeedbackCondition(estimate));
  EXPECT_FALSE(estimate.rankDeficient);
  EXPECT_LT(estimate.oneNormCondition,10);
  ASSERT_EQ(system->solve(),Status::Success);
  std::vector<double> values(3),f(3);
  ASSERT_TRUE(system->copyCandidate(t,values));
  EXPECT_NEAR(values[1]/1e-12,1.25,1e-12);
  EXPECT_NEAR(values[2],2000,1e-9);
  ASSERT_EQ(cb.residual(t.time,values.data(),f.data()),E::Success);
  for(double value:f) EXPECT_LE(std::abs(value),1e-12);
  ASSERT_TRUE(system->factorize(t));
  for(double alpha:{-3.,0.,1.,17.}) {
    std::vector<double> rhs{alpha,2-alpha,1+alpha}, response(3);
    ASSERT_TRUE(system->solveLinear(t,rhs,response));
    double u=(2*rhs[1]+rhs[2])/7e12;
    double v=(3*rhs[1]-2*rhs[2])/7e-3;
    EXPECT_NEAR(response[0]/1e-12,(rhs[0]+u)/1e-12,
                1e-12*std::max(1.,std::abs((rhs[0]+u)/1e-12)));
    EXPECT_NEAR(response[1]/1e-12,u/1e-12,1e-10);
    EXPECT_NEAR(response[2],v,1e-9);
    EXPECT_NEAR(response[0]-response[1],rhs[0],1e-12);
    EXPECT_NEAR(2e12*response[1]+1e-3*response[2],rhs[1],1e-12);
    EXPECT_NEAR(3e12*response[1]-2e-3*response[2],rhs[2],1e-12);
  }
  ASSERT_NE(system->getOriginalJacobian(t),nullptr);
  EXPECT_EQ((*system->getOriginalJacobian(t))[2],2e12);
}

// 中文：参考尺度不可跟随当前退化点重新归一化来隐藏秩损失。
// Keep the anchor fixed: a later degenerating matrix must remain unhealthy.
TEST(ReconstructedNonlinearSystem, ReferenceScalingDoesNotHideLaterDegeneration) {
  System::Layout l{7,3,{0,2,4,6},{0,1,1,2,1,2},{1,2},{1,2},
                   {{0,0,1}},{},{}};
  double delta=1;
  System::Callbacks cb{
    [](double,double *z) {z[0]=z[1];return E::Success;},
    [&delta](double,const double *z,double *f) {
      f[0]=z[0]-z[1];f[1]=1e12*z[1]+1e-3*z[2];
      f[2]=1e12*z[1]+(1+delta)*1e-3*z[2];return E::Success;
    },
    [&delta](double,const double *,double *j) {
      j[0]=1;j[1]=-1;j[2]=1e12;j[3]=1e-3;
      j[4]=1e12;j[5]=(1+delta)*1e-3;return E::Success;
    }};
  F failure;
  auto system=System::create(l,configuration(),cb,charge(),failure);
  ASSERT_NE(system,nullptr);
  ASSERT_TRUE(system->begin({7,1,0,0},{0,0,0}));
  ASSERT_TRUE(system->inspect({7,1,0,0}));
  SparseNonlinearSystem::ConditionEstimate estimate;
  ASSERT_TRUE(system->estimateFeedbackCondition(estimate));
  EXPECT_LT(estimate.oneNormCondition,20);
  delta=1e-12;
  ASSERT_TRUE(system->begin({7,2,0,.3},{0,0,0}));
  ASSERT_TRUE(system->inspect({7,2,0,.3}));
  ASSERT_TRUE(system->estimateFeedbackCondition(estimate));
  EXPECT_TRUE(estimate.rankDeficient || estimate.oneNormCondition>1e10);
  std::vector<double> rhs(3,1),out(3,-99);
  EXPECT_FALSE(system->solveLinear({7,1,0,0},rhs,out));
  EXPECT_EQ(out,(std::vector<double>{-99,-99,-99}));
}
// 中文：系数当前为0不取消其源路径；后续trial变为非零仍须有正确slot。
// A zero coefficient at the anchor does not remove its source path. A later
// nonzero coefficient must use the same valid CSR slot and original values.
TEST(ReconstructedNonlinearSystem, FeedbackPatternKeepsPotentialZeroCoefficient) {
  System::Layout l{7,3,{0,2,4,5},{0,1,1,2,2},{1,2},{1,2},{{0,0,1}},{},{}};
  double a=0;
  System::Callbacks cb{
    [](double,double *z){z[0]=z[1];return E::Success;},
    [&a](double,const double *z,double *f){
      f[0]=z[0]-z[1];f[1]=z[1]+a*z[2]-1;f[2]=z[2]-2;return E::Success;
    },
    [&a](double,const double *,double *j){
      j[0]=1;j[1]=-1;j[2]=1;j[3]=a;j[4]=1;return E::Success;
    }};
  F failure;
  auto system=System::create(l,configuration(),cb,charge(),failure);
  ASSERT_NE(system,nullptr);
  for(unsigned step=0;step<2;++step) {
    a=step?3:0;
    System::Trial trial{7,step+1,0,double(step)};
    ASSERT_TRUE(system->begin(trial,{0,0,0}));
    ASSERT_EQ(system->solve(),Status::Success);
    ASSERT_TRUE(system->factorize(trial));
    std::vector<double> x(3),response(3);
    ASSERT_TRUE(system->copyCandidate(trial,x));
    EXPECT_NEAR(x[0],1-2*a,1e-12);EXPECT_NEAR(x[1],1-2*a,1e-12);EXPECT_NEAR(x[2],2,1e-12);
    ASSERT_TRUE(system->solveLinear(trial,{2,4,5},response));
    EXPECT_NEAR(response[2],5,1e-12);
    EXPECT_NEAR(response[1],4-5*a,1e-12);
    EXPECT_NEAR(response[0],6-5*a,1e-12);
  }
}

TEST(ReconstructedNonlinearSystem, PatternPreparationBudgetFailureDoesNotEvaluate) {
  unsigned charges=0,evaluations=0;
  double input=0;
  auto callbacks=linear(1,input);
  callbacks.reconstruct=[&](double,double *){++evaluations;return E::Success;};
  F failure;
  auto system=System::create(layout(),configuration(),callbacks,
      [&](uint64_t,uint64_t){return ++charges<2;},failure);
  EXPECT_EQ(system,nullptr);EXPECT_EQ(failure,F::ResourceLimit);
  EXPECT_EQ(charges,2u);EXPECT_EQ(evaluations,0u);
}
// 中文：恢复后的中间坐标为零，不能将分离的巨大p和H*w的舍入误差
// 当成真实响应。原完整行和反馈非零方向仍须同时满足。
// The restored intermediate coordinates are zero; separate huge p and H*w
// terms must not manufacture a response. Preserve the nonzero feedbacks and
// every original row, not merely a small reduced residual.
TEST(ReconstructedNonlinearSystem, CoherentResponseRestoresSmallDependencyBeforeScaling) {
  for(double scale:{1e25,1e100}) {
    System::Layout l{7,4,{0,2,5,6,7},{0,1,1,2,3,2,3},{2,3},{2,3},
        {{1,1,1},{0,0,1}},{},{}};
    System::Configuration cfg{{0,0,1e-12,1e-12,1e8,true,true},
        {1,1,1,1},{1,1,1,1}};
    System::Callbacks cb{
      [scale](double,double *z){z[1]=z[2]+z[3];z[0]=scale*z[1];return E::Success;},
      [scale](double,const double *z,double *f){
        f[0]=z[0]-scale*z[1];f[1]=z[1]-z[2]-z[3];
        f[2]=z[2]-1;f[3]=z[3]-2;return E::Success;
      },
      [scale](double,const double *,double *j){
        j[0]=1;j[1]=-scale;j[2]=1;j[3]=-1;j[4]=-1;j[5]=1;j[6]=1;return E::Success;
      }};
    F failure;
    auto system=System::create(l,cfg,cb,charge(),failure);
    ASSERT_NE(system,nullptr);
    System::Trial trial{7,1,0,0};
    ASSERT_TRUE(system->begin(trial,{0,0,0,0}));
    ASSERT_EQ(system->solve(),Status::Success);
    ASSERT_TRUE(system->factorize(trial));
    std::vector<double> response(4,-99);
    ASSERT_TRUE(system->solveLinear(trial,{0,-3.75,1.25,2.5},response));
    EXPECT_EQ(response[0],0);EXPECT_EQ(response[1],0);
    EXPECT_EQ(response[2],1.25);EXPECT_EQ(response[3],2.5);
  }
}
TEST(ReconstructedNonlinearSystem, NonlinearDefinitionsAndFiniteDifferenceOfOriginalSource) {
  double u=.3;
  System::Callbacks callbacks{
    [&u](double,double *z) { z[0]=std::exp(z[2])+u; z[1]=std::log(z[0]-u); return E::Success; },
    [&u](double,const double *z,double *f) {
      f[0]=z[0]-(std::exp(z[2])+u); f[1]=z[1]-std::log(z[0]-u);
      f[2]=z[2]+z[1]-2; return E::Success;
    },
    [&u](double,const double *z,double *j) {
      j[0]=1; j[1]=-std::exp(z[2]); j[2]=-1/(z[0]-u); j[3]=1; j[4]=1; j[5]=1;
      return E::Success;
    }};
  F failure;
  auto system=System::create(layout(),configuration(),callbacks,charge(),failure);
  ASSERT_NE(system,nullptr);
  System::Trial t{7,1,0,0};
  ASSERT_TRUE(system->begin(t,{0,0,.8}));
  ASSERT_EQ(system->solve(),Status::Success);
  std::vector<double> point(3);
  ASSERT_TRUE(system->copyCandidate(t,point));
  EXPECT_NEAR(point[2],1,1e-12);
  EXPECT_NEAR(point[1],1,1e-12);
  EXPECT_NEAR(point[0],std::exp(1)+u,1e-12);
  ASSERT_TRUE(system->factorize(t));
  std::vector<double> response(3);
  ASSERT_TRUE(system->solveLinear(t,{1,-1/(point[0]-u),0},response));
  EXPECT_NEAR(response[0],1,1e-12);
  EXPECT_NEAR(response[1],0,1e-12);
  EXPECT_NEAR(response[2],0,1e-12);
  for (double h : {1e-3,1e-4,1e-5}) {
    std::vector<double> plus(3),minus(3);
    u=.3+h;
    ++t.generation;
    ASSERT_TRUE(system->begin(t,point));
    ASSERT_EQ(system->solve(),Status::Success);
    ASSERT_TRUE(system->copyCandidate(t,plus));
    u=.3-h;
    ++t.generation;
    ASSERT_TRUE(system->begin(t,point));
    ASSERT_EQ(system->solve(),Status::Success);
    ASSERT_TRUE(system->copyCandidate(t,minus));
    for (unsigned i=0;i<3;++i)
      EXPECT_NEAR((plus[i]-minus[i])/(2*h),response[i],1e-8);
  }
}
TEST(ReconstructedNonlinearSystem, InvalidPartitionsDAGAndProtectedCoordinatesAreRejected) {
  double u=0;
  for (unsigned kind=0;kind<7;++kind) {
    auto l=layout();
    switch (kind) {
    case 0:l.feedbackColumns[0]=0;break;
    case 1:l.protectedColumns.push_back(0);break;
    case 2:l.protectedRows.push_back(1);break;
    case 3:l.definitions[0].diagonal=2;break;
    case 4:std::swap(l.definitions[0],l.definitions[1]);break;
    case 5:l.rowPointers[1]=999;break;
    case 6:l.columnIndices[1]=0;break;
    }
    F failure;
    EXPECT_EQ(System::create(l,configuration(),linear(1,u),charge(),failure),nullptr);
    EXPECT_EQ(failure,F::InvalidBinding);
  }
}
TEST(ReconstructedNonlinearSystem, ResourceFailurePrecedesAllEvaluation) {
  double u=0;
  F failure;
  uint64_t charges=0;
  auto cb=linear(1,u);
  cb.reconstruct=[](double,double*) -> E { throw std::runtime_error("must not evaluate"); };
  auto system=System::create(layout(),configuration(),cb,
      [&](uint64_t work,uint64_t bytes) { ++charges; EXPECT_GT(work,0u); EXPECT_GT(bytes,0u); return false; },failure);
  EXPECT_EQ(system,nullptr);
  EXPECT_EQ(failure,F::ResourceLimit);
  EXPECT_EQ(charges,1u);
}
TEST(ReconstructedNonlinearSystem, TrialIdentityAndFailureNeverExposePartialValues) {
  double u=0;
  F failure;
  auto cb=linear(1,u);
  auto reconstruct=cb.reconstruct;
  bool fail=false;
  cb.reconstruct=[&](double time,double*z) {
    auto result=reconstruct(time,z);
    if (fail) {z[0]=999;return E::DomainFailure;}
    return result;
  };
  auto system=System::create(layout(),configuration(),cb,charge(),failure);
  ASSERT_NE(system,nullptr);
  System::Trial first{7,1,0,0}, second{7,2,1,0};
  ASSERT_TRUE(system->begin(first,{0,0,0}));
  ASSERT_EQ(system->solve(),Status::Success);
  ASSERT_TRUE(system->factorize(first));
  std::vector<double> out(3,-99);
  EXPECT_FALSE(system->copyCandidate(second,out));
  fail=true;
  EXPECT_FALSE(system->begin(second,{0,0,0}));
  EXPECT_EQ(system->getFailure(),F::DomainFailure);
  EXPECT_FALSE(system->copyCandidate(first,out));
  EXPECT_FALSE(system->copyCandidate(second,out));
  EXPECT_EQ(out,(std::vector<double>{-99,-99,-99}));
  fail=false;
  ASSERT_TRUE(system->begin(second,{0,0,0}));
  ASSERT_EQ(system->solve(),Status::Success);
  EXPECT_FALSE(system->solveLinear(first,{1,2,0},out));
  EXPECT_EQ(out,(std::vector<double>{-99,-99,-99}));
}
TEST(ReconstructedNonlinearSystem, OriginalDefinitionRowsAndCallbackExceptionsAreChecked) {
  double u=0;
  for (bool exception : {false,true}) {
    auto cb=linear(1,u);
    if (exception)
      cb.reconstruct=[](double,double*) -> E {throw std::runtime_error("callback");};
    else {
      auto original=cb.residual;
      cb.residual=[original](double time,const double*z,double*f) {
        original(time,z,f); f[0]=1; return E::Success;
      };
    }
    F failure;
    auto system=System::create(layout(),configuration(),cb,charge(),failure);
    ASSERT_NE(system,nullptr);
    System::Trial t{7,1,0,0};
    if (exception) {
      EXPECT_FALSE(system->begin(t,{0,0,0}));
      EXPECT_EQ(system->getFailure(),F::CallbackFailure);
    } else {
      ASSERT_TRUE(system->begin(t,{0,0,0}));
      EXPECT_EQ(system->solve(),Status::RecoverableFailure);
      EXPECT_EQ(system->getFailure(),F::OriginalResidualFailure);
    }
    std::vector<double> out(3,-99);
    EXPECT_FALSE(system->copyCandidate(t,out));
    EXPECT_EQ(out,(std::vector<double>{-99,-99,-99}));
  }
}
TEST(ReconstructedNonlinearSystem, SignedDefinitionsKeepTheOriginalResidualConvention) {
  double u=.125;
  auto l=layout();
  l.definitions[0].diagonal=-1;
  auto cb=linear(1e15,u);
  auto originalF=cb.residual;
  auto originalJ=cb.jacobian;
  cb.residual=[originalF](double time,const double*z,double*f) {
    auto result=originalF(time,z,f); f[0]=-f[0]; return result;
  };
  cb.jacobian=[originalJ](double time,const double*z,double*j) {
    auto result=originalJ(time,z,j); j[0]=-j[0]; j[1]=-j[1]; return result;
  };
  F failure;
  auto system=System::create(l,configuration(),cb,charge(),failure);
  ASSERT_NE(system,nullptr);
  System::Trial t{7,1,0,0};
  ASSERT_TRUE(system->begin(t,{0,0,0}));
  ASSERT_EQ(system->solve(),Status::Success);
  ASSERT_TRUE(system->factorize(t));
  std::vector<double> response(3,-99);
  ASSERT_TRUE(system->solveLinear(t,{-1,2,0},response));
  EXPECT_NEAR(response[0]/1e15,-1,1e-12);
  EXPECT_NEAR(response[1],1,1e-12);
  EXPECT_NEAR(response[2],-1,1e-12);
}
TEST(ReconstructedNonlinearSystem, FailedJacobianRefreshRevokesOldResponseAndCandidate) {
  double u=0;
  bool fail=false;
  auto cb=linear(1,u);
  auto original=cb.jacobian;
  cb.jacobian=[&](double time,const double*z,double*j) {
    return fail ? E::CallbackFailure : original(time,z,j);
  };
  F failure;
  auto system=System::create(layout(),configuration(),cb,charge(),failure);
  ASSERT_NE(system,nullptr);
  System::Trial t{7,1,0,0};
  ASSERT_TRUE(system->begin(t,{0,0,0}));
  ASSERT_EQ(system->solve(),Status::Success);
  ASSERT_TRUE(system->factorize(t));
  fail=true;
  EXPECT_FALSE(system->factorize(t));
  EXPECT_EQ(system->getFailure(),F::CallbackFailure);
  std::vector<double> response(3,-99);
  EXPECT_FALSE(system->solveLinear(t,{1,2,0},response));
  EXPECT_FALSE(system->copyCandidate(t,response));
  EXPECT_EQ(response,(std::vector<double>{-99,-99,-99}));
}
TEST(ReconstructedNonlinearSystem, PreSolveHealthDoesNotCertifyAnInconsistentWarmStart) {
  double u=.125;
  F failure;
  auto system=System::create(layout(),configuration(),linear(1e15,u),charge(),failure);
  ASSERT_NE(system,nullptr);
  System::Trial t{7,1,0,0};
  ASSERT_TRUE(system->begin(t,{0,0,0}));
  ASSERT_TRUE(system->inspect(t));
  SparseNonlinearSystem::ConditionEstimate condition;
  ASSERT_TRUE(system->estimateFeedbackCondition(condition));
  EXPECT_FALSE(condition.rankDeficient);
  std::vector<double> out(3,-99);
  EXPECT_FALSE(system->copyCandidate(t,out));
  EXPECT_FALSE(system->solveLinear(t,{1,2,0},out));
  EXPECT_EQ(out,(std::vector<double>{-99,-99,-99}));
  ASSERT_EQ(system->solve(),Status::Success);
  ASSERT_TRUE(system->factorize(t));
  EXPECT_TRUE(system->copyCandidate(t,out));
}
TEST(ReconstructedNonlinearSystem, FeedbackAnchorCannotWeakenOriginalResidualAcrossTrials) {
  constexpr double gain=1e12;
  double input=.004;
  auto callbacks=linear(1,input);
  callbacks.residual=[&](double,const double*z,double*f) {
    f[0]=z[0]-z[2];f[1]=z[1]-z[0];f[2]=gain*z[2]-input;
    return E::Success;
  };
  callbacks.jacobian=[](double,const double*,double*j) {
    j[0]=1;j[1]=-1;j[2]=-1;j[3]=1;j[4]=0;j[5]=gain;
    return E::Success;
  };
  callbacks.reconstruct=[](double,double*z) {z[0]=z[2];z[1]=z[0];return E::Success;};
  F failure;
  auto system=System::create(layout(),configuration(),callbacks,charge(),failure);
  ASSERT_NE(system,nullptr);
  std::vector<double> warm(3,0),out(3,-99),response(3,-99);
  System::Trial t{7,0,0,0};
  for (double value:{.004,-.006,0.,.3}) {
    input=value;++t.generation;
    ASSERT_TRUE(system->begin(t,warm));
    ASSERT_TRUE(system->inspect(t));
    EXPECT_FALSE(system->copyCandidate(t,out));
    ASSERT_EQ(system->solve(),Status::Success);
    ASSERT_TRUE(system->copyCandidate(t,out));
    for (double coordinate:out) EXPECT_NEAR(gain*coordinate,input,1e-12);
    ASSERT_TRUE(system->factorize(t));
    ASSERT_TRUE(system->solveLinear(t,{0,0,.7},response));
    for (double coordinate:response) EXPECT_NEAR(gain*coordinate,.7,1e-12);
    warm=out;
  }
}
TEST(ReconstructedNonlinearSystem, BlockReferenceKeepsFullResponseAndPrivateQualification) {
  constexpr double gain=1048576.;
  System::Layout l{7,3,{0,2,4,5},{0,1,1,2,2},{0,1,2},{0,1,2},{},{},{}};
  System::Callbacks cb{
    [](double,double *) {return E::Success;},
    [](double,const double *z,double *f) {
      f[0]=z[0]-gain*z[1];f[1]=z[1]-gain*z[2];f[2]=z[2];
      return E::Success;
    },
    [](double,const double *,double *j) {
      j[0]=1;j[1]=-gain;j[2]=1;j[3]=-gain;j[4]=1;
      return E::Success;
    }};
  F failure;
  auto core=System::create(l,configuration(),cb,charge(),failure);
  ASSERT_TRUE(core);
  System::Trial t{7,1,0,0};
  ASSERT_TRUE(core->beginRecovered(t,{0,0,0}));
  ASSERT_TRUE(core->inspect(t));
  using Anchor=FeedbackBlockAnchor;
  Anchor::Estimate before,after;
  ASSERT_TRUE(core->estimateFeedbackCondition(before));
  auto accept=[](const Anchor::Estimate &value) {
    return value.rank==3 && !value.rankDeficient && value.oneNormCondition<10;
  };
  ASSERT_EQ(Anchor::prepare(*core,t,[](auto,auto){return false;},accept,after),
            Anchor::Result::Budget);
  ASSERT_TRUE(core->estimateFeedbackCondition(after));
  EXPECT_DOUBLE_EQ(after.oneNormCondition,before.oneNormCondition);
  unsigned calls=0;
  ASSERT_EQ(Anchor::prepare(*core,t,charge(),[&](const auto &value) {
    if (++calls==2) throw std::runtime_error("post verification");
    return accept(value);
  },after),Anchor::Result::Invalid);
  EXPECT_EQ(calls,2u);
  // A failed rebind revokes its private trial. The same physical point is
  // imported in a new trial before any candidate or response is available.
  std::vector<double> out(3,-77);
  EXPECT_FALSE(core->copyCandidate(t,out));
  ++t.generation;
  ASSERT_TRUE(core->beginRecovered(t,{0,0,0}));
  ASSERT_TRUE(core->inspect(t));
  ASSERT_TRUE(core->estimateFeedbackCondition(after));
  EXPECT_DOUBLE_EQ(after.oneNormCondition,before.oneNormCondition);
  ASSERT_EQ(Anchor::prepare(*core,t,charge(),accept,after),Anchor::Result::Applied);
  EXPECT_LT(after.oneNormCondition,before.oneNormCondition);
  EXPECT_FALSE(core->copyCandidate(t,out));
  ASSERT_TRUE(core->qualifyRecovered(t));
  ASSERT_TRUE(core->solveLinear(t,{0,0,1},out));
  EXPECT_NEAR(out[0]/(gain*gain),1,1e-12);EXPECT_NEAR(out[1]/gain,1,1e-12);
  EXPECT_NEAR(out[2],1,1e-12);
  ++t.generation;
  ASSERT_TRUE(core->beginRecovered(t,{0,0,.125}));
  ASSERT_TRUE(core->inspect(t));
  EXPECT_FALSE(core->qualifyRecovered(t));
  EXPECT_FALSE(core->copyCandidate(t,out));
}

TEST(ReconstructedNonlinearSystem, BlockAnchorTransportsPhysicalFeedbackWithoutAnotherRounding) {
  constexpr double gain=1048576.25;
  System::Layout l{7,3,{0,2,4,5},{0,1,1,2,2},{0,1,2},{0,1,2},{},{},{}};
  std::vector<double> last(3);
  System::Callbacks cb{
    [](double,double *) {return E::Success;},
    [&](double,const double *z,double *f) {
      std::copy_n(z,3,last.begin());
      f[0]=z[0]-gain*z[1];f[1]=z[1]-gain*z[2];f[2]=z[2];return E::Success;
    },
    [](double,const double *,double *j) {
      j[0]=1;j[1]=-gain;j[2]=1;j[3]=-gain;j[4]=1;return E::Success;
    }};
  using Anchor=FeedbackBlockAnchor;
  auto make=[&]() {
    F failure;return System::create(l,configuration(),cb,charge(),failure);
  };
  const auto accept=[](const Anchor::Estimate &v) {
    return !v.rankDeficient && v.rank==3 && v.oneNormCondition<100;
  };
  auto core=make();ASSERT_TRUE(core);
  System::Trial t{7,1,0,0};Anchor::Estimate estimate;
  ASSERT_TRUE(core->begin(t,{0,0,0}));ASSERT_TRUE(core->inspect(t));
  ASSERT_EQ(Anchor::prepare(*core,t,charge(),accept,estimate),Anchor::Result::Applied);
  for (unsigned i=0;i<24;++i) {
    std::vector<double> u{.377+i*.019,-.021-i*.027,
        i ? std::nextafter(.001*i,1.) : std::numeric_limits<double>::denorm_min()};
    ++t.generation;
    ASSERT_TRUE(core->begin(t,u));ASSERT_TRUE(core->inspect(t));
    EXPECT_EQ(last,u);
    std::vector<double> unpublished(3,-1);
    EXPECT_FALSE(core->copyCandidate(t,unpublished));
  }
  // A rejected power-of-two view leaves the original eligible block route.
  auto fallback=make();ASSERT_TRUE(fallback);++t.generation;
  ASSERT_TRUE(fallback->begin(t,{0,0,0}));ASSERT_TRUE(fallback->inspect(t));
  unsigned checks=0;
  ASSERT_EQ(Anchor::prepare(*fallback,t,charge(),[&](const auto &v){
    return ++checks>1 && accept(v);
  },estimate),Anchor::Result::Applied);
  EXPECT_EQ(checks,3u);
}

TEST(ReconstructedNonlinearSystem, IrreducibleSensitiveFeedbackKeepsItsHealthResult) {
  constexpr double gap=1e-10;
  System::Layout l{7,2,{0,2,4},{0,1,0,1},{0,1},{0,1},{},{},{}};
  System::Configuration config{{0,0,1e-12,1e-12,1e8,true,true},{1,1},{1,1}};
  System::Callbacks cb{
    [](double,double *) {return E::Success;},
    [](double,const double *z,double *f) {
      f[0]=z[0]+z[1];f[1]=z[0]+(1+gap)*z[1];return E::Success;
    },
    [](double,const double *,double *j) {
      j[0]=j[1]=j[2]=1;j[3]=1+gap;return E::Success;
    }};
  F failure;auto core=System::create(l,config,cb,charge(),failure);
  ASSERT_TRUE(core);
  System::Trial t{7,1,0,0};
  ASSERT_TRUE(core->begin(t,{0,0}));ASSERT_TRUE(core->inspect(t));
  FeedbackBlockAnchor::Estimate before,after;
  ASSERT_TRUE(core->estimateFeedbackCondition(before));
  EXPECT_GT(before.oneNormCondition,1e8);
  ASSERT_EQ(FeedbackBlockAnchor::prepare(*core,t,charge(),
      [](const auto &value){return value.oneNormCondition<1e8;},after),
      FeedbackBlockAnchor::Result::Unchanged);
  ASSERT_TRUE(core->estimateFeedbackCondition(after));
  EXPECT_DOUBLE_EQ(after.oneNormCondition,before.oneNormCondition);
}
} // namespace
