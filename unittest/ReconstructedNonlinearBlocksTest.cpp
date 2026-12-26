#include "marco/Runtime/Solvers/KINSOL/ReconstructedNonlinearSystem.h"
#include "../lib/Solvers/KINSOL/ReconstructedConditionalStart.h"
#include "../lib/Solvers/KINSOL/ReconstructedResponseBatch.h"
#include "marco/Runtime/Multithreading/ThreadPool.h"
#include "marco/Runtime/Multithreading/Options.h"
#include <limits>
#include "gtest/gtest.h"
#include "../lib/Solvers/KINSOL/IndependentBlock.h"
#include <cmath>
#include <stdexcept>

using namespace marco::runtime::sundials::kinsol;
namespace {
using System=ReconstructedNonlinearSystem;
using E=System::Evaluation;
using F=System::Failure;
using Status=SparseNonlinearSystem::SolveStatus;
System::Charge charge() {return [](uint64_t,uint64_t){return true;};}

// Independent source system: c^2=w+u; d=c*w; r=scale*d;
// r/scale+w=target. At u=.5,target=1: (c,d,r,w)=(1,.5,.5*scale,.5).
// 中文：解析原方程用于核对所有值与完整右端，不以实现自己的步骤作期望。
struct Example {
  double scale=1e12,u=.5,target=1;
  bool logarithm=false,throwDefinition=false,lieFullResidual=false;
  uint64_t definitions=0,residuals=0,jacobians=0;
  System::HierarchicalLayout layout() {
    return {{7,4,{0,2,5,7,9},{0,3,0,1,3,1,2,2,3},{3},{3},
             {{2,2,1}},{0,1},{0,1}},{{{0},{0}},{{1},{1}}}};
  }
  System::Configuration configuration() {
    return {{0,0,1e-12,1e-12,1e8,true,true},{1,1,1,1},{1,1,1,1}};
  }
  double residual(uint64_t row,const double *z) {
    switch(row) {
    case 0:return z[0]*z[0]-z[3]-u;
    case 1:return z[1]-z[0]*z[3];
    case 2:return z[2]-(logarithm?std::log(z[1]):scale*z[1]);
    default:return (logarithm?z[2]:z[2]/scale)+z[3]-target;
    }
  }
  void jacobian(uint64_t row,const double *z,double *j) {
    switch(row) {
    case 0:j[0]=2*z[0];j[1]=-1;break;
    case 1:j[2]=-z[3];j[3]=1;j[4]=-z[0];break;
    case 2:j[5]=logarithm?-1/z[1]:-scale;j[6]=1;break;
    default:j[7]=logarithm?1:1/scale;j[8]=1;
    }
  }
  System::HierarchicalCallbacks callbacks() {
    System::HierarchicalCallbacks cb;
    cb.definitions=[this](double,double *z,const std::vector<uint64_t> &requested) {
      ++definitions;
      for (auto d:requested) {
        if (d!=0) return E::CallbackFailure;
        if (throwDefinition) throw std::runtime_error("definition");
        z[2]=logarithm?std::log(z[1]):scale*z[1];
        if (!std::isfinite(z[2])) return E::DomainFailure;
      }
      return E::Success;
    };
    cb.residualRows=[this](double,const double *z,const std::vector<uint64_t> &rows,double *f) {
      ++residuals;
      for (auto row:rows) {f[row]=residual(row,z);if (!std::isfinite(f[row])) return E::DomainFailure;}
      return E::Success;
    };
    cb.jacobianRows=[this](double,const double *z,const std::vector<uint64_t> &rows,double *j) {
      ++jacobians;for (auto row:rows) jacobian(row,z,j);return E::Success;
    };
    cb.original.reconstruct=[this](double,double *z) {
      z[2]=logarithm?std::log(z[1]):scale*z[1];return E::Success;
    };
    cb.original.residual=[this](double,const double *z,double *f) {
      ++residuals;for (uint64_t row=0;row<4;++row) f[row]=residual(row,z);
      if (lieFullResidual) f[2]+=1;
      return E::Success;
    };
    cb.original.jacobian=[this](double,const double *z,double *j) {
      ++jacobians;for (uint64_t row=0;row<4;++row) jacobian(row,z,j);return E::Success;
    };
    cb.condition=[](uint64_t,const SparseNonlinearSystem::ConditionEstimate &e) {
      return !e.rankDeficient && std::isfinite(e.oneNormCondition) && e.oneNormCondition<1e8;
    };
    return cb;
  }
};

TEST(ReconstructedNonlinearBlocks, OrderedPanelInPlaceAndLateFailure) {
  Example e;
  F failure;
  auto system=System::createHierarchical(e.layout(),e.configuration(),e.callbacks(),charge(),failure);
  ASSERT_NE(system,nullptr);
  System::Trial t{7,1,1,30};
  ASSERT_TRUE(system->begin(t,{1,.5,e.scale*.5,.5}));
  ASSERT_EQ(system->solve(),Status::Success);
  ASSERT_TRUE(system->factorize(t));
  using Batch = ReconstructedResponseBatch;
  EXPECT_FALSE(Batch::prepare(*system,8,[](uint64_t,uint64_t){return false;}));
  auto panel=Batch::prepare(*system,8,charge());
  ASSERT_NE(panel,nullptr);
  Batch::Vector a{1,0,0,0},b{0,0,0,1},c{0,-1,0,0};
  Batch::Vector *slots[]{&a,&b,&c};
  Batch::Vector u(4),v(4),w(4);
  ASSERT_TRUE(system->solveLinear(t,a,u));
  ASSERT_TRUE(system->solveLinear(t,b,v));
  ASSERT_TRUE(system->solveLinear(t,c,w));
  ASSERT_TRUE(panel->solve(t,slots,slots,3));
  EXPECT_EQ(a,u); EXPECT_EQ(b,v); EXPECT_EQ(c,w);
  Batch::Vector block[8], independent[8];
  Batch::Vector *lanes[8];
  for (unsigned i=0;i<8;++i) {
    lanes[i]=&block[i];
    block[i]={double(i%3),i==3?1e4:0.,i==5?-1.:0.,-double(i)};
    independent[i].resize(4);
    ASSERT_TRUE(system->solveLinear(t,block[i],independent[i]));
  }
  ASSERT_TRUE(panel->solve(t,lanes,lanes,8));
  for (unsigned i=0;i<8;++i) EXPECT_EQ(block[i],independent[i]);
  auto stale=t; ++stale.side;
  EXPECT_FALSE(panel->solve(stale,slots,slots,3));
  c[3]=NAN;
  EXPECT_FALSE(panel->solve(t,slots,slots,3));
  EXPECT_EQ(a,u); EXPECT_EQ(b,v);
  EXPECT_EQ(system->getFailure(),F::DomainFailure);
}

TEST(ReconstructedNonlinearBlocks, PrivatePanelScratchPreservesFactorsAndAllOrNone) {
  using Batch = ReconstructedResponseBatch;
  Example e;
  F failure;
  auto system = System::createHierarchical(e.layout(),e.configuration(),e.callbacks(),charge(),failure);
  ASSERT_NE(system,nullptr);
  System::Trial t{7,1,1,30};
  ASSERT_TRUE(system->begin(t,{1,.5,e.scale*.5,.5}));
  ASSERT_EQ(system->solve(),Status::Success);
  ASSERT_TRUE(system->factorize(t));
  auto panel=Batch::prepare(*system,8,charge());
  ASSERT_NE(panel,nullptr);
#ifdef THREADS_ENABLE
  auto &options=marco::runtime::multithreading::multithreadingOptions();
  auto saved=options;
  options.enableMultithreading=true;
  options.numOfThreads=8;
  marco::runtime::ThreadPool pool;
  options=saved;
#else
  marco::runtime::ThreadPool pool;
#endif
  // Each 4-row case has three distinct numeric factors. Even the smallest
  // eligible tile must reserve four scratch doubles per factor row.
  // 四行三因子，尾块借不够私有工作区时须减小并发或退回单线程。
  for (unsigned count:{8u,7u,2u,1u,8u}) {
    Batch::Vector ref[8],trial[8];
    Batch::Vector *original[8], *lanes[8];
    for(unsigned i=0;i<count;++i) {
      trial[i]={0.25*i,1.0+i,-0.125*i,-double(i*i)};
      ref[i]=trial[i];
      lanes[i]=&trial[i];
      original[i]=&ref[i];
    }
    ASSERT_TRUE(panel->solve(t,original,original,count));
    ASSERT_TRUE(panel->solve(t,lanes,lanes,count,&pool));
    for(unsigned i=0;i<count;++i) EXPECT_EQ(ref[i],trial[i]);
  }
  Batch::Vector output[8],input[8];
  Batch::Vector *out[8],*rhs[8];
  for(unsigned i=0;i<8;++i) {
    input[i]={1,-1,0,0}; output[i].assign(4,17.);
    out[i]=&output[i]; rhs[i]=&input[i];
  }
  input[7][1]=std::numeric_limits<double>::max();
  EXPECT_FALSE(panel->solve(t,rhs,out,8,&pool));
  EXPECT_EQ(system->getFailure(),F::NumericalFailure);
  for(const auto &v:output) EXPECT_EQ(v,Batch::Vector(4,17.));
}

TEST(ReconstructedNonlinearBlocks, SameTrialKeepsFreshFactorsButNextTrialMustRecheck) {
  Example e; e.scale=1;
  auto cb=e.callbacks();
  uint64_t checks=0;
  bool accept=true;
  cb.condition=[&](uint64_t i,const SparseNonlinearSystem::ConditionEstimate &est) {
    ++checks;
    return accept && i<2 && !est.rankDeficient;
  };
  F failure;
  auto system=System::createHierarchical(e.layout(),e.configuration(),cb,charge(),failure);
  ASSERT_NE(system,nullptr);
  System::Trial t{7,1,0,.37};
  std::vector<double> point{1,.5,.5,.5};
  ASSERT_TRUE(system->begin(t,point));
  EXPECT_EQ(checks,2u);
  accept=false;
  ++t.generation;
  EXPECT_FALSE(system->begin(t,point));
  EXPECT_EQ(checks,3u);
  EXPECT_EQ(system->getFailure(),F::NumericalFailure);
  accept=true;
  ++t.generation;
  point[0]=.9;
  ASSERT_TRUE(system->begin(t,point));
  EXPECT_GT(checks,5u);
}

TEST(ReconstructedNonlinearBlocks, CheckConditionSourcesThroughIndirectReads) {
  // c0 -> d2 -> d3 -> r0. The RHS also sees a coordinate external to
  // the block, which must not be mistaken for another condition seed.
  System::Layout l{1,5,{0,3,5,7,9,10},{0,3,4,1,4,0,2,2,3,4},{4},{4},
                   {{2,2,1},{3,3,1}},{0,1},{0,1}};
  struct Local { System::ConditionBlock layout; std::vector<uint64_t> definitions; };
  Local b{{{0,1},{0,1}},{0,1}};
  std::vector<uint64_t> origin(5,77);
  EXPECT_TRUE(independentBlock(l,b,origin));
  l.columnIndices[5]=1; // the indirect read changes, even at a numeric zero
  EXPECT_FALSE(independentBlock(l,b,origin));
  l.columnIndices[5]=0;
  std::swap(b.layout.columns[0],b.layout.columns[1]);
  EXPECT_FALSE(independentBlock(l,b,origin));
  std::swap(b.layout.rows[0],b.layout.rows[1]);
  EXPECT_TRUE(independentBlock(l,b,origin));
}

// The first feedback seed reaches only the *last* independent lane. Check
// both the unindexed fallback and the ordered directory against original rows.
TEST(ReconstructedNonlinearBlocks, NonLeadingLaneTriggersTheSameBlock) {
  for (uint64_t n : {4, 6}) {
    System::HierarchicalLayout l;
    auto &a=l.original;
    a={7,n,{0,2,4,6,8},{0,2,1,3,0,2,1,3},{2,3},{2,3},{},{0,1},{0,1}};
    l.blocks={{{1,0},{1,0}}};
    std::vector<double> mat{1,1,1,1,.5,1,.5,1};
    for(uint64_t k=4;k<n;++k) {
      a.feedbackRows.push_back(k);
      a.feedbackColumns.push_back(k);
      a.columnIndices.push_back(k);
      a.rowPointers.push_back(a.columnIndices.size());
      mat.push_back(1);
    }
    System::HierarchicalCallbacks cb;
    auto row=[&](uint64_t i,const double *x) {
      double v=0;
      for (auto p=a.rowPointers[i];p<a.rowPointers[i+1];++p)
        v+=mat[p]*x[a.columnIndices[p]];
      return v;
    };
    cb.original.reconstruct=[](double,double *){return E::Success;};
    cb.original.residual=[&](double,const double *x,double *r){
      for(uint64_t i=0;i<n;++i) r[i]=row(i,x);
      return E::Success;
    };
    cb.original.jacobian=[&](double,const double *,double *j){
      std::copy(mat.begin(),mat.end(),j);return E::Success;
    };
    cb.definitions=[](double,double *,const auto &){return E::Success;};
    cb.residualRows=[&](double,const double *x,const auto &rows,double *f){
      for(auto i:rows) f[i]=row(i,x);
      return E::Success;
    };
    cb.jacobianRows=[&](double,const double *,const auto &rows,double *j){
      for(auto i:rows)
        for(auto p=a.rowPointers[i];p<a.rowPointers[i+1];++p) j[p]=mat[p];
      return E::Success;
    };
    cb.condition=[](uint64_t,const auto &e){return e.rank==2;};
    System::Configuration cfg{{0,0,1e-12,1e-12,1e8,true,true},
        std::vector<double>(n,1),std::vector<double>(n,1)};
    F failure;
    auto system=System::createHierarchical(l,cfg,cb,charge(),failure);
    ASSERT_NE(system,nullptr);
    System::Trial t{7,1,0,.37};
    ASSERT_TRUE(system->begin(t,std::vector<double>(n,0)));
    ASSERT_EQ(system->solve(),Status::Success);
    ASSERT_TRUE(system->factorize(t));
    std::vector<double> rhs(n),x(n);
    for (uint64_t k=0;k<n;++k) {
      rhs[k]=1;
      ASSERT_TRUE(system->solveLinear(t,rhs,x));
      for (uint64_t i=0;i<n;++i) EXPECT_DOUBLE_EQ(row(i,x.data()),rhs[i]);
      rhs[k]=0;
    }
  }
}

// Two coupled protected coordinates and permuted feedback rows exercise
// independent directions, full restoration and nontrivial zero coefficients.
// 中文：两个耦合条件坐标及非同序反馈行覆盖方向隔离、完整恢复和非平凡零系数。
TEST(ReconstructedNonlinearBlocks, CoupledBlockAndPermutedFeedbackKeepEveryResponse) {
  System::HierarchicalLayout l;
  l.original={7,6,{0,3,6,9,12,14,16},
      {0,2,4,1,3,5,1,2,4,0,3,5,2,4,3,5},
      {5,4},{4,5},{{0,0,1},{1,1,1}},{2,3},{2,3}};
  l.blocks={{{2,3},{2,3}}};
  System::Configuration cfg{{0,0,1e-12,1e-12,1e8,true,true},
      std::vector<double>(6,1),std::vector<double>(6,1)};
  const std::vector<double> entries{1,-2,-3,1,1,-4,1,1,1,-1,1,2,1,1,1,1};
  auto residual=[](double,const double *z,double *f) {
    f[0]=z[0]-2*z[2]-3*z[4];f[1]=z[1]+z[3]-4*z[5];
    f[2]=z[1]+z[2]+z[4]-7;f[3]=-z[0]+z[3]+2*z[5]-11;
    f[4]=z[2]+z[4]-3;f[5]=z[3]+z[5]-5;return E::Success;
  };
  System::HierarchicalCallbacks cb;
  cb.original.reconstruct=[](double,double *){return E::Success;};
  cb.original.residual=residual;
  cb.original.jacobian=[&](double,const double *,double *j) {
    std::copy(entries.begin(),entries.end(),j);return E::Success;
  };
  cb.definitions=[](double,double *z,const std::vector<uint64_t> &ds) {
    for (auto d:ds) {
      if (d==0) z[0]=2*z[2]+3*z[4];
      else if (d==1) z[1]=-z[3]+4*z[5];
      else return E::CallbackFailure;
    }
    return E::Success;
  };
  cb.residualRows=[&](double t,const double *z,const std::vector<uint64_t> &rows,double *f) {
    double all[6];residual(t,z,all);
    for (auto row:rows) f[row]=all[row];return E::Success;
  };
  cb.jacobianRows=[&](double,const double *,const std::vector<uint64_t> &rows,double *j) {
    for (auto row:rows)
      for (auto p=l.original.rowPointers[row];p<l.original.rowPointers[row+1];++p)
        j[p]=entries[p];
    return E::Success;
  };
  cb.condition=[](uint64_t,const SparseNonlinearSystem::ConditionEstimate &e) {
    return !e.rankDeficient;
  };
  F failure;
  auto system=System::createHierarchical(l,cfg,cb,charge(),failure);
  ASSERT_NE(system,nullptr);
  System::Trial t{7,1,0,.37};
  ASSERT_TRUE(system->begin(t,std::vector<double>(6,0)));
  ASSERT_EQ(system->solve(),Status::Success);
  ASSERT_TRUE(system->factorize(t));
  std::vector<double> point(6),f(6),response(6);
  ASSERT_TRUE(system->copyCandidate(t,point));
  const std::vector<double> expected{-4.2,4,13.2,3.2,-10.2,1.8};
  for (unsigned i=0;i<6;++i) EXPECT_NEAR(point[i],expected[i],1e-11);
  residual(t.time,point.data(),f.data());
  for (auto value:f) EXPECT_NEAR(value,0,1e-12);
  // Independent original-equation elimination for each column, a mixed RHS
  // and zero. No expected response is derived from the production plan.
  // 中文：逐列／混合／零RHS由原六式独立消元作参照，不复述生产方向计划。
  for (unsigned seed=0;seed<8;++seed) {
    std::vector<double> rhs(6,0);
    if (seed<6) rhs[seed]=1;
    if (seed==6) rhs={.25,-3,2,7,-4,.75};
    const double w1=(rhs[2]-rhs[1]+rhs[5]-rhs[4])/5;
    const double w0=-rhs[3]-rhs[0]-2*rhs[4]+rhs[5]+w1;
    const double u0=rhs[4]-w0,u1=rhs[5]-w1;
    const std::vector<double> answer{rhs[0]+2*u0+3*w0,rhs[1]-u1+4*w1,u0,u1,w0,w1};
    ASSERT_TRUE(system->solveLinear(t,rhs,response));
    for (unsigned row=0;row<6;++row) {
      EXPECT_NEAR(response[row],answer[row],1e-11);
      double sum=0;
      for(auto p=l.original.rowPointers[row];p<l.original.rowPointers[row+1];++p)
        sum+=entries[p]*response[l.original.columnIndices[p]];
      EXPECT_NEAR(sum,rhs[row],1e-11);
    }
  }
}

TEST(ReconstructedNonlinearBlocks, NonlinearLayersKeepEveryOriginalValueAndSensitivity) {
  for (double scale:{1.,1e12}) {
    Example e;e.scale=scale;F failure;
    auto system=System::createHierarchical(e.layout(),e.configuration(),e.callbacks(),charge(),failure);
    ASSERT_NE(system,nullptr);EXPECT_EQ(failure,F::None);
    System::Trial trial{7,1,0,.37};std::vector<double> warm{.8,-7,0,.3},out(4,-99);
    ASSERT_TRUE(system->begin(trial,warm));ASSERT_EQ(system->solve(),Status::Success);
    ASSERT_TRUE(system->factorize(trial));ASSERT_TRUE(system->copyCandidate(trial,out));
    EXPECT_NEAR(out[0],1,1e-10);EXPECT_NEAR(out[1],.5,1e-10);
    EXPECT_NEAR(out[2]/scale,.5,1e-10);EXPECT_NEAR(out[3],.5,1e-10);
    EXPECT_EQ(warm,(std::vector<double>{.8,-7,0,.3}));
    for (uint64_t row=0;row<4;++row) EXPECT_NEAR(e.residual(row,out.data()),0,1e-11);
    SparseNonlinearSystem::ConditionEstimate estimate;
    ASSERT_TRUE(system->estimateFeedbackCondition(estimate));EXPECT_FALSE(estimate.rankDeficient);
    ASSERT_EQ(system->getImplicitBlockCount(),2u);
    for (uint64_t i=0;i<2;++i) {
      ASSERT_TRUE(system->estimateImplicitCondition(i,estimate));EXPECT_FALSE(estimate.rankDeficient);
      EXPECT_NEAR(estimate.oneNormCondition,1,1e-12);
    }
    ASSERT_TRUE(system->estimateOriginalCondition(estimate));
    if (scale>1e10) EXPECT_TRUE(estimate.rankDeficient || estimate.oneNormCondition>1e10);
  }
}

TEST(ReconstructedNonlinearBlocks, EveryOriginalRhsAndAlphaContributionSurvives) {
  Example e;F failure;
  auto system=System::createHierarchical(e.layout(),e.configuration(),e.callbacks(),charge(),failure);
  ASSERT_NE(system,nullptr);System::Trial t{7,1,1,30};
  ASSERT_TRUE(system->begin(t,{1,.5,e.scale*.5,.5}));ASSERT_EQ(system->solve(),Status::Success);
  ASSERT_TRUE(system->factorize(t));
  for (double alpha:{-3.,0.,1.,17.}) {
    std::vector<double> b{1+alpha,2-alpha,.5*alpha,-alpha},out(4,-99);
    ASSERT_TRUE(system->solveLinear(t,b,out));
    double dw=(b[3]-b[1]-.25*b[0]-b[2]/e.scale)/2.25;
    double dc=(b[0]+dw)/2,dd=b[1]+.5*dc+dw,dr=b[2]+e.scale*dd;
    EXPECT_NEAR(out[0],dc,1e-11);EXPECT_NEAR(out[1],dd,1e-11);
    EXPECT_NEAR(out[2]/e.scale,dr/e.scale,1e-11);EXPECT_NEAR(out[3],dw,1e-11);
  }
  std::vector<double> zero(4),out(4,-99);ASSERT_TRUE(system->solveLinear(t,zero,out));EXPECT_EQ(out,zero);
}

TEST(ReconstructedNonlinearBlocks, CompleteJacobianHasOneProducerAndFailureRevokesReceipt) {
  Example e;F failure;auto cb=e.callbacks();
  uint64_t originalResiduals=0,originalJacobians=0;bool reject=false;
  const auto residual=cb.original.residual,jacobian=cb.original.jacobian;
  cb.original.residual=[&](double time,const double *z,double *f) {
    ++originalResiduals;return residual(time,z,f);
  };
  cb.original.jacobian=[&](double time,const double *z,double *j) {
    ++originalJacobians;
    return reject?E::CallbackFailure:jacobian(time,z,j);
  };
  auto system=System::createHierarchical(e.layout(),e.configuration(),cb,charge(),failure);
  ASSERT_NE(system,nullptr);System::Trial t{7,1,0,.37};
  ASSERT_TRUE(system->begin(t,{1,.5,.5*e.scale,.5}));
  originalResiduals=originalJacobians=0;
  ASSERT_TRUE(system->inspect(t));
  // Each full residual refresh can have one authoritative full J; partial
  // block callbacks do not grant a complete-matrix receipt.
  // 中文：每次整残差刷新只需一个整J生产者；子集块回调不充当完整矩阵。
  EXPECT_GT(originalJacobians,0u);EXPECT_LE(originalJacobians,originalResiduals);
  const auto *actual=system->getOriginalJacobian(t);ASSERT_NE(actual,nullptr);
  const std::vector<double> expected{2,-1,-.5,1,-1,-e.scale,1,1/e.scale,1};
  ASSERT_EQ(actual->size(),expected.size());
  for(size_t i=0;i<expected.size();++i) EXPECT_DOUBLE_EQ((*actual)[i],expected[i]);
  ASSERT_EQ(system->solve(),Status::Success);ASSERT_TRUE(system->factorize(t));
  reject=true;
  EXPECT_FALSE(system->inspect(t));EXPECT_EQ(system->getFailure(),F::CallbackFailure);
  EXPECT_EQ(system->getOriginalJacobian(t),nullptr);
  std::vector<double> untouched(4,-99);
  EXPECT_FALSE(system->copyCandidate(t,untouched));EXPECT_EQ(untouched,std::vector<double>(4,-99));
  EXPECT_FALSE(system->solveLinear(t,{1,0,0,0},untouched));EXPECT_EQ(untouched,std::vector<double>(4,-99));
}

TEST(ReconstructedNonlinearBlocks, FiniteDifferenceVariesInputAcrossEveryLayer) {
  Example e;e.scale=1;F failure;
  auto system=System::createHierarchical(e.layout(),e.configuration(),e.callbacks(),charge(),failure);
  ASSERT_NE(system,nullptr);System::Trial t{7,1,0,0};std::vector<double> point(4),response(4);
  ASSERT_TRUE(system->begin(t,{1,.5,.5,.5}));ASSERT_EQ(system->solve(),Status::Success);
  ASSERT_TRUE(system->copyCandidate(t,point));ASSERT_TRUE(system->factorize(t));
  ASSERT_TRUE(system->solveLinear(t,{1,0,0,0},response));
  for (double h:{1e-3,1e-4,1e-5}) {
    std::vector<double> plus(4),minus(4);
    e.u=.5+h;++t.generation;ASSERT_TRUE(system->begin(t,point));ASSERT_EQ(system->solve(),Status::Success);
    ASSERT_TRUE(system->copyCandidate(t,plus));
    e.u=.5-h;++t.generation;ASSERT_TRUE(system->begin(t,point));ASSERT_EQ(system->solve(),Status::Success);
    ASSERT_TRUE(system->copyCandidate(t,minus));
    for (uint64_t i=0;i<4;++i) EXPECT_NEAR((plus[i]-minus[i])/(2*h),response[i],2e-7);
  }
}

TEST(ReconstructedNonlinearBlocks, UnneededLaterDefinitionDomainIsNotEvaluatedEarly) {
  Example e;e.logarithm=true;e.target=.5+std::log(.5);F failure;
  auto system=System::createHierarchical(e.layout(),e.configuration(),e.callbacks(),charge(),failure);
  ASSERT_NE(system,nullptr);System::Trial t{7,1,0,0};std::vector<double> out(4);
  ASSERT_TRUE(system->begin(t,{.8,-7,0,.3}));ASSERT_EQ(system->solve(),Status::Success);
  ASSERT_TRUE(system->factorize(t));ASSERT_TRUE(system->copyCandidate(t,out));
  EXPECT_NEAR(out[0],1,1e-10);EXPECT_NEAR(out[1],.5,1e-10);
  EXPECT_NEAR(out[2],std::log(.5),1e-10);EXPECT_NEAR(out[3],.5,1e-10);
}

TEST(ReconstructedNonlinearBlocks, BadLayerCorrespondenceAndResourceFailurePrecedeEvaluation) {
  for (unsigned kind=0;kind<5;++kind) {
    Example e;auto l=e.layout();auto cb=e.callbacks();F failure;
    if (kind==0) l.blocks[1].columns[0]=0;
    if (kind==1) std::swap(l.blocks[0],l.blocks[1]);
    if (kind==2) l.blocks[0].rows[0]=99;
    if (kind==3) l.original.protectedRows.push_back(2);
    if (kind==4) cb.condition={};
    EXPECT_EQ(System::createHierarchical(l,e.configuration(),cb,charge(),failure),nullptr);
    EXPECT_EQ(failure,F::InvalidBinding);
    EXPECT_EQ(e.definitions+e.residuals+e.jacobians,0u);
  }
  Example e;F failure;uint64_t count=0;
  EXPECT_EQ(System::createHierarchical(e.layout(),e.configuration(),e.callbacks(),
      [&](uint64_t,uint64_t){return ++count<2;},failure),nullptr);
  EXPECT_EQ(failure,F::ResourceLimit);EXPECT_EQ(e.definitions+e.residuals+e.jacobians,0u);
}

TEST(ReconstructedNonlinearBlocks, CallbackFullResidualAndStaleTrialDoNotPublish) {
  Example e;e.scale=1;F failure;
  auto system=System::createHierarchical(e.layout(),e.configuration(),e.callbacks(),charge(),failure);
  ASSERT_NE(system,nullptr);System::Trial t{7,1,0,0};std::vector<double> out(4,-99);
  ASSERT_TRUE(system->begin(t,{1,.5,.5,.5}));ASSERT_EQ(system->solve(),Status::Success);
  ASSERT_TRUE(system->factorize(t));
  e.throwDefinition=true;++t.generation;
  EXPECT_FALSE(system->begin(t,{1,.5,.5,.5}));EXPECT_EQ(system->getFailure(),F::CallbackFailure);
  EXPECT_FALSE(system->copyCandidate(t,out));EXPECT_EQ(out,(std::vector<double>(4,-99)));
  e.throwDefinition=false;e.lieFullResidual=true;++t.generation;
  ASSERT_TRUE(system->begin(t,{1,.5,.5,.5}));EXPECT_EQ(system->solve(),Status::RecoverableFailure);
  EXPECT_FALSE(system->copyCandidate(t,out));EXPECT_FALSE(system->solveLinear(t,{1,2,3,4},out));
  EXPECT_EQ(out,(std::vector<double>(4,-99)));
}

TEST(ReconstructedNonlinearBlocks, DefinitionCannotWriteAnotherLayersCoordinate) {
  Example e;auto cb=e.callbacks();auto original=cb.definitions;
  cb.definitions=[&](double t,double *z,const std::vector<uint64_t> &d) {
    auto status=original(t,z,d);z[0]+=1;return status;
  };
  F failure;auto system=System::createHierarchical(e.layout(),e.configuration(),cb,charge(),failure);
  ASSERT_NE(system,nullptr);System::Trial t{7,1,0,0};std::vector<double> out(4,-99);
  EXPECT_FALSE(system->begin(t,{1,.5,e.scale*.5,.5}));EXPECT_EQ(system->getFailure(),F::InvalidBinding);
  EXPECT_FALSE(system->copyCandidate(t,out));EXPECT_EQ(out,(std::vector<double>(4,-99)));
}

TEST(ReconstructedNonlinearBlocks, SingularConditionIsReportedWithoutPublishingPrivatePoint) {
  Example e;auto cb=e.callbacks();uint64_t reports=0;double observedTime=-1;
  auto rows=cb.jacobianRows;
  cb.jacobianRows=[&](double t,const double *z,const std::vector<uint64_t> &r,double *j) {
    observedTime=t;return rows(t,z,r,j);
  };
  cb.condition=[&](uint64_t block,const SparseNonlinearSystem::ConditionEstimate &health) {
    ++reports;EXPECT_EQ(block,0u);EXPECT_TRUE(health.rankDeficient);return false;
  };
  F failure;auto system=System::createHierarchical(e.layout(),e.configuration(),cb,charge(),failure);
  ASSERT_NE(system,nullptr);System::Trial t{7,1,1,.37};std::vector<double> out(4,-99);
  EXPECT_FALSE(system->begin(t,{0,-7,0,.3}));
  EXPECT_EQ(reports,1u);EXPECT_EQ(observedTime,t.time);
  EXPECT_EQ(system->getFailure(),F::NumericalFailure);
  EXPECT_FALSE(system->copyCandidate(t,out));
  EXPECT_FALSE(system->solveLinear(t,{1,0,0,0},out));
  EXPECT_EQ(out,std::vector<double>(4,-99));
}

TEST(ReconstructedNonlinearBlocks, EvaluationFailureIsNotRankOrSwitchEvidence) {
  for (auto result:{E::DomainFailure,E::CallbackFailure}) {
    Example e;auto cb=e.callbacks();uint64_t reports=0;
    cb.residualRows=[&](double,const double *,const std::vector<uint64_t> &,double *) {
      return result;
    };
    cb.condition=[&](uint64_t,const SparseNonlinearSystem::ConditionEstimate &) {
      ++reports;return false;
    };
    F failure;auto system=System::createHierarchical(e.layout(),e.configuration(),cb,charge(),failure);
    ASSERT_NE(system,nullptr);System::Trial t{7,1,0,.91};std::vector<double> out(4,-99);
    EXPECT_FALSE(system->begin(t,{0,-7,0,.3}));EXPECT_EQ(reports,0u);
    EXPECT_EQ(system->getFailure(),result==E::DomainFailure?F::DomainFailure:F::CallbackFailure);
    EXPECT_FALSE(system->copyCandidate(t,out));EXPECT_EQ(out,std::vector<double>(4,-99));
  }
}

TEST(ReconstructedNonlinearBlocks, ZeroFeedbackRetainsOriginalSensitivityAndEveryRhs) {
  System::HierarchicalLayout l{{7,2,{0,1,3},{0,0,1},{},{},{{1,1,1}},{0},{0}},{{{0},{0}}}};
  System::Configuration config{{0,0,1e-12,1e-12,1e8,true,true},{1,1},{1,1}};
  System::HierarchicalCallbacks cb;
  cb.definitions=[](double,double *z,const std::vector<uint64_t> &d) {
    for (auto index:d) {if (index) return E::CallbackFailure;z[1]=1e12*z[0];}return E::Success;
  };
  cb.residualRows=[](double,const double *z,const std::vector<uint64_t> &rows,double *f) {
    for (auto r:rows) f[r]=r?z[1]-1e12*z[0]:z[0]*z[0]-2;return E::Success;
  };
  cb.jacobianRows=[](double,const double *z,const std::vector<uint64_t> &rows,double *j) {
    for (auto r:rows) {if (r) {j[1]=-1e12;j[2]=1;} else j[0]=2*z[0];}return E::Success;
  };
  cb.original.reconstruct=[](double,double *z){z[1]=1e12*z[0];return E::Success;};
  cb.original.residual=[&](double t,const double *z,double *f){return cb.residualRows(t,z,{0,1},f);};
  cb.original.jacobian=[&](double t,const double *z,double *j){return cb.jacobianRows(t,z,{0,1},j);};
  cb.condition=[](uint64_t,const SparseNonlinearSystem::ConditionEstimate &e){return !e.rankDeficient;};
  F failure;auto system=System::createHierarchical(l,config,cb,charge(),failure);ASSERT_NE(system,nullptr);
  System::Trial t{7,1,0,.37};ASSERT_TRUE(system->begin(t,{1,0}));ASSERT_EQ(system->solve(),Status::Success);
  ASSERT_TRUE(system->factorize(t));std::vector<double> out(2);ASSERT_TRUE(system->copyCandidate(t,out));
  EXPECT_NEAR(out[0],std::sqrt(2.),1e-12);EXPECT_NEAR(out[1]/1e12,std::sqrt(2.),1e-12);
  SparseNonlinearSystem::ConditionEstimate estimate;
  ASSERT_TRUE(system->estimateOriginalCondition(estimate));
  EXPECT_TRUE(estimate.rankDeficient || estimate.oneNormCondition>1e10);
  ASSERT_TRUE(system->estimateFeedbackCondition(estimate));EXPECT_EQ(estimate.rank,0u);
  for (auto rhs:{std::vector<double>{1,0},std::vector<double>{0,3},std::vector<double>{-2,7}}) {
    ASSERT_TRUE(system->solveLinear(t,rhs,out));double dc=rhs[0]/(2*std::sqrt(2.));
    EXPECT_NEAR(out[0],dc,1e-12);EXPECT_NEAR(out[1]/1e12,dc+rhs[1]/1e12,1e-12);
  }
}

TEST(ReconstructedNonlinearBlocks, InnerAnchorCannotWeakenOriginalResidualWeightsOnNewInputs) {
  Example e;e.scale=1;auto config=e.configuration();config.originalResidualScale[0]=200;
  F failure;auto system=System::createHierarchical(e.layout(),config,e.callbacks(),charge(),failure);
  ASSERT_NE(system,nullptr);System::Trial t{7,1,0,0};std::vector<double> point{1,.5,.5,.5};
  for (double u:{.5,.5000012345,.4999987654,.6}) {
    e.u=u;++t.generation;ASSERT_TRUE(system->begin(t,point));
    auto status=system->solve();
    ASSERT_EQ(status,Status::Success) << "u=" << u << " failure=" << unsigned(system->getFailure());
    ASSERT_TRUE(system->copyCandidate(t,point));
    for (uint64_t row=0;row<4;++row)
      EXPECT_LE(std::abs(e.residual(row,point.data()))*config.originalResidualScale[row],1e-12);
  }
}

TEST(ReconstructedNonlinearBlocks, RoundoffConvergedInputDoesNotNeedAnotherLineSearch) {
  Example e;e.scale=1;auto config=e.configuration();config.originalResidualScale[0]=200;
  F failure;auto system=System::createHierarchical(e.layout(),config,e.callbacks(),charge(),failure);
  ASSERT_NE(system,nullptr);System::Trial t{7,1,0,0};std::vector<double> point{1,.5,.5,.5};
  for (double u:{.5,.5000012345}) {
    e.u=u;++t.generation;ASSERT_TRUE(system->begin(t,point));ASSERT_EQ(system->solve(),Status::Success);
    ASSERT_TRUE(system->copyCandidate(t,point));
  }
  e.u=.4999987654;++t.generation;ASSERT_TRUE(system->begin(t,point));
  ASSERT_EQ(system->solve(),Status::Success);ASSERT_TRUE(system->copyCandidate(t,point));
  for (uint64_t row=0;row<4;++row)
    EXPECT_LE(std::abs(e.residual(row,point.data()))*config.originalResidualScale[row],1e-12);
}

TEST(ReconstructedNonlinearBlocks, ConvergedConstraintAccuracySurvivesStiffOriginalDefinition) {
  double q=.7;constexpr double stiffness=1e12;
  System::HierarchicalLayout layout{{7,3,{0,1,3,5},{0,0,1,0,2},{2},{2},{{1,1,1}},{0},{0}},{{{0},{0}}}};
  System::Configuration config{{0,0,1e-12,1e-14,1e8,true,true},{1,1,1},{1,1,1}};
  System::HierarchicalCallbacks cb;
  cb.definitions=[&](double,double *z,const std::vector<uint64_t> &defs) {
    for (auto d:defs) {if (d) return E::CallbackFailure;z[1]=stiffness*(z[0]-q)+z[0];}return E::Success;
  };
  cb.residualRows=[&](double,const double *z,const std::vector<uint64_t> &rows,double *f) {
    for (auto r:rows) f[r]=r==0?z[0]*z[0]*z[0]-q*q*q:r==1?
        z[1]-(stiffness*(z[0]-q)+z[0]):z[2]-z[0];return E::Success;
  };
  cb.jacobianRows=[](double,const double *z,const std::vector<uint64_t> &rows,double *j) {
    for (auto r:rows) {if (r==0) j[0]=3*z[0]*z[0];else if (r==1) {j[1]=-stiffness-1;j[2]=1;}
      else {j[3]=-1;j[4]=1;}}return E::Success;
  };
  cb.original.reconstruct=[&](double t,double *z){return cb.definitions(t,z,{0});};
  cb.original.residual=[&](double t,const double *z,double *f){return cb.residualRows(t,z,{0,1,2},f);};
  cb.original.jacobian=[&](double t,const double *z,double *j){return cb.jacobianRows(t,z,{0,1,2},j);};
  cb.condition=[](uint64_t,const SparseNonlinearSystem::ConditionEstimate &e){return !e.rankDeficient && e.oneNormCondition<1e8;};
  F failure;auto system=System::createHierarchical(layout,config,cb,charge(),failure);ASSERT_NE(system,nullptr);
  System::Trial t{7,1,0,0};std::vector<double> point{q,q,q},response(3);
  for (unsigned step=0;step<=10;++step) {
    t.time=.02*step;++t.generation;q=.7*std::exp(-t.time);
    ASSERT_TRUE(system->begin(t,point));ASSERT_EQ(system->solve(),Status::Success);
    ASSERT_TRUE(system->factorize(t));ASSERT_TRUE(system->copyCandidate(t,point));
    for (double value:point) EXPECT_NEAR(value,q,1e-10+1e-10*std::abs(q));
    ASSERT_TRUE(system->solveLinear(t,{3*q*q,-stiffness,0},response));
    for (double value:response) EXPECT_NEAR(value,1,1e-10);
  }
}

TEST(ReconstructedNonlinearBlocks, NearZeroConditionRetainsStiffValueAndActualDerivative) {
  double input=0;constexpr double stiffness=1e8;
  System::HierarchicalLayout layout{{7,3,{0,1,3,5},{0,0,1,0,2},
      {2},{2},{{1,1,1}},{0},{0}},{{{0},{0}}}};
  System::Configuration config{{0,0,1e-12,1e-14,1e8,true,true},{1,1,1},{1,1,1}};
  System::HierarchicalCallbacks cb;
  cb.definitions=[&](double,double *z,const std::vector<uint64_t> &defs) {
    for (auto d:defs) {if (d) return E::CallbackFailure;z[1]=stiffness*(z[0]-input)+z[0];}
    return E::Success;
  };
  cb.residualRows=[&](double,const double *z,const std::vector<uint64_t> &rows,double *f) {
    for (auto r:rows) f[r]=r==0?z[0]-input:r==1?
        z[1]-(stiffness*(z[0]-input)+z[0]):z[2]-z[0];
    return E::Success;
  };
  cb.jacobianRows=[](double,const double *,const std::vector<uint64_t> &rows,double *j) {
    for (auto r:rows) {
      if (r==0) j[0]=1;
      else if (r==1) {j[1]=-stiffness-1;j[2]=1;}
      else {j[3]=-1;j[4]=1;}
    }
    return E::Success;
  };
  cb.original.reconstruct=[&](double t,double *z){return cb.definitions(t,z,{0});};
  cb.original.residual=[&](double t,const double *z,double *f){return cb.residualRows(t,z,{0,1,2},f);};
  cb.original.jacobian=[&](double t,const double *z,double *j){return cb.jacobianRows(t,z,{0,1,2},j);};
  cb.condition=[](uint64_t,const SparseNonlinearSystem::ConditionEstimate &e) {
    return !e.rankDeficient && e.oneNormCondition<1e8;
  };
  F failure;auto system=System::createHierarchical(layout,config,cb,charge(),failure);
  ASSERT_NE(system,nullptr);System::Trial trial{7,1,0,0};
  auto point=[&](double value) {
    input=value;++trial.generation;std::vector<double> out(3,-99);
    EXPECT_TRUE(system->begin(trial,{0,0,0}));EXPECT_EQ(system->solve(),Status::Success);
    EXPECT_TRUE(system->factorize(trial));EXPECT_TRUE(system->copyCandidate(trial,out));
    return out;
  };
  for (double value:{0.,1e-13,-1e-13,1e-12,-1e-12,1e-8,-1e-8}) {
    auto out=point(value);
    for (double actual:out) EXPECT_NEAR(actual,value,1e-10);
    std::vector<double> response(3,-99);
    ASSERT_TRUE(system->solveLinear(trial,{1,-stiffness,0},response));
    for (double actual:response) EXPECT_NEAR(actual,1,1e-10);
    // Resolve the inner condition and its amplified definition below the
    // outer feedback norm. That unrelated, unamplified output is checked at
    // larger steps above its declared nonlinear resolution, rather than
    // treating its tolerance-sized plateau as a derivative defect.
    // 中文：近零小扰动检查内层及刚性定义；普通反馈用高于其NLS噪声的步长，
    // 所有坐标仍检查实际差分，不以符号响应替代真实求值。
    for (double h:{1e-15,2e-15,4e-15}) {
      auto plus=point(value+h),minus=point(value-h);
      for (unsigned k=0;k<2;++k)
        EXPECT_NEAR((plus[k]-minus[k])/(2*h),1,1e-6) << "input=" << value << " h=" << h << " coordinate=" << k;
    }
    for (double h:{1e-5,2e-5,4e-5}) {
      auto plus=point(value+h),minus=point(value-h);
      for (unsigned k=0;k<3;++k)
        EXPECT_NEAR((plus[k]-minus[k])/(2*h),1,1e-6) << "input=" << value << " h=" << h << " coordinate=" << k;
    }
  }
}

TEST(ReconstructedNonlinearBlocks, NearZeroPolishKeepsDomainRollbackAndCallbackFailure) {
  for (auto rejection:{E::DomainFailure,E::CallbackFailure}) {
    System::HierarchicalLayout layout{{7,2,{0,1,2},{0,1},
        {1},{1},{},{0},{0}},{{{0},{0}}}};
    System::Configuration config{{0,0,1e-12,1e-14,1e8,true,true},{1,1},{1,1}};
    unsigned rejected=0;System::HierarchicalCallbacks cb;
    cb.definitions=[](double,double *,const std::vector<uint64_t> &defs) {
      return defs.empty()?E::Success:E::CallbackFailure;
    };
    cb.residualRows=[&](double,const double *z,const std::vector<uint64_t> &rows,double *f) {
      if (z[0]<0) {++rejected;return rejection;}
      for (auto row:rows) f[row]=row?z[1]:z[0]+1e-13;
      return E::Success;
    };
    cb.jacobianRows=[](double,const double *,const std::vector<uint64_t> &rows,double *j) {
      for (auto row:rows) j[row]=1;return E::Success;
    };
    cb.original.reconstruct=[](double,double *) {return E::Success;};
    cb.original.residual=[&](double t,const double *z,double *f) {return cb.residualRows(t,z,{0,1},f);};
    cb.original.jacobian=[&](double t,const double *z,double *j) {return cb.jacobianRows(t,z,{0,1},j);};
    cb.condition=[](uint64_t,const SparseNonlinearSystem::ConditionEstimate &e) {return !e.rankDeficient;};
    F failure;auto system=System::createHierarchical(layout,config,cb,charge(),failure);
    ASSERT_NE(system,nullptr);System::Trial trial{7,1,0,0};std::vector<double> out(2,-99);
    bool began=system->begin(trial,{0,0});EXPECT_GT(rejected,0u);
    if (rejection==E::DomainFailure) {
      ASSERT_TRUE(began);ASSERT_EQ(system->solve(),Status::Success);
      ASSERT_TRUE(system->factorize(trial));ASSERT_TRUE(system->copyCandidate(trial,out));
      EXPECT_EQ(out,(std::vector<double>{0,0}));
    } else {
      EXPECT_FALSE(began);EXPECT_EQ(system->getFailure(),F::CallbackFailure);
      EXPECT_FALSE(system->copyCandidate(trial,out));EXPECT_EQ(out,std::vector<double>(2,-99));
      EXPECT_EQ(system->getOriginalJacobian(trial),nullptr);
    }
  }
}
TEST(ReconstructedNonlinearBlocks, SmallResidualCannotSkipResolvableFeedbackCorrection) {
  // Independent linear source: c=0, y=stiffness*x, x=input.  The warm start
  // has a small original residual, but a resolvable y error.  Both feedback
  // coordinates and their actual input sensitivities must be recovered.
  // 中文：小残差不是完整坐标已无需修正的证明；核对实际值和三步长差分。
  double input=5e-14;constexpr double stiffness=1e8;
  System::HierarchicalLayout layout{{7,3,{0,1,3,4},{0,1,2,1},
      {1,2},{2,1},{},{0},{0}},{{{0},{0}}}};
  System::Configuration config{{0,0,1e-12,1e-14,1e8,true,true},
      {1,1,1},{1,1,1}};
  System::HierarchicalCallbacks cb;
  cb.definitions=[](double,double *,const std::vector<uint64_t> &defs) {
    return defs.empty()?E::Success:E::CallbackFailure;
  };
  cb.residualRows=[&](double,const double *z,const std::vector<uint64_t> &rows,double *f) {
    for (auto r:rows) f[r]=r==0?z[0]:r==1?z[2]-stiffness*z[1]:z[1]-input;
    return E::Success;
  };
  cb.jacobianRows=[](double,const double *,const std::vector<uint64_t> &rows,double *j) {
    for (auto r:rows) {
      if (r==0) j[0]=1;
      else if (r==1) {j[1]=-stiffness;j[2]=1;}
      else j[3]=1;
    }
    return E::Success;
  };
  cb.original.reconstruct=[](double,double *) {return E::Success;};
  cb.original.residual=[&](double t,const double *z,double *f) {return cb.residualRows(t,z,{0,1,2},f);};
  cb.original.jacobian=[&](double t,const double *z,double *j) {return cb.jacobianRows(t,z,{0,1,2},j);};
  cb.condition=[](uint64_t,const SparseNonlinearSystem::ConditionEstimate &e) {return !e.rankDeficient;};
  F failure;auto system=System::createHierarchical(layout,config,cb,charge(),failure);
  ASSERT_NE(system,nullptr);System::Trial trial{7,1,0,0};
  // A failed starting-value callback cannot qualify a small residual or
  // leak into the next native solve. An accepted initial value still has to
  // satisfy the unchanged full system and its response.
  // 初值准备失败不得放行小残差，也不得跨调用泄漏；成功仍核验全响应。
  unsigned starts=0;
  auto reject=[](void *ctx,const std::vector<double> &) {
    ++*static_cast<unsigned *>(ctx);return Status::RecoverableFailure;
  };
  auto tryStart=[&]() {
    ReconstructedConditionalStart binding{*system,&starts,reject};
    EXPECT_TRUE(binding.bound());
    return system->solve();
  };
  ASSERT_TRUE(system->begin(trial,{0,0,0}));
  EXPECT_EQ(tryStart(),Status::RecoverableFailure);
  std::vector<double> unpublished(3,-99);
  EXPECT_FALSE(system->copyCandidate(trial,unpublished));
  EXPECT_EQ(starts,1u);
  ++trial.generation;
  ASSERT_TRUE(system->begin(trial,{0,input,stiffness*input}));
  EXPECT_EQ(tryStart(),Status::Success);
  EXPECT_EQ(starts,1u);
  auto point=[&](double value) {
    input=value;++trial.generation;std::vector<double> out(3,-99);
    EXPECT_TRUE(system->begin(trial,{0,0,0}));EXPECT_EQ(system->solve(),Status::Success);
    EXPECT_TRUE(system->factorize(trial));EXPECT_TRUE(system->copyCandidate(trial,out));
    EXPECT_NEAR(out[0],0,1e-20);EXPECT_NEAR(out[1],value,1e-20);
    EXPECT_NEAR(out[2],stiffness*value,1e-12);
    return out;
  };
  for (double value:{5e-14,-5e-14}) {
    point(value);std::vector<double> response(3,-99);
    ASSERT_TRUE(system->solveLinear(trial,{0,0,1},response));
    EXPECT_NEAR(response[0],0,1e-10);EXPECT_NEAR(response[1],1,1e-10);
    EXPECT_NEAR(response[2]/stiffness,1,1e-10);
    for (double h:{1e-14,2e-14,3e-14}) {
      auto plus=point(value+h),minus=point(value-h);
      EXPECT_NEAR((plus[0]-minus[0])/(2*h),0,1e-6);
      EXPECT_NEAR((plus[1]-minus[1])/(2*h),1,1e-6);
      EXPECT_NEAR((plus[2]-minus[2])/(2*h*stiffness),1,1e-6);
    }
  }
}
TEST(ReconstructedNonlinearBlocks, SameTrialEvaluationLeaseKeepsFullValuesAndResponse) {
  Example e;e.scale=1;F failure;
  auto system=System::createHierarchical(e.layout(),e.configuration(),e.callbacks(),charge(),failure);
  ASSERT_NE(system,nullptr);
  System::Trial t{7,1,0,.37};std::vector<double> point{1,.5,.5,.5},response(4);
  ASSERT_TRUE(system->begin(t,point));ASSERT_TRUE(system->inspect(t));
  const auto definitions=e.definitions,residuals=e.residuals,jacobians=e.jacobians;
  ASSERT_EQ(system->solve(),Status::Success);
  ASSERT_TRUE(system->factorizeCurrent(t));
  ASSERT_TRUE(system->copyCandidate(t,point));
  EXPECT_EQ(point,(std::vector<double>{1,.5,.5,.5}));
  for (uint64_t row=0;row<4;++row) EXPECT_EQ(e.residual(row,point.data()),0);
  // Independent differentiation of c^2=w+u and w*(c+1)=1:
  // dc/du=4/9, dw/du=-1/9, d(c*w)/du=1/9.
  // 中文：响应由原式独立求导；复用不能改变完整恢复量或原行。
  ASSERT_TRUE(system->solveLinear(t,{1,0,0,0},response));
  const std::vector<double> expected{4./9,1./9,1./9,-1./9};
  for (unsigned i=0;i<4;++i) EXPECT_NEAR(response[i],expected[i],1e-12);
  EXPECT_EQ(e.definitions,definitions);EXPECT_EQ(e.residuals,residuals);
  EXPECT_EQ(e.jacobians,jacobians);
  // Explicit refresh remains observable, and revokes old qualification.
  // 中文：旧显式刷新入口不消费求值回执，仍重新检查原回调。
  ASSERT_TRUE(system->factorize(t));EXPECT_GT(e.jacobians,jacobians);
}

TEST(ReconstructedNonlinearBlocks, SameTimeNewInputAndFailedRefreshRevokeEvaluationLease) {
  Example e;e.scale=1;F failure;
  auto system=System::createHierarchical(e.layout(),e.configuration(),e.callbacks(),charge(),failure);
  ASSERT_NE(system,nullptr);
  System::Trial t{7,1,0,.37};std::vector<double> point{1,.5,.5,.5},response(4,-99);
  ASSERT_TRUE(system->begin(t,point));ASSERT_EQ(system->solve(),Status::Success);
  ASSERT_TRUE(system->factorizeCurrent(t));
  auto old=t;
  // Same physical time, different external inputs and side. Exact solution
  // c=2,w=.25 follows directly from the original two nonlinear equations.
  // 中文：同时间新参数/事件侧必须重求；期望由原非线性式给出。
  e.u=3.75;e.target=.75;++t.generation;t.side=1;
  auto count=e.jacobians;
  ASSERT_TRUE(system->begin(t,point));ASSERT_EQ(system->solve(),Status::Success);
  ASSERT_TRUE(system->factorizeCurrent(t));ASSERT_TRUE(system->copyCandidate(t,point));
  const std::vector<double> expected{2,.5,.5,.25};
  for (unsigned i=0;i<4;++i) EXPECT_NEAR(point[i],expected[i],1e-11);
  EXPECT_GT(e.jacobians,count);
  EXPECT_FALSE(system->copyCandidate(old,response));EXPECT_EQ(response,std::vector<double>(4,-99));
  // A failed explicit refresh cannot leave any cached candidate or response.
  // 中文：刷新失败撤销求值/发布资格，下一有效trial仍可正常恢复。
  e.throwDefinition=true;
  EXPECT_FALSE(system->factorize(t));EXPECT_EQ(system->getFailure(),F::CallbackFailure);
  EXPECT_FALSE(system->factorizeCurrent(t));
  EXPECT_FALSE(system->copyCandidate(t,response));EXPECT_EQ(response,std::vector<double>(4,-99));
  EXPECT_FALSE(system->solveLinear(t,{1,0,0,0},response));
  e.throwDefinition=false;++t.generation;
  ASSERT_TRUE(system->begin(t,point));ASSERT_EQ(system->solve(),Status::Success);
  ASSERT_TRUE(system->factorizeCurrent(t));ASSERT_TRUE(system->copyCandidate(t,point));
  for (uint64_t row=0;row<4;++row) EXPECT_NEAR(e.residual(row,point.data()),0,1e-12);
}
} // namespace
