#include "marco/Runtime/Solvers/KINSOL/ReconstructedNonlinearSystem.h"
#include "gtest/gtest.h"
#include <algorithm>
#include <array>

namespace {
using namespace marco::runtime::sundials::kinsol;
using System = ReconstructedNonlinearSystem;
using Eval = System::Evaluation;

TEST(FeedbackDirections, PermutedRowsAndSignedPivotsAcrossProgramAndFallback) {
  // x0=2*x3, x1=x0-x5, x2=x4; feedback order intentionally differs
  // between the unknown and equation axes. There are holes in each image.
  System::Layout shape{7,6,{0,2,5,7,10,12,13},
      {0,3,0,1,5,2,4,0,2,3,1,4,5},{5,3,4},{4,3,5},
      {{0,0,1},{1,1,-1},{2,2,1}},{5,3,4},{4,3,5}};
  System::Configuration config{{0,0,1e-12,1e-12,1e8,true,true},
      {1,1,1,1,1,1},{1,1,1,1,1,1}};
  bool bad = false;
  System::Callbacks fn{
    [](double,double *x) {
      x[0]=2*x[3]; x[1]=x[0]-x[5]; x[2]=x[4]; return Eval::Success;
    },
    [](double,const double *x,double *r) {
      r[0]=x[0]-2*x[3]; r[1]=x[0]-x[1]-x[5]; r[2]=x[2]-x[4];
      r[3]=x[0]+x[2]+x[3]-5; r[4]=x[1]+4*x[4]-7; r[5]=x[5]-3;
      return Eval::Success;
    },
    [&](double,const double *,double *v) {
      std::array<double,13> a{1,-2,1,bad ? 1.0 : -1.0,-1,1,-1,1,1,1,1,4,1};
      std::copy(a.begin(),a.end(),v); return Eval::Success;
    }};
  // Reject the optional directory separately from the complete program.
  for (unsigned refuse : {0u,4u,5u}) {
    unsigned calls=0;
    System::Failure why;
    auto core=System::create(shape,config,fn,[&](uint64_t,uint64_t) {
      return ++calls!=refuse;
    },why);
    ASSERT_TRUE(core);
    if (refuse) EXPECT_GE(calls,refuse);
    System::Trial t{7,2,1,0.5};
    ASSERT_TRUE(core->begin(t,std::vector<double>(6)));
    ASSERT_EQ(core->solve(),SparseNonlinearSystem::SolveStatus::Success);
    std::vector<double> y(6);
    ASSERT_TRUE(core->copyCandidate(t,y));
    const std::array<double,6> exact{2,-1,2,1,2,3};
    for (unsigned i=0;i<6;++i) EXPECT_NEAR(y[i],exact[i],1e-12);
    ASSERT_TRUE(core->factorize(t));
    ASSERT_TRUE(core->solveLinear(t,{0,0,0,4,8,-2},y));
    const std::array<double,6> expected{2,4,1,1,1,-2};
    for (unsigned i=0;i<6;++i) EXPECT_NEAR(y[i],expected[i],1e-12);
    bad=true;
    System::Trial t2{7,3,1,0.6};
    ASSERT_TRUE(core->begin(t2,{2,-1,2,1,2,3}));
    EXPECT_FALSE(core->inspect(t2));
    EXPECT_EQ(core->getFailure(),System::Failure::InvalidBinding);
    EXPECT_FALSE(core->solveLinear(t,{0,0,0,4,8,-2},y));
    bad=false;
  }
}
} // namespace
