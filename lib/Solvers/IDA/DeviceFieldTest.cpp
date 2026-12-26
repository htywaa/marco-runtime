#include "DeviceExecutionBackend.h"
#include "DeviceKernelLayout.h"
#include "StructuredInvocation.h"
#include "marco/Runtime/Solvers/IDA/DeviceOptions.h"
#include "gtest/gtest.h"
#include <limits>

namespace marco::runtime::sundials::ida {
namespace {
TEST(DeviceField, SelectionIsExplicitAndClosed) {
  EXPECT_EQ(Backend::Automatic,parseBackend("auto"));
  EXPECT_EQ(Backend::CPU,parseBackend("cpu"));
  EXPECT_EQ(Backend::GPU,parseBackend("gpu"));
  for(auto name:{"", "cuda", "GPU", "auto ", "parallel"})
    EXPECT_FALSE(parseBackend(name));
  EXPECT_FALSE(DeviceExecutionBackend::eligible(0,true));
  EXPECT_FALSE(DeviceExecutionBackend::eligible(1u<<20,true));
  EXPECT_FALSE(DeviceExecutionBackend::eligible(112,false));
  EXPECT_TRUE(DeviceExecutionBackend::eligible(4096,true));
  EXPECT_FALSE(DeviceExecutionBackend::eligible(4096,false));
  EXPECT_FALSE(DeviceExecutionBackend::eligible(32767,false));
  EXPECT_TRUE(DeviceExecutionBackend::eligible(32768,false));
  EXPECT_FALSE(DeviceExecutionBackend::eligible(1u<<20,false));
}

TEST(DeviceField, BorrowedPointersNeverRetained) {
  double x[24]={},f[24]={};
  MarcoStridedSlice in{x,0,1,24},out{f,0,1,24};
  MarcoRangeKernelDesc d{MARCO_RANGE_RESIDUAL|MARCO_RANGE_SEPARABLE_RHS,
      3,{1,-2,0},{3,1,4},{1,1,1},&in,1,&out,1,x};
  TerminalField capture;
  ASSERT_TRUE(capture.observe(d));
  EXPECT_TRUE(capture.matches({2,3,4}));
  EXPECT_FALSE(capture.matches({3,2,4}));
  EXPECT_EQ(nullptr,capture.box.inputs);
  EXPECT_EQ(nullptr,capture.box.outputs);
  EXPECT_EQ(nullptr,capture.box.auxConstTable);
  EXPECT_FALSE(capture.observe(d));
  EXPECT_FALSE(capture.matches({2,3,4}));
  d.roleFlags=MARCO_RANGE_RESIDUAL;
  EXPECT_FALSE(TerminalField{}.observe(d));
  d.roleFlags=MARCO_RANGE_JACOBIAN_COLOR|MARCO_RANGE_SEPARABLE_RHS;
  EXPECT_FALSE(TerminalField{}.observe(d));
  d.roleFlags=MARCO_RANGE_RESIDUAL|MARCO_RANGE_SEPARABLE_RHS;
  out.data=x;
  EXPECT_FALSE(TerminalField{}.observe(d));
  out.data=f;
  d.step[1]=2;
  EXPECT_FALSE(TerminalField{}.observe(d));
}

TEST(DeviceField, MissingLeaseAndOverflowBeforeAllocation) {
  DeviceField f;
  EXPECT_FALSE(f.allocate(32,32));
  f.proof.size=32;
  EXPECT_FALSE(f.allocate(32,33));
  EXPECT_FALSE(f.allocate(-1,32));
  EXPECT_FALSE(f.allocate(32,0));
  f.proof.size=1<<19;
  EXPECT_FALSE(f.allocate(1<<19,32));
  EXPECT_TRUE(f.col.empty());
}

TEST(DeviceField, PreserveOrderedTermsAndDiagonal) {
  DeviceField f;
  f.proof.size=3;
  ASSERT_TRUE(f.allocate(3,4));
  f.col={0,1,2,1,0,0,2,2,1,0,1,2};
  f.a[4]=1.e-270;
  f.q[6]=-3.;
  f.q[7]=2.;
  ASSERT_TRUE(f.complete());
  f.pack();
  ASSERT_TRUE(f.complete());
  EXPECT_EQ(3,f.width);
  EXPECT_EQ((std::vector<int>{0,1,2,2,0,2,0,2,2}),f.col);
  EXPECT_EQ(f.a[4],1.e-270);
  EXPECT_EQ(f.q[3],-3.);
  EXPECT_EQ(f.q[7],2.);
}

TEST(DeviceField, CollocationStageAndIntegrationMoments) {
  constexpr resident::Collocation form{};
  for(int k=0;k<8;++k) {
    double end=0;
    for(int j=0;j<4;++j) end+=form.b[j]*std::pow(form.c[j],k);
    EXPECT_NEAR(1./(k+1),end,1.e-14);
    if (k>=4) continue;
    for(int i=0;i<4;++i) {
      double row=0;
      for(int j=0;j<4;++j) row+=form.G[i][j]*std::pow(form.c[j],k);
      EXPECT_NEAR(std::pow(form.c[i],k+1)/(k+1),row,1.e-14);
    }
  }
}

TEST(DeviceField, HalfStepsAreRelativeToTheirOwnLeftEndpoint) {
  constexpr resident::Collocation form{};
  constexpr resident::HalfStep half{};
  for(int power=1;power<=4;++power) {
    for(int side=0;side<2;++side) {
      const double shift=side?std::pow(0.5,power):0.;
      for(int i=0;i<4;++i) {
        double guess=0;
        for(int j=0;j<4;++j)
          guess+=half.w[side][i][j]*std::pow(form.c[j],power);
        EXPECT_NEAR(guess-shift,
                    std::pow((side+form.c[i])*0.5,power)-shift,2.e-14);
      }
    }
  }
}

TEST(DeviceField, EndpointDifferencesPredictIncrementOnly) {
  constexpr resident::Collocation form{};
  constexpr resident::Advance advance{};
  for(int depth=1;depth<=4;++depth) {
    double diff[4]{};
    auto val=[&](double t){return 3.+std::pow(t,depth);};
    for(int t=1;t<=depth;++t) {
      double d=val(t)-val(t-1);
      for(double &prev:diff) {
        double old=prev;
        prev=d;
        d-=old;
      }
    }
    for(int i=0;i<4;++i) {
      double x=0.;
      for(int j=0;j<depth;++j) x+=advance.w[i][j]*diff[j];
      EXPECT_NEAR(x,val(depth+form.c[i])-val(depth),1.e-12);
    }
  }
}

TEST(DeviceField, RequiresKnownCoResidenceAndBoundedCounter) {
  using resident::cooperativeGrid;
  EXPECT_EQ(cooperativeGrid(32,4,12),32);
  EXPECT_EQ(cooperativeGrid(96,4,12),48);
  EXPECT_EQ(cooperativeGrid(97,4,12),0);
  EXPECT_EQ(cooperativeGrid(32,0,40),0);
  EXPECT_EQ(cooperativeGrid(32,4,0),0);
  EXPECT_EQ(cooperativeGrid(0,1,1),0);
  constexpr int big=std::numeric_limits<int>::max();
  EXPECT_EQ(cooperativeGrid(big,big,big),0);
}

TEST(DeviceField, DirectionAndTimeErrorsAreNotTolerated) {
  DeviceField f;
  f.proof.size=2;
  ASSERT_TRUE(f.allocate(2,2));
  EXPECT_FALSE(f.allocate(2,2));
  f.col={0,1,1,0}; f.a={1.,2.,3.,4.};
  f.q={-1.,0.,0.,0.25}; f.d={2.,0.}; f.c={0.,4.};
  ASSERT_TRUE(f.complete());
  double y[]={1.,2.},yp[]={1.,-2.},r[]={5.5,14.25};
  double eps=0;
  EXPECT_TRUE(f.validate(0.25,y,yp,r,eps));
  EXPECT_FALSE(f.validate(0.26,y,yp,r,eps));
  f.col[3]=2;
  EXPECT_FALSE(f.complete());
  f.col[3]=0;
  f.a[0]=std::numeric_limits<double>::infinity();
  EXPECT_FALSE(f.complete());
  EXPECT_FALSE(f.validate(.25,y,yp,r,eps));
}
} // namespace
} // namespace marco::runtime::sundials::ida
