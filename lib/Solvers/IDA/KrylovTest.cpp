#include "KrylovFactor.h"
#include "KrylovVectors.h"
#include <nvector/nvector_serial.h>
#include <cmath>
#include "StructuredDomain.h"
#include "StructuredColoring.h"
#include "ColorStream.h"
#include "gtest/gtest.h"
#include <limits>

namespace marco::runtime::sundials::ida {
namespace {
#if SUNDIALS_VERSION_MAJOR>=6
TEST(IterativeLinearSolve, VectorLeaseRejectsPartialAndDuplicateOwnership) {
  SUNContext ctx=nullptr;
  ASSERT_EQ(0,SUNContext_Create(nullptr,&ctx));
  N_Vector v=N_VNew_Serial(17,ctx);
  ASSERT_TRUE(v);
  EXPECT_FALSE(vectors::bind({&v,&v,&v,&v},2));
  EXPECT_FALSE(vectors::bind({&v,nullptr,&v,&v},2));
  EXPECT_EQ(N_VGetVectorID(v),SUNDIALS_NVEC_SERIAL);
  N_VDestroy(v);
  SUNContext_Free(&ctx);
}

TEST(IterativeLinearSolve, CloneAndReductionOrderForWorkerCounts) {
  SUNContext ctx=nullptr;
  ASSERT_EQ(0,SUNContext_Create(nullptr,&ctx));
  std::array<double,5> reference{};
  for (unsigned workers:{1u,4u,8u}) {
    std::array<N_Vector,4> v;
    constexpr int n=16387;
    for(auto &item:v) {
      item=N_VNew_Serial(n,ctx);
      ASSERT_TRUE(item);
    }
    std::array<N_Vector*,4> args{&v[0],&v[1],&v[2],&v[3]};
    auto *start=N_VGetArrayPointer(v[0]);
    EXPECT_FALSE(vectors::bind(args,0));
    EXPECT_FALSE(vectors::bind(args,9));
    const bool available=vectors::available();
    EXPECT_EQ(available,vectors::bind(args,workers));
    EXPECT_EQ(N_VGetArrayPointer(v[0]),start);
    EXPECT_EQ(N_VGetVectorID(v[0]),available?SUNDIALS_NVEC_OPENMP:SUNDIALS_NVEC_SERIAL);
    auto copy=N_VClone(v[0]);
    ASSERT_TRUE(copy);
    EXPECT_EQ(copy->ops->nvdotprod,v[0]->ops->nvdotprod);
    EXPECT_EQ(copy->ops->nvwrmsnorm,v[0]->ops->nvwrmsnorm);
    auto *w=N_VGetArrayPointer(v[1]);
    auto *mask=N_VGetArrayPointer(v[2]);
    double test=0.;
    for(int i=0;i<n;++i) {
      start[i]=1./(i+3)-0.0001;
      w[i]=2.+double(i%7);
      mask[i]=(i%3)?0.:1.;
      if(mask[i]>0)test+=(start[i]*w[i])*(start[i]*w[i]);
    }
    N_VScale(1,v[0],copy);
    std::array<double,5> current{N_VDotProd(copy,v[1]),N_VWrmsNorm(v[0],v[1]),
                                N_VWrmsNormMask(copy,v[1],v[2]),
                                N_VWL2Norm(v[0],v[1]),N_VL1Norm(v[0])};
    EXPECT_NEAR(current[2],std::sqrt(test/n),1.e-13);
    if(workers==1)reference=current;
    else EXPECT_EQ(reference,current);
    N_VDestroy(copy);
    for(auto item:v) N_VDestroy(item);
  }
  SUNContext_Free(&ctx);
}
#endif


TEST(IterativeLinearSolve, StreamUsesPhysicalColumnsAndReleasesEverySeed) {
  structured::Coloring shape{{2,5,0},2};
  structured::ColorStream stream;
  uint64_t charge=0;
  EXPECT_FALSE(stream.prime(shape,10,[&](auto w,auto bytes){
    charge=w;
    return bytes<10*sizeof(double);
  }));
  EXPECT_EQ(charge,stream.work(10));
  ASSERT_FALSE(stream.ready());
  ASSERT_TRUE(stream.prime(shape,10,[](auto,auto){return true;}));
  KrylovFactor::Rows rows(10);
  for (int i=0;i<10;++i){
    uint32_t mask=0;
    for (int col : {i,i<5?i+5:i-5}){
      ASSERT_TRUE(stream.insert(col,mask));
      ASSERT_TRUE(stream.ready());
      rows[i].push_back({col,0});
    }
  }
  std::vector<double> x(10),y(10);
  EXPECT_EQ(stream.apply(rows,x,y,[&](double* output,bool){
    for (int i=0;i<10;++i)output[i]=-.25*x[i]+.5*x[i<5?i+5:i-5];
    return 0;
  }),0);
  for (int i=0;i<10;++i) {
    EXPECT_EQ(rows[i][0].second,-.25);
    EXPECT_EQ(rows[i][1].second,.5);
    EXPECT_EQ(x[i],0.);
  }
  EXPECT_EQ(stream.apply(rows,x,y,[](double*,bool){return 1;}),1);
  for(double seed:x)EXPECT_EQ(seed,0.);
  uint32_t mask=0;
  EXPECT_FALSE(stream.insert(10,mask));
  ASSERT_TRUE(stream.insert(1,mask));
  ASSERT_TRUE(stream.insert(1,mask));
  EXPECT_FALSE(stream.ready());
}

TEST(IterativeLinearSolve, StreamRefusesAliasedColours) {
  structured::Coloring shape{{2,9,0},2};
  structured::ColorStream stream;
  ASSERT_TRUE(stream.prime(shape,18,[](auto,auto){return true;}));
  uint32_t mask=0;
  ASSERT_TRUE(stream.insert(2,mask));
  ASSERT_TRUE(stream.insert(5,mask));
  EXPECT_FALSE(stream.ready());
}

TEST(IterativeLinearSolve, ParseExactNamesAndCompatibility) {
  EXPECT_TRUE(LinearOptions::parse("auto",""));
  EXPECT_TRUE(LinearOptions::parse("klu","none"));
  EXPECT_TRUE(LinearOptions::parse("spgmr","block-jacobi"));
  EXPECT_TRUE(LinearOptions::parse("spbcgs","ilu0"));
  EXPECT_FALSE(LinearOptions::parse("sp","jacobi"));
  EXPECT_FALSE(LinearOptions::parse("klu","jacobi"));
  EXPECT_FALSE(LinearOptions::parse("spgmr","ilu"));
}

TEST(IterativeLinearSolve, LocalPermutationAndFailureInvalidation) {
  // F and J order are [row1,row2,row0], state order is x0,x1,x2.
  // 真行序与列序不同。该三对角矩阵不产生额外填充，ILU(0) 为精确解。
  const KrylovFactor::Rows rows={{{0,-1},{1,4},{2,-1}},
                                 {{1,-1},{2,4}},{{0,4},{1,-1}}};
  ThreadPool pool;
  for (auto kind:{Conditioning::Diagonal, Conditioning::Block,
                  Conditioning::Incomplete}) {
    KrylovFactor p;
    p.allocate(kind,3,7,3);
    double value[]={4,10,2};
    ASSERT_EQ(-1,p.solve(pool,value,value));
    ASSERT_TRUE(p.factor(rows));
    ASSERT_EQ(3u,p.moved());
    ASSERT_EQ(0,p.solve(pool,value,value));
    if (kind==Conditioning::Diagonal) {
      EXPECT_EQ(.5,value[0]); EXPECT_EQ(1.,value[1]); EXPECT_EQ(2.5,value[2]);
    } else {
      for (unsigned i=0;i<3;++i) EXPECT_NEAR(i+1.,value[i],1e-14);
    }
    auto bad=rows;
    bad[1][0].second=std::numeric_limits<double>::quiet_NaN();
    EXPECT_FALSE(p.factor(bad));
    EXPECT_EQ(-1,p.solve(pool,value,value));
    EXPECT_TRUE(p.factor(rows));
    bad[1].clear();
    EXPECT_FALSE(p.factor(bad));
    EXPECT_EQ(-1,p.solve(pool,value,value));
  }
}

TEST(IterativeLinearSolve, ResetBlockWidthAndNumericalValidity) {
  ThreadPool pool;
  KrylovFactor p;
  double b[5]={1,2,3,4,5};
  p.allocate(Conditioning::Block,3,3,3);
  ASSERT_TRUE(p.factor({{{0,1}},{{1,1}},{{2,1}}}));
  p.allocate(Conditioning::Diagonal,5,5,5);
  EXPECT_EQ(-1,p.solve(pool,b,b));
  ASSERT_TRUE(p.factorDiagonal({1,2,3,4,5}));
  ASSERT_EQ(0,p.solve(pool,b,b));
  for (double value:b) EXPECT_EQ(1.,value);
}

TEST(IterativeLinearSolve, SingularAndDamagedProjection) {
  ThreadPool pool;
  KrylovFactor p;
  p.allocate(Conditioning::Diagonal,3,3,3);
  double b[]={3,8,-6};
  ASSERT_TRUE(p.factorDiagonal({1,2,-3}));
  ASSERT_EQ(0,p.solve(pool,b,b));
  EXPECT_EQ(2.,b[2]);
  EXPECT_FALSE(p.factorDiagonal({0,2,3}));
  EXPECT_EQ(-1,p.solve(pool,b,b));
  EXPECT_FALSE(p.factorDiagonal({1,2}));
  EXPECT_FALSE(p.factor({{{0,4}},{{3,2}},{{2,-6}}}));
  structured::Coloring grid{{2,5,0},2};
  KrylovFactor::Rows rows(10);
  std::vector<uint8_t> group;
  for (unsigned i=0;i<10;++i) {
    rows[i].emplace_back(i,1.);
    rows[i].emplace_back((i+5)%10,.2);
  }
  ASSERT_EQ(structured::Coloring::Ready,grid.isolate(rows,group));
  const auto previous=group;
  rows[1].emplace_back(3,1.);
  EXPECT_EQ(structured::Coloring::Miss,grid.isolate(rows,group));
  EXPECT_EQ(previous,group);
  rows[1].back().first=1;
  EXPECT_EQ(structured::Coloring::Invalid,grid.isolate(rows,group));
  rows[1].back().first=-1;
  EXPECT_EQ(structured::Coloring::Invalid,grid.isolate(rows,group));
}

TEST(IterativeLinearSolve, RegionInterfacesAreNotInferredFromDimensions) {
  using namespace structured;
  MarcoRangeKernelDesc d{MARCO_RANGE_RESIDUAL,2,{-2,1},{6,9},{2,1},
                         nullptr,0,nullptr,0,nullptr};
  std::array<int64_t,3> axes{};
  int64_t n=0;
  ASSERT_TRUE(StructuredDomain{d}.extents(n,&axes));
  EXPECT_EQ(4,axes[0]); EXPECT_EQ(8,axes[1]); EXPECT_EQ(32,n);
  FieldSite unknown;
  EXPECT_TRUE(unknown.valid(d.rank));
  EXPECT_EQ(Placement::Unspecified,unknown.location);
  FieldSite node{Placement::Node,0,0,1,17,1};
  FieldSite face{Placement::Face,0,1,0,17,-1};
  EXPECT_TRUE(node.valid(2)); EXPECT_TRUE(face.valid(1));
  EXPECT_TRUE(node.opposed(face));
  face.axis=2;
  EXPECT_FALSE(face.valid(1));
  node.high=8;
  EXPECT_FALSE(node.valid(2));
  face.interfaceId=18;
  EXPECT_FALSE(node.opposed(face));
}
} // namespace
} // namespace marco::runtime::sundials::ida
