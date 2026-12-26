#include "StructuredKernelRegistry.h"
#include "StructuredColoring.h"
#include "StructuredInvocation.h"
#include "../SolverTiles.h"
#include "marco/Runtime/Multithreading/Options.h"
#include <atomic>
#include "gtest/gtest.h"
#include <limits>

namespace marco::runtime::sundials::ida::structured {
namespace {
int tile(double, const MarcoRangeKernelDesc *d, int64_t b, int64_t e, void *arg) {
  ++*static_cast<int *>(arg);
  const auto &x=d->inputs[0], &y=d->outputs[0];
  for (auto i=b;i<e;++i) y.data[y.offset+i*y.stride]=-x.data[x.offset+i*x.stride];
  return 0;
}
TEST(StructuredKernel, InvocationLifetimeAndHalo) {
  Frame a, b;
  a.values.resize(64);
  b.values.resize(32);
  ThreadPool pool;
  EXPECT_EQ(nullptr, marcoIDABorrowFrame(1));
  EXPECT_EQ(-1, marcoIDAFrameStatus());
  Invocation first(a, pool);
  EXPECT_EQ(nullptr, marcoIDABorrowFrame(65));
  EXPECT_EQ(a.values.data(), marcoIDABorrowFrame(64));
  {
    Invocation second(b, pool);
    EXPECT_EQ(b.values.data(), marcoIDABorrowFrame(32));
    marcoIDAExecuteTiles(nullptr, nullptr, 0., 0);
    EXPECT_EQ(-1, marcoIDAFrameStatus());
  }
  EXPECT_EQ(0, marcoIDAFrameStatus());
  double halo[3]{}, target[12]{};
  MarcoStridedSlice in{halo,0,1,3}, out{target,0,1,12};
  MarcoRangeKernelDesc d{MARCO_RANGE_RESIDUAL,2,{1,0},{4,4},{1,1},&in,1,&out,1,nullptr};
  auto kernel=[](double,const MarcoRangeKernelDesc *d,int64_t l,int64_t u,void *)->int32_t {
    for (int64_t i=l;i<u;++i) d->outputs->data[i]=d->inputs->data[i/4]+1;
    return 0;
  };
  marcoIDAExecuteTiles(kernel, &d, 1., 5);
  EXPECT_EQ(0, marcoIDAFrameStatus());
  for (auto x:target) EXPECT_EQ(1, x);
  in.data = target+1;
  marcoIDAExecuteTiles(kernel, &d, 1., 5);
  EXPECT_EQ(-1, marcoIDAFrameStatus());
}

TEST(StructuredKernel, CheckActualRowsBeforeUsingGridColors) {
  Coloring field{{8,8,8},3};
  struct Plan {
    std::vector<std::vector<uint64_t>> colors;
    std::vector<std::vector<std::pair<uint64_t,uint64_t>>> scatter;
  } plan;
  using Row = std::vector<std::pair<int64_t,double>>;
  std::vector<Row> rows(512);
  for (int i=0; i<512; ++i) {
    rows[i].emplace_back(i,0.);
    for (int delta:{1,8,64}) {
      int x=(i/delta)%8;
      if (x) rows[i].emplace_back(i-delta,0.);
      if (x<7) rows[i].emplace_back(i+delta,0.);
      if (x>1) rows[i].emplace_back(i-delta*x,0.);
      if (x<6) rows[i].emplace_back(i+delta*(7-x),0.);
    }
  }
  auto attempt=[&](uint64_t work) {
    uint64_t bytes=1000000;
    auto pay=[&](uint64_t w,uint64_t b) {
      if (w>work || b>bytes) return false;
      work-=w; bytes-=b; return true;
    };
    return field.prepare(rows,plan,pay,work,bytes);
  };
  ASSERT_EQ(Coloring::Miss,attempt(1));
  ASSERT_TRUE(plan.colors.empty());
  ASSERT_EQ(Coloring::Ready,attempt(12000));
  for (unsigned s=0;s<plan.scatter.size();++s)
    for (auto [r,k]:plan.scatter[s])
      ASSERT_EQ(s,field.group(rows[r][k].first));
  auto prior=plan.scatter;
  rows[0].emplace_back(4,1.); // Interior residue collides with column 1.
  EXPECT_EQ(Coloring::Miss,attempt(12000));
  EXPECT_EQ(prior,plan.scatter);
  rows[0].back().first=512;
  EXPECT_EQ(Coloring::Invalid,attempt(12000));
  EXPECT_EQ(prior,plan.scatter);
}

TEST(StructuredKernel, BoxAndSplit) {
  double x[24]{},y[12]{};
  for(int i=0;i<24;++i)x[i]=i+1;
  MarcoStridedSlice in{x,1,2,24}, out{y,0,1,12};
  MarcoRangeKernelDesc d{MARCO_RANGE_RESIDUAL,3,{-3,1,0},{1,7,2},{2,2,1},&in,1,&out,1,nullptr};
  int calls=0;
  for (int rank=1;rank<=3;++rank) {
    d.rank=rank;
    int64_t n=0;
    ASSERT_TRUE(volume(d,n));
    EXPECT_EQ(n,rank==1?2:(rank==2?6:12));
    ASSERT_EQ(0,execute(tile,d,0,0,n/2,&calls));
    ASSERT_EQ(0,execute(tile,d,0,n/2,n,&calls));
    EXPECT_EQ(0,execute(tile,d,0,n,n,&calls));
    for(int i=0;i<n;++i) EXPECT_EQ(y[i],-2*(i+1));
  }
  EXPECT_EQ(6,calls);
  EXPECT_NE(0,execute(tile,d,0,0,13,&calls));
  EXPECT_NE(0,execute(tile,d,0,-1,2,&calls));
  in.extent=23;
  EXPECT_NE(0,execute(tile,d,0,0,12,&calls));
  in.extent=24;
  out.data=x;
  EXPECT_NE(0,execute(tile,d,0,0,12,&calls));
  out.data=y;
  d.step[0]=0;
  EXPECT_FALSE(valid(d,0,1));
  d.step[0]=1; d.lower[0]=INT64_MIN; d.upper[0]=INT64_MAX;
  EXPECT_FALSE(valid(d,0,1));
  d.rank=4;
  EXPECT_FALSE(valid(d,0,1));
  EXPECT_EQ(6,calls);
}
TEST(StructuredKernel, PropagateFailure) {
  double z[2]{};
  MarcoStridedSlice out{z,0,1,2};
  MarcoRangeKernelDesc d{MARCO_RANGE_C2_RECOVER,1,{0},{2},{1},nullptr,0,&out,1,nullptr};
  EXPECT_EQ(73,execute([](double,const MarcoRangeKernelDesc *,int64_t,int64_t,void *) {
    return int32_t(73);
  },d,0,0,2));
  EXPECT_EQ(-1,execute(nullptr,d,0,0,2));
}
TEST(StructuredKernel, KeepFamilyAndPhysicalHoles) {
  auto diff=[](double,const MarcoRangeKernelDesc *d,int64_t b,int64_t e,void *) -> int32_t {
    for(auto i=b;i<e;++i) d->outputs[0].data[i]=d->inputs[0].data[i]-d->inputs[1].data[i];
    return 0;
  };
  auto copy=[](double,const MarcoRangeKernelDesc *d,int64_t b,int64_t e,void *) -> int32_t {
    for(auto i=b;i<e;++i) d->outputs[0].data[i]=d->inputs[0].data[i];
    return 0;
  };
  Family a{10,11,diff,copy},other{10,11,diff,copy};
  Lane lanes[]={{&a,0,5},{&a,1,6},{&other,2,7},{&other,4,8},{}};
  structured::Run runs[5]{};
  plan(lanes,5,runs);
  ASSERT_EQ(2u,runs[0].length);
  ASSERT_EQ(1u,runs[2].length);
  EXPECT_EQ(0u,runs[4].length);
  double v[]={1,5,7,1,3,8,2,4,6}, out[3]={0,0,91};
  EXPECT_EQ(0,dispatch(runs[0],MARCO_RANGE_RESIDUAL,0,v,out,2));
  EXPECT_EQ(7,out[0]); EXPECT_EQ(-3,out[1]); EXPECT_EQ(91,out[2]);
  EXPECT_NE(0,dispatch(runs[0],MARCO_RANGE_RESIDUAL,0,v,out,3));
  EXPECT_NE(0,dispatch(runs[0],MARCO_RANGE_RESIDUAL,0,v,v,2));
  structured::Run r[2]{};
  planCopy(r[1],nullptr,lanes[1],6,nullptr);
  planCopy(r[0],r+1,lanes[0],5,lanes+1);
  EXPECT_EQ(2u,r[0].length);
  EXPECT_EQ(0,dispatch(r[0],MARCO_RANGE_C2_RECOVER,0,v,v+5,2));
  EXPECT_EQ(1,v[5]); EXPECT_EQ(5,v[6]);
  planCopy(r[0],r+1,lanes[0],0,lanes+1);
  EXPECT_EQ(1u,r[0].length);
}
TEST(StructuredKernel, DisjointTilesAndOrderedFailure) {
#ifdef THREADS_ENABLE
  auto &options=marco::runtime::multithreading::multithreadingOptions();
  auto saved=options;
  options.enableMultithreading=true;
  options.numOfThreads=8;
  ThreadPool pool;
  options=saved;
#else
  ThreadPool pool;
#endif
  constexpr unsigned count = 8 * 16384 + 7;
  auto copy=[](double,const MarcoRangeKernelDesc *d,int64_t lo,int64_t hi,void *) -> int32_t {
    for (auto i=lo;i<hi;++i) d->outputs[0].data[i]=d->inputs[0].data[i];
    // The first error follows logical tile order even if a later one wins a race.
    return lo==0 && hi<d->upper[0] ? 27 : (lo ? 14 : 0);
  };
  std::vector<double> x(count), y(count, -1);
  for (unsigned i=0;i<count;++i) x[i]=i;
  structured::Run run{count,0,0,0,copy};
  const unsigned p=tiles::capacity(&pool);
  EXPECT_EQ(p==1?0:27, dispatch(run,MARCO_RANGE_C2_RECOVER,0,x.data(),y.data(),count,&pool));
  EXPECT_EQ(x,y);
  EXPECT_EQ(-1,dispatch(run,MARCO_RANGE_C2_RECOVER,0,x.data(),x.data(),count,&pool));
  EXPECT_EQ(0,dispatch(run,MARCO_RANGE_C2_RECOVER,0,x.data(),y.data(),224,&pool));
#ifdef THREADS_ENABLE
  ASSERT_EQ(8u,p);
  // No mutable model objects are visible to these tasks. Check rounding,
  // exception transport, real worker participation and complete joining.
  auto caller=std::this_thread::get_id();
  std::atomic<unsigned> other{0};
  const auto rounding=std::fegetround();
  ASSERT_EQ(0,std::fesetround(FE_DOWNWARD));
  int result=tiles::run(pool,p,count,[&](unsigned, uint64_t lo, uint64_t hi) {
    if(std::this_thread::get_id()!=caller) ++other;
    return lo<hi && std::fegetround()==FE_DOWNWARD ? 0 : 1;
  });
  EXPECT_EQ(0,std::fesetround(rounding));
  EXPECT_EQ(0,result);
  EXPECT_EQ(7u,other.load());
  EXPECT_THROW(tiles::run(pool,p,count,[](unsigned id,uint64_t,uint64_t) {
    if(id==3) throw std::runtime_error("tile");
    return 0;
  }),std::runtime_error);
#else
  EXPECT_EQ(1u,p);
#endif
}
} // namespace
} // namespace marco::runtime::sundials::ida::structured
