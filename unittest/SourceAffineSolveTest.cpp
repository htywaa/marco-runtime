#include "../lib/Solvers/IDA/SourceAffineSolve.h"
#include "marco/Runtime/Solvers/IDA/AlgebraicExecution.h"
#include "marco/Runtime/Solvers/IDA/Instance.h"
#include "gtest/gtest.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

using namespace marco::runtime::sundials::ida;
namespace {
struct AffineVectors {
#if SUNDIALS_VERSION_MAJOR >= 6
  SUNContext context{nullptr};
#endif
  N_Vector point{nullptr};
  bool initialize(uint64_t size) {
#if SUNDIALS_VERSION_MAJOR >= 6
    if (SUNContext_Create(nullptr,&context)) return false;
    point=N_VNew_Serial(size,context);
#else
    point=N_VNew_Serial(size);
#endif
    return point;
  }
  ~AffineVectors() {
    if (point) N_VDestroy(point);
#if SUNDIALS_VERSION_MAJOR >= 6
    if (context) SUNContext_Free(&context);
#endif
  }
};
struct AffineLedger {
  uint64_t remaining=1000000, charged=0;
  bool exhausted=false;
  bool operator()(uint64_t work,uint64_t bytes) {
    if (exhausted || work>remaining || bytes>remaining-work) {
      exhausted=true; return false;
    }
    remaining-=work+bytes; charged+=work+bytes; return true;
  }
};
}

TEST(SourceAffineSolve, DirectNonUnitBlockPreservesExternalValues) {
  AffineVectors vectors; ASSERT_TRUE(vectors.initialize(3));
  double *point=N_VGetArrayPointer(vectors.point);
  point[0]=9;point[1]=2;point[2]=-8;
  AffineLedger ledger;
  std::string error;
  unsigned calls=0;
  auto block=SourceAffineSolve::create({3,7,{0,2},{0,2,4},{0,1,0,1},32},
      [&](double,const double *input,double *a,double *b) {
        ++calls;
        a[0]=2;a[1]=1;a[2]=-3;a[3]=4;
        b[0]=2*input[1]+1;b[1]=input[1]-3;return 0;
      },std::ref(ledger),error);
  ASSERT_TRUE(block) << error;
  SourceAffineSolve::Trial trial{.01,7,1,0};
  ASSERT_TRUE(block->solve(trial,vectors.point)) << block->error();
  EXPECT_NEAR(point[0],21./11,1e-14);
  EXPECT_DOUBLE_EQ(point[1],2);
  EXPECT_NEAR(point[2],13./11,1e-14);
  EXPECT_NEAR(2*point[0]+point[2]-5,0,1e-14);
  EXPECT_NEAR(-3*point[0]+4*point[2]+1,0,1e-14);
  EXPECT_EQ(calls,1u);
  EXPECT_TRUE(block->isCurrent(trial,vectors.point));
  EXPECT_FALSE(block->isCurrent({.01,7,1,1},vectors.point));
  EXPECT_FALSE(block->isCurrent({.01,8,1,0},vectors.point));
  point[1]=3;
  EXPECT_FALSE(block->isCurrent(trial,vectors.point));
  trial.generation=2;
  ASSERT_TRUE(block->solve(trial,vectors.point)) << block->error();
  EXPECT_NEAR(2*point[0]+point[2]-7,0,1e-14);
  EXPECT_NEAR(-3*point[0]+4*point[2],0,1e-14);
  EXPECT_EQ(calls,2u);
  EXPECT_GT(ledger.charged,0u);
}

TEST(SourceAffineSolve, WeakRateIsActuallySolvedInsteadOfExempted) {
  AffineVectors vectors; ASSERT_TRUE(vectors.initialize(2));
  double *point=N_VGetArrayPointer(vectors.point);
  point[0]=1e-8;point[1]=2;
  AffineLedger ledger;std::string error;
  auto block=SourceAffineSolve::create({2,0,{0},{0,1},{0},8},
      [](double,const double *p,double *a,double *b) {
        a[0]=1e-8;b[0]=-(p[1]-2);return 0;
      },std::ref(ledger),error);
  ASSERT_TRUE(block) << error;
  ASSERT_TRUE(block->solve({0,0,1,0},vectors.point)) << block->error();
  EXPECT_DOUBLE_EQ(point[0],0);EXPECT_DOUBLE_EQ(point[1],2);
}

TEST(SourceAffineSolve, FixedRoleEdgesKeepOriginalJacobianVerification) {
  AffineVectors vectors; ASSERT_TRUE(vectors.initialize(4));
  double *point=N_VGetArrayPointer(vectors.point);
  point[0]=9;point[1]=8;point[2]=7;point[3]=2;
  AffineLedger ledger;std::string error;bool wrongJacobian=false;
  // Original IDA y/y' union contains (row0,col2); the source plan proves
  // that read is fixed y, not the col2 rate. No sample establishes this fact.
  // 中文：保留原CSR，只按源角色证明排除执行边，每次仍核验该J项。
  SourceAffineSolve::Layout layout{4,0,{0,1,2},{0,2,3,4},{0,2,1,2},8,
      {{0,0,1},{1,1,1},{2,2,1}},{1}};
  auto block=SourceAffineSolve::create(layout,
      [&](double,const double *p,double *a,double *b) {
        a[0]=1;a[1]=wrongJacobian?1:0;a[2]=1;a[3]=1;
        b[0]=p[3];b[1]=3;b[2]=0;return 0;
      },std::ref(ledger),error);
  ASSERT_TRUE(block)<<error;
  ASSERT_TRUE(block->solve({0,0,1,0},vectors.point))<<block->error();
  EXPECT_DOUBLE_EQ(point[0],2);EXPECT_DOUBLE_EQ(point[1],3);
  EXPECT_DOUBLE_EQ(point[2],0);EXPECT_DOUBLE_EQ(point[3],2);
  wrongJacobian=true;
  const std::vector<double> entry(point,point+4);
  EXPECT_FALSE(block->solve({0,0,2,0},vectors.point));
  EXPECT_NE(block->error().find("contradicts fixed-role"),std::string::npos);
  EXPECT_EQ(std::memcmp(entry.data(),point,4*sizeof(double)),0);
  EXPECT_FALSE(block->isCurrent({0,0,2,0},vectors.point));
}

TEST(SourceAffineSolve, SharedDefinitionsRetainFullRowsAndOnlySolveFeedback) {
  AffineVectors vectors;ASSERT_TRUE(vectors.initialize(4));
  auto *p=N_VGetArrayPointer(vectors.point);p[0]=7;p[1]=3;p[2]=1;p[3]=2;
  SourceAffineSolve::Layout layout{4,9,{0,1,2},{0,2,4,6},{0,1,0,1,0,2},12,
                                  {{0,0,1},{2,2,1}}};
  AffineLedger ledger;std::string error;unsigned calls=0;bool wrongDiagonal=false;
  auto source=[&](double,const double *point,double *a,double *b) {
    ++calls;a[0]=wrongDiagonal?2:1;a[1]=-2;a[2]=-3;a[3]=4;a[4]=-1;a[5]=1;
    b[0]=3;b[1]=-1;b[2]=point[3];return 0;
  };
  auto system=SourceAffineSolve::create(layout,source,std::ref(ledger),error);
  ASSERT_TRUE(system)<<error;
  SourceAffineSolve::Trial trial{.01,9,1,0};
  ASSERT_TRUE(system->solve(trial,vectors.point))<<system->error();
  EXPECT_DOUBLE_EQ(p[0],-5);EXPECT_DOUBLE_EQ(p[1],-4);
  EXPECT_DOUBLE_EQ(p[2],-3);EXPECT_DOUBLE_EQ(p[3],2);
  EXPECT_EQ(calls,1u);
  ASSERT_TRUE(system->validateRecovered(trial,vectors.point));
  EXPECT_EQ(calls,1u); // validation neither reevaluates source nor resolves.
  p[2]+=1e-3;
  EXPECT_FALSE(system->validateRecovered(trial,vectors.point));
  wrongDiagonal=true;trial.generation=2;
  const std::vector<double> before(p,p+4);
  EXPECT_FALSE(system->solve(trial,vectors.point));
  EXPECT_EQ(std::vector<double>(p,p+4),before);
  std::reverse(layout.definitions.begin(),layout.definitions.end());
  EXPECT_FALSE(SourceAffineSolve::create(layout,source,std::ref(ledger),error));
}

TEST(SourceAffineSolve, CompleteDefinitionViewNeedsNoArtificialFeedback) {
  AffineVectors vectors;ASSERT_TRUE(vectors.initialize(2));
  auto *p=N_VGetArrayPointer(vectors.point);p[0]=8;p[1]=9;
  AffineLedger ledger;std::string error;
  auto system=SourceAffineSolve::create({2,0,{0,1},{0,1,3},{0,0,1},8,{{0,0,1},{1,1,1}}},
      [](double,const double *,double *a,double *b) {
        a[0]=1;a[1]=-2;a[2]=1;b[0]=3;b[1]=4;return 0;
      },std::ref(ledger),error);
  ASSERT_TRUE(system)<<error;
  ASSERT_TRUE(system->solve({0,0,1,0},vectors.point))<<system->error();
  EXPECT_DOUBLE_EQ(p[0],3);EXPECT_DOUBLE_EQ(p[1],10);
}

// Defensive ABI binding tests; normal .mo tests separately exercise the
// generated descriptors, exact maps, copied lifetime and publication consumer.
// 中文：手工注册只验证ABI防御；产品可达性由正常源实际发布另验。
TEST(SourceAffineSolve, RegistrationVersionsRejectInvalidAndStickyBindings) {
  for (unsigned version: {1u,2u,3u}) {
    IDAInstance owner;
    uint64_t dimensions[]{2};int64_t range[]{3,5};
    auto get=+[](const uint64_t *){return 0.0;};
    auto set=+[](double,const uint64_t *){};
    uint64_t variable=owner.addStateVariable(1,dimensions,get,set,get,set,"x");
    uint64_t equation=owner.addEquation(range,1,"der(x)=0");uint8_t rate=1;
    owner.setResidualFunction(equation,+[](double,const int64_t *){return 0.0;});
    MarcoIDAPublicationAffineV1 v1{1,sizeof(v1),1,1,&variable,&equation,&rate};
    MarcoIDAPublicationAffineV2 v2{2,sizeof(v2),1,1,&variable,&equation,&rate,0,nullptr};
    uint64_t offset=0;
    MarcoIDAPublicationAffineV3 v3{3,sizeof(v3),1,1,&variable,&equation,&rate,0,nullptr,0,&offset,nullptr};
    EXPECT_EQ(version==1?_MidaRegisterPublicationAffineV1(&owner,&v1):
              version==2?_MidaRegisterPublicationAffineV2(&owner,&v2):
                         _MidaRegisterPublicationAffineV3(&owner,&v3),0);
    EXPECT_EQ(_MidaRegisterPublicationAffineV2(&owner,&v2),MARCO_IDA_AFFINE_V1_BINDING);
  }
  for (unsigned bad=0;bad<10;++bad) {
    IDAInstance owner;
    uint64_t dimensions[]{2};int64_t range[]{3,5};
    auto get=+[](const uint64_t *){return 0.0;};
    auto set=+[](double,const uint64_t *){};
    uint64_t variable=owner.addStateVariable(1,dimensions,get,set,get,set,"x");
    uint64_t equation=owner.addEquation(range,1,"der(x)=0");uint8_t rate=1;
    owner.setResidualFunction(equation,+[](double,const int64_t *){return 0.0;});
    MarcoIDAPublicationDefinitionV2 definition{equation,variable,0,1,0,
        +[](const int64_t *row,uint64_t *column){column[0]=row[0]-3;}};
    MarcoIDAPublicationAffineV2 d{2,sizeof(d),1,1,&variable,&equation,&rate,1,&definition};
    if (bad==0) d.version=3;
    if (bad==1) --d.descriptorBytes;
    if (bad==2) rate=0;
    if (bad==3) definition.equation=UINT64_MAX;
    if (bad==4) definition.variable=UINT64_MAX;
    if (bad==5) definition.order=1;
    if (bad==6) definition.diagonal=2;
    if (bad==7) definition.access=nullptr;
    if (bad==8) definition.reserved=1;
    if (bad==9) d.definitionCount=2;
    EXPECT_NE(_MidaRegisterPublicationAffineV2(&owner,&d),0)<<bad;
    MarcoIDAPublicationAffineV1 v1{1,sizeof(v1),1,1,&variable,&equation,&rate};
    rate=1;
    EXPECT_EQ(_MidaRegisterPublicationAffineV1(&owner,&v1),MARCO_IDA_AFFINE_V1_BINDING)<<bad;
  }
  EXPECT_EQ(_MidaRegisterPublicationAffineV2(nullptr,nullptr),MARCO_IDA_AFFINE_V1_BINDING);
}

TEST(SourceAffineSolve, RoleDependencyDirectoryRejectsUnboundMetadata) {
  for(unsigned bad=0;bad<6;++bad) {
    IDAInstance owner;uint64_t dimensions[]{2};int64_t range[]{3,5};
    auto get=+[](const uint64_t *){return 0.;};auto set=+[](double,const uint64_t *){};
    uint64_t variable=owner.addStateVariable(1,dimensions,get,set,get,set,"x");
    uint64_t equation=owner.addEquation(range,1,"der(x)=0");uint8_t rate=1;
    owner.setResidualFunction(equation,+[](double,const int64_t *){return 0.;});
    MarcoIDAPublicationDefinitionV2 definition{equation,variable,0,1,0,
        +[](const int64_t *row,uint64_t *column){column[0]=row[0]-3;}};
    uint64_t offsets[]{0,0};uint64_t dependency=UINT64_MAX;
    MarcoIDAPublicationAffineV3 d{3,sizeof(d),1,1,&variable,&equation,&rate,1,&definition,0,offsets,nullptr};
    if(bad==1) d.dependencyOffsets=nullptr;
    if(bad==2) offsets[0]=1;
    if(bad==3) offsets[1]=1;
    if(bad==4) {d.dependencyCount=1;offsets[1]=1;}
    if(bad==5) {d.dependencyCount=1;offsets[1]=1;d.dependencyVariables=&dependency;}
    auto status=_MidaRegisterPublicationAffineV3(&owner,&d);
    if(!bad) EXPECT_EQ(status,0); else EXPECT_NE(status,0)<<bad;
  }
}

TEST(SourceAffineSolve, CompleteRecoveryMustSatisfyTheSameStoredBlock) {
  AffineVectors vectors;ASSERT_TRUE(vectors.initialize(3));
  auto *point=N_VGetArrayPointer(vectors.point);
  point[0]=3;point[1]=5;point[2]=4;
  AffineLedger ledger;std::string error;
  unsigned calls=0;
  auto block=SourceAffineSolve::create({3,7,{0,2},{0,2,4},{0,1,0,1},32},
      [&](double,const double *,double *a,double *b) {
        ++calls;a[0]=2;a[1]=1;a[2]=1;a[3]=-1;b[0]=5;b[1]=1;return 0;
      },std::ref(ledger),error);
  ASSERT_TRUE(block)<<error;
  SourceAffineSolve::Trial trial{.01,7,1,0};
  ASSERT_TRUE(block->solve(trial,vectors.point))<<block->error();
  ASSERT_TRUE(block->validateRecovered(trial,vectors.point))<<block->error();
  EXPECT_TRUE(block->isCurrent(trial,vectors.point));
  // A recovered value need not be byte-identical to the kernel's answer; it
  // must be checked against the SAME stored source system and fixed inputs.
  // 中文：允许回代舍入，但实际回代值必须重新满足同一A/b，不靠旧掩码放行。
  point[0]=std::nextafter(point[0],3.0);
  ASSERT_TRUE(block->validateRecovered(trial,vectors.point))<<block->error();
  EXPECT_TRUE(block->isCurrent(trial,vectors.point));
  EXPECT_EQ(calls,1u); // No extra original-function evaluation or solve.
  point[2]+=1e-6;
  EXPECT_FALSE(block->validateRecovered(trial,vectors.point));
  EXPECT_NE(block->error().find("backward error"),std::string::npos);
  EXPECT_FALSE(block->isCurrent(trial,vectors.point));
  EXPECT_GT(point[2],1.0); // The owning full transaction, not this block, restores.

  trial.generation=2;
  ASSERT_TRUE(block->solve(trial,vectors.point))<<block->error();
  point[1]+=1;
  EXPECT_FALSE(block->validateRecovered(trial,vectors.point));
  EXPECT_NE(block->error().find("fixed inputs"),std::string::npos);
  trial.generation=3;
  ASSERT_TRUE(block->solve(trial,vectors.point))<<block->error();
  auto wrongSide=trial;wrongSide.side=1;
  EXPECT_FALSE(block->validateRecovered(wrongSide,vectors.point));
  EXPECT_FALSE(block->isCurrent(trial,vectors.point));

  trial.generation=4;
  ASSERT_TRUE(block->solve(trial,vectors.point))<<block->error();
  point[0]=std::numeric_limits<double>::quiet_NaN();
  EXPECT_FALSE(block->validateRecovered(trial,vectors.point));
  EXPECT_NE(block->error().find("nonfinite"),std::string::npos);
  point[0]=2;
  trial.generation=5;
  ASSERT_TRUE(block->solve(trial,vectors.point))<<block->error();
  ledger.exhausted=true;
  EXPECT_FALSE(block->validateRecovered(trial,vectors.point));
  EXPECT_NE(block->error().find("resource_limit"),std::string::npos);
  EXPECT_FALSE(block->isCurrent(trial,vectors.point));
}

TEST(SourceAffineSolve, FailedSourceAndInvalidationNeverPublishPartialValues) {
  AffineVectors vectors; ASSERT_TRUE(vectors.initialize(2));
  double *point=N_VGetArrayPointer(vectors.point);
  point[0]=5;point[1]=2;
  enum Fault {None,Throws,NotFinite,Mutates,Singular,Missing} fault=None;
  AffineLedger ledger;std::string error;
  auto block=SourceAffineSolve::create({2,11,{0},{0,1},{0},8},
      [&](double,const double *p,double *a,double *b) {
        if (fault==Throws) throw std::runtime_error("source");
        if (fault==Missing) return 0;
        if (fault==Mutates) const_cast<double *>(p)[1]=123;
        a[0]=fault==Singular?0:2;
        b[0]=fault==NotFinite?std::numeric_limits<double>::quiet_NaN():p[1];
        return 0;
      },std::ref(ledger),error);
  ASSERT_TRUE(block) << error;
  uint64_t generation=1;
  for (auto f:{Throws,NotFinite,Mutates,Singular,Missing}) {
    fault=f;
    const double saved[]{point[0],point[1]};
    SourceAffineSolve::Trial trial{.01,11,generation++,0};
    EXPECT_FALSE(block->solve(trial,vectors.point));
    EXPECT_EQ(std::memcmp(saved,point,sizeof(saved)),0);
    EXPECT_FALSE(block->isCurrent(trial,vectors.point));
  }
  fault=None;
  ASSERT_TRUE(block->solve({.01,11,generation++,1},vectors.point)) << block->error();
  EXPECT_DOUBLE_EQ(point[0],1);EXPECT_DOUBLE_EQ(point[1],2);
  EXPECT_FALSE(block->solve({.01,12,generation++,1},vectors.point));
  EXPECT_DOUBLE_EQ(point[0],1);EXPECT_DOUBLE_EQ(point[1],2);
}

TEST(SourceAffineSolve, InvalidBindingsAndExhaustionAreNotNumericalFallback) {
  AffineVectors vectors; ASSERT_TRUE(vectors.initialize(2));
  auto *point=N_VGetArrayPointer(vectors.point);point[0]=3;point[1]=4;
  auto source=[](double,const double *,double *a,double *b) {a[0]=1;b[0]=2;return 0;};
  AffineLedger ledger;std::string error;
  EXPECT_FALSE(SourceAffineSolve::create({2,0,{0,0},{0,1,2},{0,1},1},source,std::ref(ledger),error));
  EXPECT_NE(error.find("binding"),std::string::npos);
  EXPECT_FALSE(SourceAffineSolve::create({2,0,{0,1},{0,99,2},{0,1},1},source,std::ref(ledger),error));
  EXPECT_NE(error.find("binding"),std::string::npos);
  auto block=SourceAffineSolve::create({2,0,{0},{0,1},{0},1},source,std::ref(ledger),error);
  ASSERT_TRUE(block) << error;
  ledger.exhausted=true;
  EXPECT_FALSE(block->solve({0,0,1,0},vectors.point));
  EXPECT_NE(block->error().find("resource_limit"),std::string::npos);
  EXPECT_DOUBLE_EQ(point[0],3);EXPECT_DOUBLE_EQ(point[1],4);
}

TEST(SourceAffineSolve, UnderflowOutsideBackwardProofIsAccuratelyRejected) {
  AffineVectors vectors; ASSERT_TRUE(vectors.initialize(1));
  auto *point=N_VGetArrayPointer(vectors.point);point[0]=2;
  AffineLedger ledger;std::string error;
  auto block=SourceAffineSolve::create({1,0,{0},{0,1},{0},1},
      [](double,const double *,double *a,double *b) {a[0]=1;b[0]=1e-320;return 0;},
      std::ref(ledger),error);
  ASSERT_TRUE(block) << error;
  EXPECT_FALSE(block->solve({0,0,1,0},vectors.point));
  EXPECT_NE(block->error().find("bound unavailable"),std::string::npos);
  EXPECT_DOUBLE_EQ(point[0],2);
}

TEST(SourceAffineSolve, FullAcceptanceKeepsAlgebraicAndOriginalResidualGuards) {
  AffineVectors vectors; ASSERT_TRUE(vectors.initialize(2));
  auto *point=N_VGetArrayPointer(vectors.point);point[0]=1e-8;point[1]=2;
  AffineLedger ledger;std::string error;
  auto block=SourceAffineSolve::create({2,0,{0},{0,1},{0},8},
      [](double,const double *p,double *a,double *b) {a[0]=1e-8;b[0]=-(p[1]-2);return 0;},
      std::ref(ledger),error);
  ASSERT_TRUE(block) << error;
  bool inconsistent=false,nonfinite=false,invalidate=false,bindingCurrent=true;
  AlgebraicExecution execution({2,3,1e-14,1e-14,100,true,true},
      [&](double,N_Vector v,N_Vector f) {
        const auto *x=N_VGetArrayPointer(v);auto *r=N_VGetArrayPointer(f);
        r[0]=1e-8*x[0]+(x[1]-2)+(inconsistent?1.:0.);
        r[1]=x[1]-2;
        if (invalidate) bindingCurrent=false;
        return 0;
      },
      [&](double,N_Vector,N_Vector,SUNMatrix m) {
        auto *p=SUNSparseMatrix_IndexPointers(m);auto *i=SUNSparseMatrix_IndexValues(m);
        auto *a=SUNSparseMatrix_Data(m);p[0]=0;p[1]=2;p[2]=3;
        i[0]=0;i[1]=1;i[2]=1;a[0]=1e-8;a[1]=1;
        a[2]=nonfinite?std::numeric_limits<double>::quiet_NaN():1;return 0;
      },{1,1},{1e-13,1e-13},1e-13);
  uint64_t generation=0;
  std::vector<uint8_t> columns{1,0};
  SourceAffineSolve::Trial trial{};
  AlgebraicExecution::SourceAffineCompletion completion{
    [&](double t,N_Vector v)->const std::vector<uint8_t> * {
      trial={t,0,++generation,0};
      bindingCurrent=true;
      return block->solve(trial,v) && block->isCurrent(trial,v)?&columns:nullptr;
    },
    [&](double t,N_Vector v) {return bindingCurrent && t==trial.time && block->isCurrent(trial,v);}
  };
  ASSERT_TRUE(execution.solve(0,vectors.point,{},columns,completion)) << execution.error();
  EXPECT_DOUBLE_EQ(point[0],0);EXPECT_DOUBLE_EQ(point[1],2);
  // Source block versus ORIGINAL equation disagreement must not be hidden by
  // the certificate's successful solve or its rate-column replacement.
  inconsistent=true;
  EXPECT_FALSE(execution.solve(0,vectors.point,{},columns,completion));
  EXPECT_DOUBLE_EQ(point[0],0);EXPECT_DOUBLE_EQ(point[1],2);
  inconsistent=false;nonfinite=true;
  EXPECT_FALSE(execution.solve(0,vectors.point,{},columns,completion));
  EXPECT_DOUBLE_EQ(point[0],0);EXPECT_DOUBLE_EQ(point[1],2);
  nonfinite=false;invalidate=true;
  EXPECT_FALSE(execution.solve(0,vectors.point,{},columns,completion));
  EXPECT_NE(execution.error().find("invalidated"),std::string::npos);
  EXPECT_DOUBLE_EQ(point[0],0);EXPECT_DOUBLE_EQ(point[1],2);
  invalidate=false;columns={1,1};
  EXPECT_FALSE(execution.solve(0,vectors.point,{},std::vector<uint8_t>{1,0},completion));
  EXPECT_NE(execution.error().find("non-rate"),std::string::npos);
}
