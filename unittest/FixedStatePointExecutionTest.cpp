#include "../lib/Solvers/IDA/FixedTimeExecution.h"
#include "gtest/gtest.h"
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

using namespace marco::runtime::sundials::ida;
namespace {
TEST(FixedStatePointExecution, EventExteriorExpiresOnReturnRollbackAndNextIteration) {
  FixedTimeExecution clock;
  ModelEventsRegistryV1::State side;
  side.truth={0,1};side.active={1,1};
  auto changed=side;changed.truth[0]=1;
  EXPECT_FALSE(clock.atEventExterior(side,2.,7,[&] {
    EXPECT_FALSE(clock.holdsEventPointScope(2.,7,side));
    EXPECT_TRUE(clock.eventExterior->matches(2.,7,side));
    EXPECT_FALSE(clock.eventExterior->matches(std::nextafter(2.,3.),7,side));
    EXPECT_FALSE(clock.eventExterior->matches(2.,8,side));
    EXPECT_FALSE(clock.eventExterior->matches(2.,7,changed));
    EXPECT_FALSE(clock.atEventExterior(changed,2.,7,[]{return true;}));
    return false;
  }));
  EXPECT_EQ(clock.eventExterior,nullptr);
  const auto first=clock.eventExteriorGeneration;
  EXPECT_THROW(clock.atEventExterior(changed,2.,7,[&]()->bool {
    EXPECT_GT(clock.eventExteriorGeneration,first);
    EXPECT_TRUE(clock.eventExterior->matches(2.,7,changed));
    EXPECT_TRUE(clock.holdsEventPointScope(2.,7,changed));
    EXPECT_FALSE(clock.holdsEventPointScope(std::nextafter(2.,3.),7,changed));
    EXPECT_FALSE(clock.holdsEventPointScope(2.,8,changed));
    EXPECT_FALSE(clock.holdsEventPointScope(2.,7,side));
    throw std::runtime_error("private consistency");
  },true),std::runtime_error);
  EXPECT_EQ(clock.eventExterior,nullptr);
  EXPECT_FALSE(clock.holdsEventPointScope(2.,7,changed));
}
TEST(FixedStatePointExecution, ReturnedExteriorPurposeEndsOnFailureAndException) {
  FixedTimeExecution instance;
  EXPECT_FALSE(instance.atReturnedExterior([&]() {
    EXPECT_TRUE(instance.checkingReturnedExterior);
    EXPECT_FALSE(instance.atReturnedExterior([]{return true;}));
    return false;
  }));
  EXPECT_FALSE(instance.checkingReturnedExterior);
  EXPECT_THROW(instance.atReturnedExterior([]()->bool {throw std::runtime_error("refresh");}),
               std::runtime_error);
  EXPECT_FALSE(instance.checkingReturnedExterior);
}
class PublicationGateTest : public ::testing::Test {
protected:
  PublicationCertificate scales;
  ModelEventsRegistryV1::State side;
  std::vector<uint8_t> roles{1,0}, mask{1,0};
  double entry[2] = {-0., 19.}, rates[2] = {3., 5.};
  double y[2] = {-0., 4.}, yp[2] = {6., 5.}, result[2] = {6., 4.};
  double f[2] = {2e-10, 1e-12}, norm = -1;
  void SetUp() override {
    side.truth = {0,1};
    side.active = {1,1};
    scales.reserve(2,side);
    scales.certify(7,side,{.5,2.});
  }
  bool pass(double limit=1e-10) {
    return scales.check(roles,mask,entry,rates,result,y,yp,f,limit,norm);
  }
};
TEST_F(PublicationGateTest, AcceptsEffectiveRowScaleWithProtectedState) {
  ASSERT_TRUE(scales.enter(1.,0.,7,side,true,false));
  EXPECT_TRUE(pass());
  EXPECT_DOUBLE_EQ(norm,1e-10);
  EXPECT_FALSE(pass(1e-11));
  y[0]=+0.;
  EXPECT_FALSE(pass());
}
TEST_F(PublicationGateTest, AnyExcessOrNonfiniteRequiresFullVerification) {
  f[1]=std::nextafter(5e-11,1.);
  EXPECT_FALSE(pass(1e-6));
  f[1]=std::numeric_limits<double>::quiet_NaN();
  EXPECT_FALSE(pass());
  f[1]=0;
  yp[1]=std::numeric_limits<double>::infinity();
  EXPECT_FALSE(pass());
  yp[1]=5.;
  mask[1]=1;
  EXPECT_FALSE(pass());
}
TEST_F(PublicationGateTest, InitialTimeCannotConsumeScale) {
  EXPECT_FALSE(scales.enter(0,0,7,side,true,false));
  EXPECT_FALSE(scales.enter(1,0,7,side,true,false));
  scales.certify(7,side,{1.,2.});
  EXPECT_FALSE(scales.enter(17,17,7,side,true,false));
}
TEST_F(PublicationGateTest, TruthActivationAndEventGuessInvalidate) {
  auto next=side;
  next.truth[1]=0;
  EXPECT_FALSE(scales.enter(1.,0.,7,next,true,false));
  EXPECT_FALSE(scales.enter(1.,0.,7,side,true,false));
  scales.certify(7,side,{1.,2.});
  side.active[1]=0;
  EXPECT_FALSE(scales.enter(2.,0.,7,side,true,false));
  scales.certify(7,side,{1.,2.});
  EXPECT_FALSE(scales.enter(3.,0.,7,side,false,false));
}
TEST_F(PublicationGateTest, EpochAndRollbackRevokeEvenIfOldBasisReturns) {
  EXPECT_FALSE(scales.enter(1.,0.,8,side,true,false));
  EXPECT_FALSE(scales.enter(1.,0.,7,side,true,false));
  scales.certify(8,side,{1.,2.});
  scales.reset();
  EXPECT_FALSE(scales.enter(2.,0.,8,side,true,false));
}
TEST_F(PublicationGateTest, ForcedJacobianRequiresFullRecertification) {
  ASSERT_TRUE(scales.enter(1.,0.,7,side,true,false));
  EXPECT_FALSE(scales.enter(1.,0.,7,side,true,true));
  EXPECT_FALSE(scales.enter(1.,0.,7,side,true,false));
  scales.certify(7,side,{1.,2.});
  EXPECT_TRUE(scales.enter(2.,0.,7,side,true,false));
}
struct PointVectors {
#if SUNDIALS_VERSION_MAJOR >= 6
  SUNContext context{nullptr};
#endif
  N_Vector y{nullptr}, yp{nullptr};
  bool initialize() {
#if SUNDIALS_VERSION_MAJOR >= 6
    if (SUNContext_Create(nullptr, &context)) return false;
    y = N_VNew_Serial(2, context);
#else
    y = N_VNew_Serial(2);
#endif
    if (y) yp = N_VClone(y);
    return y && yp;
  }
  ~PointVectors() {
    if (y) N_VDestroy(y);
    if (yp) N_VDestroy(yp);
#if SUNDIALS_VERSION_MAJOR >= 6
    if (context) SUNContext_Free(&context);
#endif
  }
};
}

TEST(FixedStatePointExecution, OriginalNonlinearEquationsAndProtectedState) {
  PointVectors vectors;
  ASSERT_TRUE(vectors.initialize());
  double *y = N_VGetArrayPointer(vectors.y);
  double *yp = N_VGetArrayPointer(vectors.yp);
  y[0] = 2; y[1] = 1.5; yp[0] = 0; yp[1] = -7;
  unsigned calls = 0;
  bool fail = false;
  FixedStatePointExecution point({2, 3, 3.3e-15, 3.3e-15, 100, true, true}, {1, 0},
      [&](double time, N_Vector values, N_Vector rates, N_Vector residuals) {
        if (fail) throw std::runtime_error("point callback failure");
        const auto *v = N_VGetArrayPointer(values);
        const auto *d = N_VGetArrayPointer(rates);
        auto *f = N_VGetArrayPointer(residuals);
        f[0] = d[0] - v[0]*v[1];
        f[1] = v[1]*v[1] - (1+v[0]+time);
        return 0;
      },
      [&](double, N_Vector values, N_Vector, N_Vector, SUNMatrix matrix) {
        ++calls;
        const auto *v = N_VGetArrayPointer(values);
        auto *p = SUNSparseMatrix_IndexPointers(matrix);
        auto *i = SUNSparseMatrix_IndexValues(matrix);
        auto *a = SUNSparseMatrix_Data(matrix);
        p[0]=0; p[1]=2; p[2]=3; i[0]=0; i[1]=1; i[2]=1;
        a[0]=1; a[1]=-v[0]; a[2]=2*v[1];
        return 0;
      }, {2, 2}, {1e-12, 1e-12}, 1e-12);
  ASSERT_TRUE(point.solve(0, vectors.y, vectors.yp)) << point.error();
  EXPECT_DOUBLE_EQ(y[0], 2);
  EXPECT_DOUBLE_EQ(yp[1], -7);
  EXPECT_NEAR(y[1], std::sqrt(3.), 1e-12);
  EXPECT_NEAR(yp[0], 2*std::sqrt(3.), 1e-12);
  EXPECT_NEAR(yp[0]-y[0]*y[1], 0, 1e-12);
  EXPECT_NEAR(y[1]*y[1]-3, 0, 1e-12);
  const unsigned before = calls;
  y[0]=3;
  ASSERT_TRUE(point.solve(0, vectors.y, vectors.yp)) << point.error();
  EXPECT_GT(calls, before);
  EXPECT_DOUBLE_EQ(y[0], 3);
  EXPECT_NEAR(y[1], 2, 1e-12);
  EXPECT_NEAR(yp[0], 6, 1e-12);
  const double saved[]{y[0],y[1],yp[0],yp[1]};
  fail=true;
  EXPECT_FALSE(point.solve(.1, vectors.y, vectors.yp));
  EXPECT_EQ(std::memcmp(y,saved,2*sizeof(double)),0);
  EXPECT_EQ(std::memcmp(yp,saved+2,2*sizeof(double)),0);
  fail=false;
  ASSERT_TRUE(point.solve(.1, vectors.y, vectors.yp)) << point.error();
  EXPECT_DOUBLE_EQ(y[0],3);
  EXPECT_NEAR(y[1],std::sqrt(4.1),1e-12);
  EXPECT_NEAR(yp[0],3*std::sqrt(4.1),1e-12);
}

TEST(FixedStatePointExecution, RejectsUnknownRoleAndProtectedCoordinateWrite) {
  PointVectors vectors;
  ASSERT_TRUE(vectors.initialize());
  double *y=N_VGetArrayPointer(vectors.y), *yp=N_VGetArrayPointer(vectors.yp);
  y[0]=-0.; y[1]=1; yp[0]=0; yp[1]=-3;
  auto residual=[](double, N_Vector values, N_Vector rates, N_Vector result) {
    N_VGetArrayPointer(values)[0]=99; // Simulate an invalid callback write.
    auto *r=N_VGetArrayPointer(result);
    r[0]=N_VGetArrayPointer(rates)[0];
    r[1]=N_VGetArrayPointer(values)[1]-1;
    return 0;
  };
  auto jacobian=[](double,N_Vector,N_Vector,N_Vector,SUNMatrix matrix) {
    auto *p=SUNSparseMatrix_IndexPointers(matrix);
    auto *i=SUNSparseMatrix_IndexValues(matrix);
    auto *a=SUNSparseMatrix_Data(matrix);
    p[0]=0;p[1]=1;p[2]=2;i[0]=0;i[1]=1;a[0]=a[1]=1;
    return 0;
  };
  FixedStatePointExecution invalid({2,2,1e-13,1e-13,100,true,true},
      {2,0},residual,jacobian,{1,1},{1e-12,1e-12},1e-12);
  EXPECT_FALSE(invalid.solve(0,vectors.y,vectors.yp));
  FixedStatePointExecution modified({2,2,1e-13,1e-13,100,true,true},
      {1,0},residual,jacobian,{1,1},{1e-12,1e-12},1e-12);
  EXPECT_FALSE(modified.solve(0,vectors.y,vectors.yp));
  EXPECT_TRUE(std::signbit(y[0]));
  EXPECT_DOUBLE_EQ(y[1],1);
  EXPECT_DOUBLE_EQ(yp[0],0);
  EXPECT_DOUBLE_EQ(yp[1],-3);
}

TEST(FixedStatePointExecution, PublicationLimitExpiresOnSuccessAndFailure) {
  PointVectors vectors;
  ASSERT_TRUE(vectors.initialize());
  auto *y = N_VGetArrayPointer(vectors.y);
  auto *yp = N_VGetArrayPointer(vectors.yp);
  bool failResidual = false;
  FixedStatePointExecution point({2, 2, 3.3e-10, 3.3e-10, 100, true, true},
      {1, 0}, [&](double, N_Vector values, N_Vector rates, N_Vector residuals) {
        double *f = N_VGetArrayPointer(residuals);
        f[0] = N_VGetArrayPointer(rates)[0] - 1;
        f[1] = N_VGetArrayPointer(values)[1] - 2;
        return failResidual ? -1 : 0;
      }, [](double, N_Vector, N_Vector, N_Vector, SUNMatrix matrix) {
        auto *p = SUNSparseMatrix_IndexPointers(matrix);
        auto *i = SUNSparseMatrix_IndexValues(matrix);
        auto *a = SUNSparseMatrix_Data(matrix);
        p[0]=0; p[1]=1; p[2]=2; i[0]=0; i[1]=1; a[0]=a[1]=1;
        return 0;
      }, {1, 1}, {1e-7, 1e-7}, 1e-7);
  const double entry = 2 + 2.2e-10;
  y[0] = 7; y[1] = entry; yp[0] = 1; yp[1] = -4;
  ASSERT_TRUE(point.solve(0, vectors.y, vectors.yp)) << point.error();
  EXPECT_DOUBLE_EQ(y[1], entry);
  ASSERT_TRUE(point.solve(0, vectors.y, vectors.yp, nullptr, 1e-10)) << point.error();
  EXPECT_DOUBLE_EQ(y[1], 2);
  EXPECT_DOUBLE_EQ(y[0], 7);
  EXPECT_DOUBLE_EQ(yp[1], -4);
  y[1] = entry;
  ASSERT_TRUE(point.solve(0, vectors.y, vectors.yp)) << point.error();
  EXPECT_DOUBLE_EQ(y[1], entry);
  failResidual = true;
  EXPECT_FALSE(point.solve(0, vectors.y, vectors.yp, nullptr, 1e-10));
  EXPECT_DOUBLE_EQ(y[1], entry);
  failResidual = false;
  ASSERT_TRUE(point.solve(0, vectors.y, vectors.yp)) << point.error();
  EXPECT_DOUBLE_EQ(y[1], entry);
  y[1] = 2 + 8e-10;
  ASSERT_TRUE(point.solve(0, vectors.y, vectors.yp, nullptr, 1.)) << point.error();
  EXPECT_DOUBLE_EQ(y[1], 2);
}

TEST(FixedStatePointExecution, PhysicalScalePreservesCorrectionAndTrialContracts) {
  PointVectors vectors;
  ASSERT_TRUE(vectors.initialize());
  auto *y=N_VGetArrayPointer(vectors.y), *yp=N_VGetArrayPointer(vectors.yp);
  y[0]=0; y[1]=1; yp[0]=1+1e-14; yp[1]=-7;
  FixedStatePointExecution *owner=nullptr;
  unsigned jacobians=0, scaleRequests=0;
  enum class Scale { Present, Missing, Invalid } scale=Scale::Present;
  FixedStatePointExecution point({2,3,3.3e-16,3.3e-16,100,true,true}, {1,0},
      [](double, N_Vector values, N_Vector rates, N_Vector residuals) {
        auto *v=N_VGetArrayPointer(values), *d=N_VGetArrayPointer(rates);
        auto *f=N_VGetArrayPointer(residuals);
        f[0]=d[0]-(1+1e8*v[0])*v[1]; f[1]=v[1]-1;
        return 0;
      },
      [&](double,N_Vector values,N_Vector,N_Vector,SUNMatrix matrix) {
        ++jacobians;
        auto *v=N_VGetArrayPointer(values);
        auto *p=SUNSparseMatrix_IndexPointers(matrix);
        auto *i=SUNSparseMatrix_IndexValues(matrix);
        auto *a=SUNSparseMatrix_Data(matrix);
        p[0]=0;p[1]=2;p[2]=3;i[0]=0;i[1]=1;i[2]=1;
        a[0]=1;a[1]=-(1+1e8*v[0]);a[2]=1;
        if (owner->needsPhysicalResidualScale()) ++scaleRequests;
        if (owner->needsPhysicalResidualScale() && scale!=Scale::Missing) {
          // Same equations, physical value directions: the fixed state's
          // sensitivity contributes to the row scale, not the solve matrix.
          // 中文：原物理值方向只提供行尺度，求解J仍是率/代数方向。
          double physical=scale==Scale::Invalid
              ? std::numeric_limits<double>::quiet_NaN() : -1e8*v[1];
          if (!owner->capturePhysicalJacobian({{{0,physical},{1,a[1]}},{{1,1}}}))
            return -1;
        }
        return 0;
      }, {1,1},{1e-13,1e-13},1e-13);
  owner=&point;
  point.requirePhysicalResidualScale();
  const double initialRate=yp[0];
  ASSERT_TRUE(point.solve(0,vectors.y,vectors.yp)) << point.error();
  EXPECT_EQ(jacobians,1u); // Both original gates already pass; no extra solve.
  EXPECT_EQ(scaleRequests,1u);
  EXPECT_DOUBLE_EQ(yp[0],initialRate);
  EXPECT_DOUBLE_EQ(y[0],0); EXPECT_DOUBLE_EQ(yp[1],-7);

  // A residual small under the physical scale still cannot publish an
  // inaccurate unknown: the independent full correction gate must force work.
  // 中文：尺度不能掩盖未知量误差，完整修正门仍强制求解。
  yp[0]=1+1e-9;
  unsigned before=jacobians;
  ASSERT_TRUE(point.solve(0,vectors.y,vectors.yp)) << point.error();
  EXPECT_GT(jacobians,before+1);
  EXPECT_EQ(scaleRequests,2u);
  EXPECT_NEAR(yp[0],1,2e-13);

  y[0]=1e-8; yp[0]=0;
  const double entry[]{y[0],y[1],yp[0],yp[1]};
  for (auto failure : {Scale::Missing,Scale::Invalid}) {
    scale=failure;
    EXPECT_FALSE(point.solve(.1,vectors.y,vectors.yp));
    EXPECT_EQ(std::memcmp(y,entry,2*sizeof(double)),0);
    EXPECT_EQ(std::memcmp(yp,entry+2,2*sizeof(double)),0);
  }
  scale=Scale::Present;
  ASSERT_TRUE(point.solve(.1,vectors.y,vectors.yp)) << point.error();
  EXPECT_DOUBLE_EQ(y[0],1e-8); EXPECT_DOUBLE_EQ(yp[1],-7);
  EXPECT_NEAR(yp[0],2,3e-13);
  EXPECT_EQ(scaleRequests,5u);
  EXPECT_FALSE(point.capturePhysicalJacobian({{{0,1}},{{1,1}}}));
}

TEST(FixedStatePointExecution, SmallPhysicalResidualStillRequiresAnAlgebraicUpdate) {
  PointVectors vectors;
  ASSERT_TRUE(vectors.initialize());
  double *y = N_VGetArrayPointer(vectors.y);
  double *yp = N_VGetArrayPointer(vectors.yp);
  y[0] = 0; y[1] = 0; yp[0] = 1; yp[1] = -7;
  FixedStatePointExecution *owner = nullptr;
  bool wrongJacobian = true;
  unsigned movedResiduals = 0;
  // At fixed x=0 the unique point is (x'=1,z=1e-6). The fixed-state
  // sensitivity gives the second physical row a scale of about 1e-6.
  // Its scaled initial residual 1e-12 satisfies the native initial-guess
  // test, while its algebraic error is ten absolute error weights.
  FixedStatePointExecution point({2,2,3.3e-10,3.3e-10,100,true,true}, {1,0},
      [&](double, N_Vector values, N_Vector rates, N_Vector result) {
        const auto *v = N_VGetArrayPointer(values);
        auto *f = N_VGetArrayPointer(result);
        f[0] = N_VGetArrayPointer(rates)[0] - 1;
        f[1] = v[1] - 1e-6 - 1e6*v[0];
        if (v[1] != 0) ++movedResiduals;
        return 0;
      },
      [&](double, N_Vector, N_Vector, N_Vector, SUNMatrix matrix) {
        auto *p = SUNSparseMatrix_IndexPointers(matrix);
        auto *i = SUNSparseMatrix_IndexValues(matrix);
        auto *a = SUNSparseMatrix_Data(matrix);
        p[0]=0; p[1]=1; p[2]=2; i[0]=0; i[1]=1;
        a[0]=1; a[1]=wrongJacobian ? 2 : 1;
        return owner->capturePhysicalJacobian({{{0,0}},{{0,-1e6},{1,a[1]}}}) ? 0 : -1;
      }, {1,1}, {1e-7,1e-7}, 1e-7);
  owner = &point;
  point.requirePhysicalResidualScale();
  ASSERT_FALSE(point.solve(0, vectors.y, vectors.yp));
  EXPECT_DOUBLE_EQ(y[1], 0);
  EXPECT_DOUBLE_EQ(yp[1], -7);
  wrongJacobian = false;
  ASSERT_TRUE(point.solve(0, vectors.y, vectors.yp)) << point.error();
  EXPECT_GT(movedResiduals, 0u);
  EXPECT_DOUBLE_EQ(y[0], 0);
  EXPECT_DOUBLE_EQ(yp[0], 1);
  EXPECT_DOUBLE_EQ(yp[1], -7);
  EXPECT_DOUBLE_EQ(y[1], 1e-6);
}

TEST(FixedStatePointExecution, NativeResidualStopAfterMovingStillChecksAlgebraicValue) {
  PointVectors vectors;
  ASSERT_TRUE(vectors.initialize());
  double *y=N_VGetArrayPointer(vectors.y), *yp=N_VGetArrayPointer(vectors.yp);
  y[0]=0; y[1]=1.001; yp[0]=1; yp[1]=-7;
  FixedStatePointExecution *owner=nullptr;
  bool sawNativeCandidate=false;
  FixedStatePointExecution point({2,2,3.3e-10,3.3e-10,100,true,true},{1,0},
      [&](double,N_Vector values,N_Vector rates,N_Vector result) {
        const double *v=N_VGetArrayPointer(values);
        const double offset=v[1]-1;
        if (offset>5e-7 && offset<2e-6) sawNativeCandidate=true;
        auto *f=N_VGetArrayPointer(result);
        f[0]=N_VGetArrayPointer(rates)[0]-1;
        f[1]=offset*(1+offset)-1e6*v[0];
        return 0;
      },
      [&](double,N_Vector values,N_Vector,N_Vector,SUNMatrix matrix) {
        auto *p=SUNSparseMatrix_IndexPointers(matrix);
        auto *i=SUNSparseMatrix_IndexValues(matrix);
        auto *a=SUNSparseMatrix_Data(matrix);
        p[0]=0; p[1]=1; p[2]=2; i[0]=0; i[1]=1;
        a[0]=1; a[1]=1+2*(N_VGetArrayPointer(values)[1]-1);
        return owner->capturePhysicalJacobian({{{0,0}},{{0,-1e6},{1,a[1]}}}) ? 0 : -1;
      },{1,1},{1e-7,1e-7},1e-7);
  owner=&point;
  point.requirePhysicalResidualScale();
  ASSERT_TRUE(point.solve(0,vectors.y,vectors.yp)) << point.error();
  EXPECT_TRUE(sawNativeCandidate);
  EXPECT_NEAR(y[1],1.,2e-12);
  EXPECT_DOUBLE_EQ(y[0],0.);
  EXPECT_DOUBLE_EQ(yp[0],1.);
  EXPECT_DOUBLE_EQ(yp[1],-7.);
}

TEST(FixedStatePointExecution, WeakRateMustNotBorrowAlgebraicAccuracy) {
  PointVectors vectors;
  ASSERT_TRUE(vectors.initialize());
  auto *y=N_VGetArrayPointer(vectors.y), *yp=N_VGetArrayPointer(vectors.yp);
  y[0]=1; y[1]=2; yp[0]=1e-8; yp[1]=-7;
  // Exact root: a=2, v=0. Small equation sensitivity must not hide the
  // independently observable rate error behind a's tolerance contribution.
  // 中文：准确解a=2、v=0；不能借代数列的权重掩盖可直接观察的率误差。
  FixedStatePointExecution point({2,3,3.3e-16,3.3e-16,100,true,true}, {1,0},
      [](double,N_Vector values,N_Vector rates,N_Vector residuals) {
        auto *f=N_VGetArrayPointer(residuals);
        f[0]=1e-8*N_VGetArrayPointer(rates)[0]+(N_VGetArrayPointer(values)[1]-2);
        f[1]=N_VGetArrayPointer(values)[1]-2;
        return 0;
      },
      [](double,N_Vector,N_Vector,N_Vector,SUNMatrix matrix) {
        auto *p=SUNSparseMatrix_IndexPointers(matrix);
        auto *i=SUNSparseMatrix_IndexValues(matrix);
        auto *a=SUNSparseMatrix_Data(matrix);
        p[0]=0;p[1]=2;p[2]=3;i[0]=0;i[1]=1;i[2]=1;
        a[0]=1e-8;a[1]=1;a[2]=1;
        return 0;
      },{1,2},{1e-13,1e-13},1e-13);
  bool accepted=point.solve(0,vectors.y,vectors.yp);
  if (accepted) EXPECT_NEAR(yp[0],0,1e-10);
  else {
    EXPECT_DOUBLE_EQ(yp[0],1e-8);
    EXPECT_DOUBLE_EQ(y[1],2);
    EXPECT_NE(point.error().find("state rate"),std::string::npos);
  }
  EXPECT_DOUBLE_EQ(y[0],1); EXPECT_DOUBLE_EQ(yp[1],-7);
  // A rejected trial cannot poison the following exactly consistent point.
  // 中文：失败不能污染同刻下一次准确点，也不能把失败数值当缓存复用。
  yp[0]=0;
  EXPECT_TRUE(point.solve(0,vectors.y,vectors.yp)) << point.error();
  EXPECT_DOUBLE_EQ(yp[0],0);
  EXPECT_DOUBLE_EQ(y[0],1); EXPECT_DOUBLE_EQ(y[1],2);
}

TEST(FixedStatePointExecution, SmallResidualWithoutRealRateRootMustNotPublish) {
  PointVectors vectors;
  ASSERT_TRUE(vectors.initialize());
  auto *y=N_VGetArrayPointer(vectors.y), *yp=N_VGetArrayPointer(vectors.yp);
  y[0]=1; y[1]=2; yp[0]=2e-8; yp[1]=-7;
  // The correctly differentiated rate equation has no real root. Merely
  // applying one correction and rechecking a small residual cannot certify it.
  // 中文：原率方程无实根且J正确；消费一次修正后的小残差仍不能授予发布。
  FixedStatePointExecution point({2,2,3.3e-16,3.3e-16,100,true,true},{1,0},
      [](double,N_Vector values,N_Vector rates,N_Vector residuals) {
        double v=N_VGetArrayPointer(rates)[0];
        auto *f=N_VGetArrayPointer(residuals);
        f[0]=v*v+1e-20; f[1]=N_VGetArrayPointer(values)[1]-2;
        return 0;
      },
      [](double,N_Vector,N_Vector rates,N_Vector,SUNMatrix matrix) {
        auto *p=SUNSparseMatrix_IndexPointers(matrix);
        auto *i=SUNSparseMatrix_IndexValues(matrix);
        auto *a=SUNSparseMatrix_Data(matrix);
        p[0]=0;p[1]=1;p[2]=2;i[0]=0;i[1]=1;
        a[0]=2*N_VGetArrayPointer(rates)[0];a[1]=1;
        return 0;
      },{1,2},{1e-13,1e-13},1e-13);
  EXPECT_FALSE(point.solve(0,vectors.y,vectors.yp));
  EXPECT_DOUBLE_EQ(y[0],1); EXPECT_DOUBLE_EQ(y[1],2);
  EXPECT_DOUBLE_EQ(yp[0],2e-8); EXPECT_DOUBLE_EQ(yp[1],-7);
}

TEST(FixedStatePointExecution, WeakNonUnitRateRequiresCorrectionOrRejection) {
  for (double coefficient : {1e-20, -1e-20, 3e-8}) {
    PointVectors vectors;
    ASSERT_TRUE(vectors.initialize());
    auto *y=N_VGetArrayPointer(vectors.y), *yp=N_VGetArrayPointer(vectors.yp);
    y[0]=3; y[1]=2; yp[0]=1e-8; yp[1]=-7;
    unsigned evaluations=0;
    bool fault=false;
    FixedStatePointExecution point({2,3,3.3e-16,3.3e-16,100,true,true},{1,0},
        [&](double,N_Vector values,N_Vector rates,N_Vector residuals) {
          ++evaluations;
          auto *f=N_VGetArrayPointer(residuals);
          f[0]=coefficient*N_VGetArrayPointer(rates)[0]+
               (N_VGetArrayPointer(values)[1]-2);
          f[1]=N_VGetArrayPointer(values)[1]-2;
          return 0;
        },
        [&](double,N_Vector,N_Vector,N_Vector,SUNMatrix matrix) {
          auto *p=SUNSparseMatrix_IndexPointers(matrix);
          auto *i=SUNSparseMatrix_IndexValues(matrix);
          auto *a=SUNSparseMatrix_Data(matrix);
          p[0]=0;p[1]=2;p[2]=3;i[0]=0;i[1]=1;i[2]=1;
          a[0]=fault ? std::numeric_limits<double>::quiet_NaN() : coefficient;
          a[1]=1;a[2]=1;return 0;
        },{3,2},{1e-13,1e-13},1e-13);
    const bool accepted=point.solve(0,vectors.y,vectors.yp);
    if (accepted) EXPECT_NEAR(yp[0],0,1e-20);
    else EXPECT_DOUBLE_EQ(yp[0],1e-8);
    EXPECT_GT(evaluations,0u);
    EXPECT_DOUBLE_EQ(y[0],3);EXPECT_DOUBLE_EQ(y[1],2);EXPECT_DOUBLE_EQ(yp[1],-7);
    yp[0]=1e-8; fault=true;
    EXPECT_FALSE(point.solve(.1,vectors.y,vectors.yp));
    EXPECT_DOUBLE_EQ(yp[0],1e-8);
    fault=false; yp[0]=0;
    EXPECT_TRUE(point.solve(.1,vectors.y,vectors.yp)) << point.error();
    EXPECT_NEAR(yp[0],0,1e-20);
  }
}

TEST(FixedStatePointExecution, StableEndpointJacobiansDoNotProveARateRoot) {
  PointVectors vectors;
  ASSERT_TRUE(vectors.initialize());
  auto *y=N_VGetArrayPointer(vectors.y), *yp=N_VGetArrayPointer(vectors.yp);
  y[0]=1; y[1]=2; yp[0]=0; yp[1]=-7;
  // 1.01+sin(v) is strictly positive for every real v. At v=0, one
  // Newton step gives -1.01 with a nonsingular endpoint-Jacobian bridge.
  // 中文：两端线性化稳定仍不能证明原非线性率方程有根。
  FixedStatePointExecution point({2,2,3.3e-16,3.3e-16,100,true,true},{1,0},
      [](double,N_Vector values,N_Vector rates,N_Vector residuals) {
        auto *f=N_VGetArrayPointer(residuals);
        f[0]=1e-20*(1.01+std::sin(N_VGetArrayPointer(rates)[0]));
        f[1]=N_VGetArrayPointer(values)[1]-2; return 0;
      },
      [](double,N_Vector,N_Vector rates,N_Vector,SUNMatrix matrix) {
        auto *p=SUNSparseMatrix_IndexPointers(matrix);
        auto *i=SUNSparseMatrix_IndexValues(matrix);
        auto *a=SUNSparseMatrix_Data(matrix);
        p[0]=0;p[1]=1;p[2]=2;i[0]=0;i[1]=1;
        a[0]=1e-20*std::cos(N_VGetArrayPointer(rates)[0]);a[1]=1;return 0;
      },{1,2},{1e-13,1e-13},1e-13);
  EXPECT_FALSE(point.solve(0,vectors.y,vectors.yp));
  EXPECT_DOUBLE_EQ(y[0],1);EXPECT_DOUBLE_EQ(y[1],2);
  EXPECT_DOUBLE_EQ(yp[0],0);EXPECT_DOUBLE_EQ(yp[1],-7);
}
