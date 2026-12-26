#include "marco/Runtime/Solvers/IDA/InitialAlgebraicPredictor.h"
#include "gtest/gtest.h"
#include <cmath>
#include <limits>
#include <stdexcept>

using marco::runtime::sundials::ida::InitialAlgebraicPredictor;
namespace {
using Predictor = InitialAlgebraicPredictor;
class InitialAlgebraicPredictorTest : public ::testing::Test {
protected:
  SUNContext context{nullptr};
  N_Vector y{nullptr}, yp{nullptr}, output{nullptr};
  bool nonlinear{false}, reverse{false}, singular{false}, wrongLayout{false};
  bool throws{false}, recoverable{false};
  unsigned evaluations{0};
  void SetUp() override {
#if SUNDIALS_VERSION_MAJOR >= 7
    ASSERT_EQ(SUNContext_Create(SUN_COMM_NULL, &context), 0);
#else
    ASSERT_EQ(SUNContext_Create(nullptr, &context), 0);
#endif
    y = N_VNew_Serial(2, context); yp = N_VClone(y); output = N_VClone(y);
    ASSERT_NE(y, nullptr); ASSERT_NE(yp, nullptr); ASSERT_NE(output, nullptr);
    N_VConst(0, y); N_VConst(0, yp); N_VConst(77, output);
  }
  void TearDown() override {
    N_VDestroy(output); N_VDestroy(yp); N_VDestroy(y); SUNContext_Free(&context);
  }
  Predictor::Result prepare(double time = 0, double end = 1,
                            std::vector<uint8_t> roles = {}) {
    if (roles.empty()) roles = reverse ? std::vector<uint8_t>{0,1}
                                       : std::vector<uint8_t>{1,0};
    const unsigned x = reverse ? 1 : 0, z = 1-x;
    return Predictor::prepare(time, end, 4, roles, y, yp, output,
      [&](double t, N_Vector values, N_Vector derivatives, N_Vector result) {
        ++evaluations;
        if (throws) throw std::runtime_error("injected predictor callback");
        if (recoverable && t > time) return 1;
        NV_Ith_S(result, 0) = NV_Ith_S(derivatives, x) - NV_Ith_S(values, z);
        NV_Ith_S(result, 1) = singular ? 0 : 2*NV_Ith_S(values, x) - std::sin(t) +
            (nonlinear ? std::pow(NV_Ith_S(values, z), 2)-1 : NV_Ith_S(values, z));
        return 0;
      },
      [&](double, double alpha, N_Vector values, N_Vector, N_Vector, SUNMatrix matrix) {
        auto *rows = SUNSparseMatrix_IndexPointers(matrix);
        auto *cols = SUNSparseMatrix_IndexValues(matrix);
        auto *data = SUNSparseMatrix_Data(matrix);
        rows[0]=0; rows[1]=2; rows[2]=4;
        cols[0]=0; cols[1]=1; cols[2]=0; cols[3]=1;
        data[x]=alpha; data[z]=-1;
        data[2+x]=singular ? 0 : 2;
        data[2+z]=singular ? 0 : (nonlinear ? 2*NV_Ith_S(values,z) : 1);
        if (wrongLayout && alpha != 0) cols[0]=2;
        return 0;
      });
  }
};

TEST_F(InitialAlgebraicPredictorTest, OriginalResidualDeterminesMissingTangent) {
  EXPECT_EQ(prepare().status, Predictor::Status::Prepared);
  EXPECT_DOUBLE_EQ(NV_Ith_S(output,0),0);
  EXPECT_NEAR(NV_Ith_S(output,1),1,1e-9);
  EXPECT_DOUBLE_EQ(NV_Ith_S(y,0),0); EXPECT_DOUBLE_EQ(NV_Ith_S(y,1),0);
  EXPECT_DOUBLE_EQ(NV_Ith_S(yp,0),0); EXPECT_DOUBLE_EQ(NV_Ith_S(yp,1),0);
}
TEST_F(InitialAlgebraicPredictorTest, NonlinearNonzeroInputAndReversedRoles) {
  nonlinear=true; reverse=true;
  NV_Ith_S(y,0)=1; NV_Ith_S(yp,1)=1;
  EXPECT_EQ(prepare().status, Predictor::Status::Prepared);
  EXPECT_NEAR(NV_Ith_S(output,0),-.5,1e-8);
  EXPECT_DOUBLE_EQ(NV_Ith_S(output,1),1);
  EXPECT_DOUBLE_EQ(NV_Ith_S(y,0),1); EXPECT_DOUBLE_EQ(NV_Ith_S(y,1),0);
  EXPECT_DOUBLE_EQ(NV_Ith_S(yp,0),0); EXPECT_DOUBLE_EQ(NV_Ith_S(yp,1),1);
}
TEST_F(InitialAlgebraicPredictorTest, PhysicalTimeIsNotAssumedZero) {
  const double t=.7;
  NV_Ith_S(y,1)=std::sin(t); NV_Ith_S(yp,0)=std::sin(t);
  EXPECT_EQ(prepare(t,2).status, Predictor::Status::Prepared);
  EXPECT_NEAR(NV_Ith_S(output,1),std::cos(t)-2*std::sin(t),1e-8);
}
TEST_F(InitialAlgebraicPredictorTest, NonmixedRolesNeverEvaluateCallbacks) {
  EXPECT_EQ(prepare(0,1,{0,0}).status, Predictor::Status::Unavailable);
  EXPECT_EQ(prepare(0,1,{1,1}).status, Predictor::Status::Unavailable);
  EXPECT_EQ(evaluations,0); EXPECT_DOUBLE_EQ(NV_Ith_S(output,0),77);
}
TEST_F(InitialAlgebraicPredictorTest, AdjacentTimeCannotBeSwallowedAsAnInterval) {
  EXPECT_EQ(prepare(1,std::nextafter(1.,2.)).status, Predictor::Status::Unavailable);
  EXPECT_EQ(evaluations,0); EXPECT_DOUBLE_EQ(NV_Ith_S(output,1),77);
}
TEST_F(InitialAlgebraicPredictorTest, NoFiniteEventUsesAnUnboundedSentinel) {
  EXPECT_EQ(prepare(0,std::numeric_limits<double>::infinity()).status,
            Predictor::Status::Prepared);
  EXPECT_NEAR(NV_Ith_S(output,1),1,1e-9);
}
TEST_F(InitialAlgebraicPredictorTest, SingularPointDoesNotPublishOrProveGlobalRank) {
  singular=true;
  EXPECT_EQ(prepare().status, Predictor::Status::Unavailable);
  EXPECT_DOUBLE_EQ(NV_Ith_S(output,0),77); EXPECT_DOUBLE_EQ(NV_Ith_S(output,1),77);
}
TEST_F(InitialAlgebraicPredictorTest, RecoverableTrialKeepsOriginalPredictor) {
  recoverable=true;
  EXPECT_EQ(prepare().status, Predictor::Status::Unavailable);
  EXPECT_DOUBLE_EQ(NV_Ith_S(output,0),77); EXPECT_DOUBLE_EQ(NV_Ith_S(output,1),77);
}
TEST_F(InitialAlgebraicPredictorTest, CallbackExceptionAndInvalidLayoutAreFailures) {
  throws=true; EXPECT_EQ(prepare().status, Predictor::Status::Failure);
  throws=false; wrongLayout=true;
  EXPECT_EQ(prepare().status, Predictor::Status::Failure);
  EXPECT_DOUBLE_EQ(NV_Ith_S(output,0),77); EXPECT_DOUBLE_EQ(NV_Ith_S(output,1),77);
}
TEST_F(InitialAlgebraicPredictorTest, InvalidRoleOrNonfiniteInitialValueFailsClosed) {
  EXPECT_EQ(prepare(0,1,{0,2}).status, Predictor::Status::Failure);
  NV_Ith_S(y,0)=std::numeric_limits<double>::quiet_NaN();
  EXPECT_EQ(prepare().status, Predictor::Status::Failure);
  EXPECT_DOUBLE_EQ(NV_Ith_S(output,0),77); EXPECT_DOUBLE_EQ(NV_Ith_S(output,1),77);
}
} // namespace
