#include "PublicationCertificate.h"
#include "DenseOutput.h"
#include "gtest/gtest.h"
#include <limits>

namespace marco::runtime::sundials::ida {
namespace {
class SmoothPublicationTest : public ::testing::Test {
protected:
  PublicationCertificate cert;
  ModelEventsRegistryV1::State side;
  double limit = PublicationCertificate::smoothLimit(1e-10, 1e-7);
  void SetUp() override {
    side.truth = {0};
    side.active = {1};
    cert.reserve(2, side);
    cert.certify(2, side, {0.5, 2.0});
  }
  bool check(double weighted, double y0 = -0.) {
    double initial[] = {-0., 7.}, rates[] = {6., 2.}, u[] = {4., 8.};
    double y[] = {y0, 8.}, yp[] = {4., 2.}, f[] = {2 * weighted, 0.};
    double norm = -1;
    return cert.check({1, 0}, {1, 0}, initial, rates, u, y, yp, f, limit, norm);
  }
};

TEST_F(SmoothPublicationTest, AdmissionAndBoundedEffectiveScale) {
  EXPECT_DOUBLE_EQ(limit, 4e-7);
  EXPECT_DOUBLE_EQ(PublicationCertificate::smoothLimit(1e-10, 2e-4), 1e-6);
  EXPECT_DOUBLE_EQ(PublicationCertificate::smoothLimit(1e-10, 1e-14), 1e-10);
  EXPECT_EQ(PublicationCertificate::smoothLimit(1e-10, NAN), 0.);
  EXPECT_FALSE(check(0.));
  ASSERT_TRUE(cert.enter(0.11, 0., 2, side, true, false));
  EXPECT_TRUE(check(3.07713e-7));
  EXPECT_TRUE(check(limit));
  EXPECT_FALSE(check(std::nextafter(limit, 1.)));
  EXPECT_FALSE(check(10 * limit));
  EXPECT_FALSE(check(0., +0.));
  EXPECT_FALSE(check(INFINITY));
}

TEST_F(SmoothPublicationTest, BorrowOnlyWithinOneCertifiedInterval) {
  DenseOutputStep step;
  step.bind(2., 4., 6);
  ASSERT_TRUE(step.contains(3., 4., 6));
  for (double t : {1., 2., 4., 5., std::numeric_limits<double>::quiet_NaN()})
    EXPECT_FALSE(step.contains(t, 4., 6));
  EXPECT_FALSE(step.contains(3., 5., 6));
  EXPECT_FALSE(step.contains(3., 4., 7));
  int previous = std::fegetround();
  if (!std::fesetround(FE_DOWNWARD)) {
    EXPECT_FALSE(step.contains(3., 4., 6));
    EXPECT_EQ(std::fesetround(previous), 0);
  }
  step.preparing = true;
  EXPECT_FALSE(step.numericalMiss());
  EXPECT_TRUE(step.retry);
  step.reset();
  EXPECT_FALSE(step.contains(3., 4., 6));
  EXPECT_FALSE(step.preparing || step.retry);
  step.bind(2., 2., 6);
  EXPECT_FALSE(step.ready);
  const double max = std::numeric_limits<double>::max();
  step.bind(-max, max, 6);
  EXPECT_FALSE(step.ready);
}

TEST_F(SmoothPublicationTest, OnlyAdjacentCertifiedEndpointsCanBeObserved) {
  DenseOutputStep step;
  step.bind(1., 2., 5);
  step.current = {6., 3.};
  EXPECT_FALSE(step.brackets(1.5));
  step.advance(2., 5);
  step.bind(2., 5., 5);
  step.current = {7., 4.};
  ASSERT_TRUE(step.brackets(3.));
  EXPECT_FALSE(step.brackets(2.));
  EXPECT_FALSE(step.brackets(5.));
  EXPECT_DOUBLE_EQ(step.prior.front(), 6.);
  step.advance(5., 6);
  step.bind(5., 6., 6);
  step.current = {8., 5.};
  EXPECT_FALSE(step.brackets(5.5));
  step.advance(6., 6);
  step.bind(6.1, 7., 6);
  step.current = {9., 6.};
  EXPECT_FALSE(step.brackets(6.5));
  step.observed = true;
  step.advance(7., 6);
  EXPECT_TRUE(step.prior.empty());
  step.reset();
  EXPECT_FALSE(step.observed);
  EXPECT_FALSE(step.brackets(6.5));
}

TEST_F(SmoothPublicationTest, InterpolationPreservesBoundaryAndAvoidsOverflow) {
  const double max = std::numeric_limits<double>::max();
  EXPECT_DOUBLE_EQ(DenseOutputStep::blend(max, -max, .5), 0.);
  EXPECT_DOUBLE_EQ(DenseOutputStep::blend(max, max, .5), max);
  EXPECT_DOUBLE_EQ(DenseOutputStep::blend(4., 8., .25), 5.);
  EXPECT_DOUBLE_EQ(DenseOutputStep::blend(4., 8., .75), 7.);
  EXPECT_TRUE(std::signbit(DenseOutputStep::blend(-0., 2., 0.)));
  EXPECT_TRUE(std::signbit(DenseOutputStep::blend(2., -0., 1.)));
}

TEST_F(SmoothPublicationTest, StrictBoundariesAndRollbackRequireRecertification) {
  for (int mode = 0; mode < 6; ++mode) {
    SCOPED_TRACE(mode);
    cert.certify(2, side, {0.5, 2.0});
    ASSERT_TRUE(cert.enter(1., 0., 2, side, true, false));
    auto next = side;
    if (mode == 2) next.active[0] = 0;
    if (mode == 5) cert.reset();
    EXPECT_FALSE(cert.enter(mode == 0 ? 0. : 2., 0., mode == 3 ? 3 : 2,
                            next, mode != 1, mode == 4));
    EXPECT_FALSE(check(0.));
    EXPECT_FALSE(cert.enter(3., 0., 2, side, true, false));
  }
}
} // namespace
} // namespace marco::runtime::sundials::ida
