#include "AugmentedLinearSolver.h"
#include "gtest/gtest.h"
#include <algorithm>
#include <cmath>
#include <limits>

namespace marco::runtime::sundials::ida {
namespace {
using S = AugmentedLinearSolver;
using Bound = AugmentedResponse::Bound;
using I = AugmentedResponse::Indices;

TEST(AugmentedLinearSolve, CancelledCouplingNeverReducesRequiredAccuracy) {
  // J11=(8,4), J12=2, J22=1, J21=(4,0) cancels the entire first entry.
  // 中文：不能直接使用消元前的 1/12，受影响列可能在完整响应后相消。
  double bound = 1;
  EXPECT_TRUE(
      S::atLeastAsStrict({{0, 8.}, {1, 4.}}, {1., 1.}, {1, 0}, true, bound));
  EXPECT_DOUBLE_EQ(bound, .25);
  double direct = 1;
  EXPECT_TRUE(
      S::atLeastAsStrict({{0, 8.}, {1, 4.}}, {1., 1.}, {1, 0}, false, direct));
  EXPECT_DOUBLE_EQ(direct, 1. / 12);
  EXPECT_FALSE(S::atLeastAsStrict({{1, 1.}}, {1.}, {1}, true, direct));
  EXPECT_FALSE(S::atLeastAsStrict({{0, NAN}}, {1.}, {1}, true, direct));
  EXPECT_TRUE(S::atLeastAsStrict({{1, 9.}}, {1., 1.}, {1, 0}, true, bound));
  EXPECT_DOUBLE_EQ(bound, 1. / 9);
}

TEST(AugmentedLinearSolve, ClosedSelection) {
  ASSERT_EQ(parseC2Linear("auto"), C2Linear::Automatic);
  ASSERT_EQ(parseC2Linear("schur"), C2Linear::Schur);
  ASSERT_EQ(parseC2Linear("augmented"), C2Linear::Augmented);
  EXPECT_FALSE(parseC2Linear("auto,schur"));
  EXPECT_FALSE(parseC2Linear("aug"));
  EXPECT_FALSE(parseC2Linear(""));
}

TEST(AugmentedLinearSolve, FullRowsIncludingZeroLocalRhs) {
  // R=3y+z, G=2y-4z. Schur is 3.5, with RHS=7: (dy,dz)=(2,1).
  // 中文：局部右端为零，局部行仍必须核对。输出坐标只取第一项。
  Bound err(2), norm(2);
  const double rhs[] = {7};
  auto check = [&](double y, double z) {
    return S::checkCorrection({0, 2, 4}, {0, 1, 0, 1}, {3, 2, 1, -4}, rhs, 1,
                              {y, z}, err, norm);
  };
  EXPECT_TRUE(check(2, 1));
  EXPECT_FALSE(check(1, 4));
  EXPECT_FALSE(check(2, 1 + 1e-8));
  EXPECT_FALSE(check(2, std::numeric_limits<double>::infinity()));
  EXPECT_FALSE(
      S::checkCorrection({0, 1, 2}, {0, 2}, {3, 4}, rhs, 1, {2, 1}, err, norm));
  EXPECT_FALSE(
      S::checkCorrection({0, 3, 2}, {0, 1}, {3, 4}, rhs, 1, {2, 1}, err, norm));
}

TEST(AugmentedLinearSolve, ComparisonProofCoversFeedbackAndPermutedBlocks) {
  // x2+3*x1=b0, 2*x0+x2=b1, -x0+2*x2=b2.
  // 中文：检查反馈环、非对角主元与跨块项，穷尽盒角的正负方向。
  const I rows{0, 2, 4, 6}, cols{1, 2, 0, 2, 0, 2};
  AugmentedResponse oracle;
  Bound response;
  for (int k : {1, 5}) {
    ASSERT_TRUE(oracle.enclose(rows, cols, {3, 1, 2, 1, -1, 2},
                               {4, 1, (long double)k}, response));
    ASSERT_EQ(3u, response.size());
    for (int a : {-4, 4})
      for (int b : {-1, 1})
        for (int c : {-k, k}) {
          const long double x = (2 * b - c) / 5.L, z = (b + 2 * c) / 5.L,
                            y = (a - z) / 3;
          EXPECT_GE(response[0], std::abs(x));
          EXPECT_GE(response[1], std::abs(y));
          EXPECT_GE(response[2], std::abs(z));
        }
  }
  EXPECT_FALSE(
      oracle.enclose(rows, cols, {3, 1, 2, 1, 4, 2}, {1, 1, 1}, response));
  ASSERT_TRUE(
      oracle.enclose(rows, cols, {3, 1, 2, 1, -1, 2}, {4, 1, 2}, response));
}

TEST(AugmentedLinearSolve, SingularAndUnprovedInputFallBack) {
  AugmentedResponse oracle;
  Bound response;
  const I rows{0, 1, 2}, cols{0, 1};
  ASSERT_TRUE(oracle.enclose(rows, cols, {2, 1}, {2, 3}, response));
  EXPECT_GE(response[0], 1.L);
  EXPECT_GE(response[1], 3.L);
  EXPECT_FALSE(oracle.enclose(rows, cols, {2, 0}, {2, 3}, response));
  EXPECT_FALSE(oracle.enclose(rows, cols, {2, 1}, {-2, 3}, response));
  EXPECT_FALSE(oracle.enclose(rows, cols, {2, NAN}, {2, 3}, response));
  EXPECT_FALSE(oracle.enclose(rows, cols, {2, 1}, {2, INFINITY}, response));
  EXPECT_FALSE(oracle.enclose(rows, {0, 2}, {2, 1}, {2, 3}, response));
}
} // namespace
} // namespace marco::runtime::sundials::ida
