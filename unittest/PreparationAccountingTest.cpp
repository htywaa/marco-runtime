#include "marco/Runtime/Solvers/IDA/PreparationAccounting.h"
#include "gtest/gtest.h"
#include <limits>

using marco::runtime::sundials::ida::PreparationAccounting;

TEST(PreparationAccounting, CumulativeOwnerDoesNotRefundRejectedWork) {
  PreparationAccounting owner;
  ASSERT_TRUE(owner.charge(17, 128));
  ASSERT_TRUE(owner.charge(3, 64));
  EXPECT_EQ(owner.work(), 20u);
  EXPECT_EQ(owner.bytes(), 192u);
  EXPECT_FALSE(owner.charge(std::numeric_limits<uint64_t>::max(), 0));
  EXPECT_EQ(owner.work(), 20u);
  EXPECT_EQ(owner.bytes(), 192u);
  EXPECT_FALSE(owner.charge(0, 0));
}

TEST(PreparationAccounting, RegisteredExtentOverflowIsRejectedBeforeExpansion) {
  uint64_t result = 0;
  EXPECT_TRUE(PreparationAccounting::multiply(192, 192, result));
  EXPECT_EQ(result, 36864u);
  EXPECT_FALSE(PreparationAccounting::multiply(
      std::numeric_limits<uint64_t>::max(), 2, result));
  EXPECT_TRUE(PreparationAccounting::multiply(0,
      std::numeric_limits<uint64_t>::max(), result));
  EXPECT_EQ(result, 0u);
}

TEST(PreparationAccounting, RequiredControlKeepsFiniteCumulativeLimit) {
  PreparationAccounting owner;
  ASSERT_TRUE(owner.chargeControl(999999, 16000000));
  EXPECT_FALSE(owner.chargeControl(1, 1));
  EXPECT_EQ(owner.work(), 999999u);
  EXPECT_EQ(owner.bytes(), 16000000u);
  EXPECT_TRUE(owner.chargeControl(1, 0));
  EXPECT_FALSE(owner.chargeControl(1, 0));
  // Recovery/registration accounting is not optional or control credit.
  // 中文：恢复／注册准备仍独立计费，不受已耗尽的可选／控制额度阻断。
  EXPECT_TRUE(owner.charge(17, 64));
  EXPECT_EQ(owner.work(), 1000017u);
}
