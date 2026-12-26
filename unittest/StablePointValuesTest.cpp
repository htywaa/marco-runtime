#include "../lib/Solvers/IDA/StablePointValues.h"
#include "gtest/gtest.h"

namespace {
using namespace marco::runtime::sundials::ida;

TEST(StablePointValues, BorrowedTablesRemainBounded) {
  StablePointValues pool;
  unsigned tokens[4]{};
  uint64_t work = 0;
  auto charge = [&](uint64_t w, uint64_t bytes) {
    EXPECT_GE(bytes, (w - 1) * sizeof(uint64_t));
    work += w;
    return true;
  };
  auto *p = pool.borrow(tokens, 2345, charge, 3);
  ASSERT_NE(p, nullptr);
  p[2344] = 42;
  EXPECT_NE(pool.borrow(tokens + 1, 8192 - 2345, charge, 3), nullptr);
  EXPECT_EQ(work, 8194u);
  EXPECT_EQ(pool.borrow(tokens + 2, 1, charge, 3), nullptr);
  EXPECT_EQ(pool.borrow(tokens + 3, UINT64_MAX, charge, 3), nullptr);
  EXPECT_EQ(work, 8194u);
  EXPECT_EQ(pool.borrow(tokens, 2345, charge, 3)[2344], 42u);
  EXPECT_EQ(pool.borrow(tokens, 2345, charge, 4)[2344], 0u);
  EXPECT_THROW(pool.borrow(tokens, 2346, charge, 4), std::logic_error);
}

TEST(StablePointValues, NoPartialBindingOnChargeDenial) {
  StablePointValues pool;
  int token = 0;
  EXPECT_EQ(pool.borrow(&token, 513, [](auto, auto) { return false; }), nullptr);
  EXPECT_NE(pool.borrow(&token, 8192, [](auto, auto) { return true; }), nullptr);
}

TEST(StablePointValues, NestedAndAbortedPointTraversals) {
  StablePointValues a, b;
  StablePointLease::Reserve reserve = [](auto, auto) { return true; };
  int token = 0;
  auto borrow = [&] { return StablePointLease::borrow(&token, 700); };
  EXPECT_EQ(borrow(), nullptr);
  {
    StablePointLease top(&a, reserve, 5);
    auto *storage = borrow();
    ASSERT_NE(storage, nullptr);
    storage[699] = 9;
    {
      StablePointLease disabled(nullptr, reserve, 5);
      EXPECT_EQ(borrow(), nullptr);
      StablePointLease third(&a, reserve, 5);
      EXPECT_EQ(borrow(), nullptr);
    }
    {
      StablePointLease nested(&b, reserve, 5);
      EXPECT_EQ(borrow(), nullptr);
    }
    EXPECT_EQ(borrow(), storage);
    top.finish();
  }
  {
    StablePointLease failed(&a, reserve, 5);
    ASSERT_NE(borrow(), nullptr);
    EXPECT_EQ(borrow()[699], 9u);
    // No finish. The next traversal must re-evaluate the original call.
  }
  {
    StablePointLease next(&a, reserve, 5);
    ASSERT_NE(borrow(), nullptr);
    EXPECT_EQ(borrow()[699], 0u);
  }
}
TEST(StablePointValues, TraversalDoesNotPublishOrDisplaceTheCertifiedPoint) {
  StablePointValues certified, local;
  unsigned identity;
  StablePointLease::Reserve pay = [](uint64_t, uint64_t) { return true; };
  auto borrow = [&] { return StablePointLease::borrow(&identity, 32); };
  {
    StablePointLease point(&certified, pay, 9);
    ASSERT_NE(borrow(), nullptr);
    borrow()[4] = 101;
    point.finish();
  }
  for (bool completed : {true, false, true}) {
    StablePointLease traversal(&local, pay);
    ASSERT_NE(borrow(), nullptr);
    ASSERT_EQ(borrow()[4], 0u);
    borrow()[4] = 203;
    {
      StablePointLease nested(&certified, pay, 9);
      EXPECT_EQ(borrow(), nullptr);
    }
    EXPECT_EQ(borrow()[4], 203u);
    if (completed)
      traversal.finish();
  }
  EXPECT_EQ(borrow(), nullptr);
  StablePointLease point(&certified, pay, 9);
  ASSERT_NE(borrow(), nullptr);
  EXPECT_EQ(borrow()[4], 101u);
}

TEST(StablePointValues, ReturnOnlyAtOwnerEquationBoundary) {
  StablePointValues pool;
  unsigned tokens[5]{};
  uint64_t work = 0;
  StablePointLease::Reserve pay = [&](uint64_t w, uint64_t) {
    work += w;
    return true;
  };
  StablePointLease owner(&pool, pay, 7);
  owner.selectEquation(0);
  auto *first = owner.borrow(tokens, 3072);
  auto *second = owner.borrow(tokens + 1, 5120);
  ASSERT_NE(first, nullptr);
  ASSERT_NE(second, nullptr);
  first[7] = 8;
  second[4096] = 77;
  {
    StablePointLease child(&pool, pay, 7);
    child.selectEquation(1);
    owner.selectEquation(1);
  }
  owner.selectEquation(0);
  EXPECT_EQ(owner.borrow(tokens + 2, 3000), nullptr);
  EXPECT_EQ(first[7], 8u);
  owner.selectEquation(1);
  auto *returned = owner.borrow(tokens + 2, 3000);
  ASSERT_EQ(returned, first);
  EXPECT_EQ(returned[7], 0u);
  EXPECT_THROW(owner.borrow(tokens, 3000), std::logic_error);
  ASSERT_EQ(owner.borrow(tokens + 1, 5120), second);
  EXPECT_EQ(second[4096], 77u);
  EXPECT_EQ(owner.borrow(tokens + 3, 1), nullptr);
  returned[7] = 55;
  owner.selectEquation(2);
  ASSERT_EQ(owner.borrow(tokens, 3072), first);
  EXPECT_EQ(first[7], 0u);
  EXPECT_EQ(work, 8195u);
}

TEST(StablePointValues, DeniedMetadataDoesNotDisplaceOldLayout) {
  StablePointValues pool;
  unsigned tokens[2]{};
  StablePointLease::Reserve pay = [](uint64_t w, uint64_t) { return w > 1; };
  StablePointLease owner(&pool, pay, 8);
  owner.selectEquation(3);
  auto *a = owner.borrow(tokens, 8192);
  ASSERT_NE(a, nullptr);
  a[8191] = 9;
  owner.selectEquation(4);
  EXPECT_EQ(owner.borrow(tokens + 1, 8192), nullptr);
  ASSERT_EQ(owner.borrow(tokens, 8192), a);
  EXPECT_EQ(a[8191], 9u);
}
} // namespace
