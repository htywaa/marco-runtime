#include "CallbackFrames.h"
#include "StablePointValues.h"
#include "marco/Runtime/Support/BuiltInFunctions.h"
#include "marco/Runtime/Support/MemoryManagement.h"
#include "gtest/gtest.h"
#include <array>
#include <thread>

namespace marco::runtime::sundials::ida {
namespace {
// This leaf contains no RAII cleanup. It exercises the same low-level
// boundaries as private code, including the pre-diagnostic exit.
// 中文：和生成函数一样只使用平凡局部变量，验证首次可见效果前退出。
bool attempt(isolated::Call &state, unsigned kind) {
  if (setjmp(state.escape))
    return false;
  switch (kind) {
  case 0: {
    void *p = marco_malloc(23);
    if (p != state.base || marco_malloc(0))
      return false;
    marco_free(p);
    break;
  }
  case 1:
    marco_malloc(1000000);
    break;
  case 2:
    marco_free(&state);
    break;
  case 3:
    _Massert_void_i1_pvoid_i64(false, nullptr, 1);
    break;
  case 4:
    _MmemoryPoolGet_pvoid_i64_i64(state.pool, 0);
    break;
  case 5:
    _Mstring_convert_pvoid_f64(1.0);
    break;
  }
  return true;
}

TEST(CallbackFrames, ColumnChecksAreTraversalPrivate) {
  const uint64_t tag = (uint64_t(1) << 63) | 1;
  StablePointValues storage;
  StablePointLease::Reserve pay = [](auto, auto) { return true; };
  int key = 0;
  ASSERT_EQ(CallbackFrames::borrow(&key, tag), nullptr);
  {
    StablePointLease first(&storage, pay);
    auto *slot = CallbackFrames::borrow(&key, tag);
    ASSERT_NE(slot, nullptr);
    ASSERT_EQ(*slot, 0u);
    *slot = 31;
    EXPECT_EQ(CallbackFrames::borrow(&key, tag), slot);
    {
      StablePointLease nested(&storage, pay);
      EXPECT_EQ(CallbackFrames::borrow(&key, tag), nullptr);
    }
    EXPECT_EQ(*slot, 31u);
    first.finish();
  }
  {
    // A numerical generation may serve multiple sweeps; a bit may not.
    StablePointLease retained(&storage, pay, 17);
    EXPECT_EQ(CallbackFrames::borrow(&key, tag), nullptr);
    retained.finish();
  }
  {
    StablePointLease fresh(&storage, pay);
    auto *slot = CallbackFrames::borrow(&key, tag);
    ASSERT_NE(slot, nullptr);
    EXPECT_EQ(*slot, 0u);
  }
}

TEST(CallbackFrames, OnlyCurrentFramesMayLendSeeds) {
  std::array<uint64_t, 2> ids{0, 1};
  std::array<double, 2> slots{5., 7.};
  std::array<double *, 2> buffers{slots.data(), slots.data() + 1};
  isolated::Call state;
  state.ids = ids.data();
  state.seeds = buffers.data();
  state.pool = 5;
  state.count = 1;
  auto load = [&](uint64_t pool, uint64_t index) -> double * {
    if (setjmp(state.escape))
      return nullptr;
    return static_cast<double *>(_MmemoryPoolGet_pvoid_i64_i64(pool, index));
  };
  isolated::Call::current = &state;
  auto *a = load(5, 0);
  auto *b = load(5, 1);
  auto *c = load(4, 0);
  state.count = 2;
  auto *d = load(5, 1);
  isolated::Call::current = nullptr;
  EXPECT_EQ(a, buffers[0]);
  EXPECT_EQ(b, nullptr);
  EXPECT_EQ(c, nullptr);
  EXPECT_EQ(d, buffers[1]);
}

TEST(CallbackFrames, BoundariesPrecedeEffects) {
  alignas(std::max_align_t) std::array<std::byte, 128> space{};
  isolated::Call state;
  state.base = space.data();
  state.available = space.size();
  ASSERT_EQ(isolated::Call::current, nullptr);
  for (unsigned i = 0; i < 6; ++i) {
    state.used = 0;
    isolated::Call::current = &state;
    bool ok = attempt(state, i);
    isolated::Call::current = nullptr;
    EXPECT_EQ(i == 0, ok);
  }
  auto *p = marco_malloc(23);
  ASSERT_NE(nullptr, p);
  EXPECT_NE(space.data(), p);
  marco_free(p);
}

#ifdef THREADS_ENABLE
TEST(CallbackFrames, SimultaneousLoansDoNotAlias) {
  std::array<std::byte *, 4> result{};
  std::array<std::thread, 4> team;
  alignas(std::max_align_t) std::array<std::byte, 512> space{};
  for (unsigned i = 0; i < team.size(); ++i)
    team[i] = std::thread([&, i]() {
      isolated::Call s;
      s.base = space.data() + 128 * i;
      s.available = 128;
      isolated::Call::current = &s;
      result[i] = static_cast<std::byte *>(marco_malloc(32));
      marco_free(result[i]);
      isolated::Call::current = nullptr;
    });
  for (auto &t : team)
    t.join();
  for (unsigned i = 0; i < result.size(); ++i)
    EXPECT_EQ(space.data() + 128 * i, result[i]);
  EXPECT_EQ(isolated::Call::current, nullptr);
}
#endif
} // namespace
} // namespace marco::runtime::sundials::ida
