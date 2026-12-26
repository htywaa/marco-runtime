#pragma once
#include "marco/Runtime/Multithreading/ThreadPool.h"
#include <algorithm>
#include <array>
#include <cfenv>
#include <cstdint>
#include <exception>

namespace marco::runtime::sundials::tiles {
// The caller owns this pool. Never enter from a pool job. Only use for
// disjoint pure tiles, never for model callbacks with unknown write sets.
// 调用者持有池，禁止工作线程重入。分块只覆盖已证无状态且写集合互斥的计算。
constexpr unsigned limit = 8;
inline unsigned capacity(ThreadPool *pool) {
  return pool ? std::min(limit, pool->getNumOfThreads()) : 1u;
}

// Optional synchronous executor of the same logical tiles. It never owns
// the callback context, the numeric environment or the error ordering.
// 中文：只替代派发和联结，浮点环境、逻辑切片及错误归并规则保持不变。
using Dispatch=void (*)(unsigned,unsigned,void *,void (*)(void *,unsigned));
template <class Body>
int run(ThreadPool &pool, unsigned count, uint64_t size, Body &&body,
        Dispatch dispatch=nullptr) {
  if (!size || !count || count > size || count > capacity(&pool))
    return -1;
  if (count == 1)
    return body(0, 0, size);

  // Preserve the calling thread's environment, including denormal handling.
  // Fold exceptions and failure codes in logical order after joining all work.
  // 复制舍入和次正规数环境。等待全部任务后按编号合并浮点标志与错误。
  std::fenv_t caller;
  if (std::fegetenv(&caller)) return -1;
  struct Result {
    int code = -1, flags = 0;
    std::exception_ptr failure;
  };
  std::array<Result,limit> results;
  const auto width = size / count, extra = size % count;
  // 中文：每个分块继承调用者的浮点环境并单独记录异常，退出时恢复工作线程的环境。
  // English: Each tile inherits the caller's floating-point environment and records exceptions before restoring the worker's environment.
  auto invoke = [&](unsigned id) {
    auto &r = results[id];
    std::fenv_t saved;
    if (std::fegetenv(&saved)) return;
    if (std::fesetenv(&caller) == 0) {
      const uint64_t begin = id * width + std::min<uint64_t>(id, extra);
      try {
        r.code = body(id, begin, begin + width + (id < extra));
      } catch (...) { r.failure = std::current_exception(); }
      r.flags = std::fetestexcept(FE_ALL_EXCEPT);
    }
    if (std::fesetenv(&saved)) r.code = -1;
  };
  if (dispatch) {
    dispatch(capacity(&pool),count,&invoke,[](void *ctx,unsigned i) {
      (*static_cast<decltype(invoke)*>(ctx))(i);
    });
  } else {
    try {
      for (unsigned id = 1; id < count; ++id)
        pool.async([&, id] { invoke(id); });
      invoke(0);
    } catch (...) {
      pool.wait();
      throw;
    }
    pool.wait();
  }
  for (unsigned i = 0; i < count; ++i) {
    auto &r = results[i];
    const int raised = r.flags & ~std::fetestexcept(FE_ALL_EXCEPT);
    if (raised) std::feraiseexcept(raised);
    if (r.failure) std::rethrow_exception(r.failure);
    if (r.code) return r.code;
  }
  return 0;
}
} // namespace marco::runtime::sundials::tiles
