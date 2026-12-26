#pragma once
#include <csetjmp>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

// An IDA tile enters only code with a compiler-checked leaf call graph.
// The guard lives *inside* the C++ worker, immediately around a generated
// C scalar function. No C++ cleanup, diagnostic or external call can be
// crossed on a decline. The caller replays on the owning thread in order.
// 中文：只包围已验证的纯生成 C 调用栈，在任何可见效果之前退出。
// 不跨越 C++ 析构或未知调用，按原顺序由调用线程重新执行。
namespace marco::runtime::isolated {
// 中文：帧及跳转目标只对本线程当前的受保护调用有效，不能跨任务保留。
// English: The frame and jump target are valid only for the current guarded call on this thread.
struct Call {
  static thread_local Call *current;
  std::jmp_buf escape;
  std::byte *base = nullptr;
  size_t available = 0, used = 0;
  uint64_t pool = 0;
  const uint64_t *ids = nullptr;
  double *const *seeds = nullptr;
  uint64_t count = 0;

  [[noreturn]] void decline() { std::longjmp(escape, 1); }

  // Only ephemeral, non-escaping buffers. A full or foreign allocation
  // cannot borrow from the heap or release somebody else's storage.
  // 中文：仅借用本次调用的非逃逸区，超额或外部指针一律退出。
  void *take(int64_t bytes) {
    if (!bytes)
      return nullptr;
    if (bytes < 0 || used > available || size_t(bytes) > available - used)
      decline();
    auto *result = base + used;
    used += (size_t(bytes) + alignof(std::max_align_t) - 1) &
            ~(alignof(std::max_align_t) - 1);
    return result;
  }
  void release(void *p) {
    if (p && uintptr_t(p) - uintptr_t(base) >= used)
      decline();
  }
};
} // namespace marco::runtime::isolated
