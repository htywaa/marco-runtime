// 中文：隔离可选的并行向量支持，使串行构建也能使用同一调度入口。
// English: Isolate optional parallel vector support behind a scheduling interface shared with serial builds.
#pragma once
#ifdef SUNDIALS_ENABLE

#include <array>
#include <sundials/sundials_nvector.h>

namespace marco::runtime::sundials::ida::vectors {
bool available();
// All four vectors switch together before the very first IDAInit clone.
// 中文：所有权在首次 IDAInit 克隆前一次性交接，绝不混用两类 N_Vector。
bool bind(std::array<N_Vector *, 4> vectors, unsigned workers);
void schedule(unsigned team, unsigned count, void *context,
              void (*invoke)(void *, unsigned));
} // namespace marco::runtime::sundials::ida::vectors
#endif
