// 中文：将区间合法性与连续行调度分开，调度只能缩短已证明的调用范围。
// English: Separate range validation from run scheduling. Scheduling may only shorten a proven invocation range.
#pragma once
#include "marco/Runtime/Solvers/IDA/StructuredKernelABI.h"
namespace marco::runtime { class ThreadPool; }
namespace marco::runtime::sundials::ida::structured {
// end is exclusive, including for negative logical lower bounds.
// 盒及地址运算须先验界；核只接收本次绑定的借用视图。
bool volume(const MarcoRangeKernelDesc &desc, int64_t &count) noexcept;
bool valid(const MarcoRangeKernelDesc &desc, int64_t begin, int64_t end) noexcept;
int execute(MarcoRangeKernelFn fn, const MarcoRangeKernelDesc &desc, double time,
            int64_t begin, int64_t end, void *scratch = nullptr);
// These are ordinal bindings inside the already validated C2 registration.
// No numerical values or solver decisions are retained in this directory.
// 绑定已有目录的顺序，作用域止于本组基。不得复用一次试探的值。
struct Family {
  uint64_t lhs, rhs;
  MarcoRangeKernelFn residual, recover;
};
struct Lane {
  const Family *family = nullptr;
  uint64_t lhs = 0, rhs = 0;
};
struct Run {
  uint64_t length = 0, left = 0, right = 0, target = 0;
  MarcoRangeKernelFn fn = nullptr;
};
// Start only if both input positions advance by one. A write run also
// requires a single direction and disjoint source and destination blocks.
// 不合格片段不扩包；只让同族连续片段替代原调用。
void plan(const Lane *lanes, uint64_t n, Run *runs);
void planCopy(Run &run, const Run *next, const Lane &lane, uint64_t target,
              const Lane *nextLane);
int dispatch(const Run &run, unsigned role, double t, const double *point,
             double *out, int64_t size, ThreadPool *pool = nullptr);
} // namespace marco::runtime::sundials::ida::structured
