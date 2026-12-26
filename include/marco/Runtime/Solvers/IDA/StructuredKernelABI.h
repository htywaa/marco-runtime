// 中文：生成端描述完整计算域，执行端在同一域内按扁平行号分配互斥写区。
// English: Generated code describes the full domain. The executor assigns disjoint output tiles by flat row index.
#ifndef MARCO_RUNTIME_SOLVERS_IDA_STRUCTUREDKERNELABI_H
#define MARCO_RUNTIME_SOLVERS_IDA_STRUCTUREDKERNELABI_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

enum MarcoKernelRole {
  MARCO_RANGE_RESIDUAL = 1,
  MARCO_RANGE_JACOBIAN_COLOR = 2,
  MARCO_RANGE_C2_RECOVER = 4,
  MARCO_RANGE_PUBLICATION_AFFINE = 8,
  // Terminal F only, added to MARCO_RANGE_RESIDUAL. No layout change.
  // 仅整族最后一次写出可附该位。普通调用约定保持不变。
  MARCO_RANGE_SEPARABLE_RHS = 16
};

// Borrowed through one invocation only. Flat rows follow the lexicographic
// order of the exact box. Slice offset and stride count doubles (not bytes).
// 坐标按盒内字典序扁平化。视图仅在本次调用有效，不得跨试探、基或事件侧。
typedef struct MarcoStridedSlice {
  double *data;
  int64_t offset;
  int64_t stride;
  int64_t extent;
} MarcoStridedSlice;

typedef struct MarcoRangeKernelDesc {
  uint32_t roleFlags;
  uint32_t rank;
  int64_t  lower[4];
  int64_t  upper[4];
  int64_t  step[4];
  const MarcoStridedSlice *inputs;   uint32_t numInputs;
  const MarcoStridedSlice *outputs;  uint32_t numOutputs;
  const void *auxConstTable;
} MarcoRangeKernelDesc;


// 中文：核只处理半开区间内的行。临时区随调用借用，失败由调用者处理。
// English: A kernel handles only its half-open row interval. It borrows scratch for this call and reports failure to the caller.
typedef int32_t (*MarcoRangeKernelFn)(
    double time,
    const MarcoRangeKernelDesc *desc,
    int64_t tileBegin,
    int64_t tileEnd,
    void *threadScratch);

#ifdef __cplusplus
}
#endif
#endif
