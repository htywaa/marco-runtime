// 中文：将切片内的逻辑编号映射回物理块，保留原块的行间距。
// English: Map logical slice ordinals back to the physical block using the strides of the full allocation.
#ifndef MARCO_RUNTIME_IDA_SUBBLOCK_VIEW_V1_H
#define MARCO_RUNTIME_IDA_SUBBLOCK_VIEW_V1_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
enum { MARCO_SLICE_VIEW_MAX_RANK_V1 = 16 };
// Coordinates are zero-based in an existing physical block. A view owns no data.
// 半开轴区间均以已登记块的首坐标为零点，视图不拥有任何数值数据。
typedef struct {
  uint64_t physicalVarHandle;
  uint32_t rank;
  uint32_t reserved;
  int64_t begin[MARCO_SLICE_VIEW_MAX_RANK_V1];
  int64_t end[MARCO_SLICE_VIEW_MAX_RANK_V1];
  int64_t stride[MARCO_SLICE_VIEW_MAX_RANK_V1];
} MarcoVarSliceViewV1;
// Failure leaves both outputs untouched. No allocation, no trial-local copy.
// 失败不写结果。offset 为块内行主序线性位置，size 为视图的精确基数。
int32_t marcoVarSliceOffsetV1(const MarcoVarSliceViewV1 *view, uint64_t handle,
                              uint32_t rank, const uint64_t *shape,
                              uint64_t ordinal, uint64_t *offset, uint64_t *size);
#ifdef __cplusplus
}
#endif
#endif
