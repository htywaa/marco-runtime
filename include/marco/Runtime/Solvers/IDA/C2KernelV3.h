// 中文：同一方程可分担多段直接定义，消费者仍须按实际配对恢复原行。
// English: An equation may supply multiple direct-definition fragments. Consumers still recover original rows using the actual matching.
#ifndef MARCO_RUNTIME_IDA_C2KERNELV3_H
#define MARCO_RUNTIME_IDA_C2KERNELV3_H
#include "marco/Runtime/Solvers/IDA/C2KernelV2.h"

/* V3 reuses the explicit V2 layout and callbacks, but admits disjoint row
 * fragments of a definition equation. Only a directDefinitionAccess may
 * return UINT64_MAX in every output coordinate to mark an inactive row.
 * Actual matching maps remain total. Referenced definition rows must be
 * covered exactly once, including across different real variable handles.
 * 中文：V3仅增加定义行片段语义；旧入口／布局不变，实际M仍是总映射。
 * 全坐标MAX仅表示本定义片段不含该行；所有被引用定义行必须恰覆盖一次。 */
typedef MarcoC2KernelV2 MarcoC2KernelV3;
#ifdef __cplusplus
extern "C" {
#endif
int32_t _MidaRegisterC2KernelV3(void *owner, const MarcoC2KernelV3 *);
void _MidaCheckC2StatusV3(int32_t status);
#ifdef __cplusplus
}
#endif
#endif
