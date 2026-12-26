// 中文：在局部核上绑定条件角色和外部偏导，保留原行、映射与数值回调的身份。
// English: Bind conditional roles and exterior partials to a local kernel without changing the identity of rows, maps or callbacks.
#ifndef MARCO_RUNTIME_IDA_C2KERNELV4_H
#define MARCO_RUNTIME_IDA_C2KERNELV4_H
#include "marco/Runtime/Solvers/IDA/C2KernelV2.h"
#include "marco/Runtime/Solvers/IDA/JacobianSeedsV1.h"

#ifdef __cplusplus
extern "C" {
#endif
/* Source-bound condition roles, not a new state selection. The actual M map
 * is identical to the corresponding original equation directory entry.
 * 中文：来源绑定的条件角色；复用原实际M，不重新选择状态或owner。 */
enum MarcoC2ConditionRoleV4 {
  MARCO_C2_POSITION_V4=1, MARCO_C2_TANGENT_V4=2, MARCO_C2_HIGHEST_V4=3
};
typedef struct {
  uint64_t equation, variable, order;
  uint32_t role, reserved;
  MarcoC2CoordinateMapV2 selectedMatching;
} MarcoC2ConditionV4;
typedef struct {
  MarcoC2KernelV2 original;
  uint64_t conditionCount;
  const MarcoC2ConditionV4 *conditions;
} MarcoC2KernelV4;
/* original.version=4; descriptorBytes=sizeof(MarcoC2KernelV4). Original
 * complete F/J and partial direct-definition semantics remain those of V3.
 * Registration copies the directory; callback/context lifetime is unchanged.
 * 中文：根尺寸为V4，完整F/J及定义片段延续V3；复制目录，回调寿命不变。 */
int32_t _MidaRegisterC2KernelV4(void *,const MarcoC2KernelV4 *);
void _MidaCheckC2StatusV4(int32_t);
/* Optional source-proved change of residual basis in a registered V4 group.
 * The old residual remains callable at physical commits. Inactive source
 * indices map to UINT64_MAX on every representative axis.
 * 中文：配对与源回调保持；仅在已证域运输一条行的闭合责任。 */
int32_t _MidaRegisterC2RowTransportV1(void *instance, uint64_t domain,
    uint64_t epoch, uint64_t group, uint64_t equation, uint64_t representative,
    uint64_t outerEquation, MarcoC2CoordinateMapV2 map, uint64_t count);
// 中文：初始化前复制可选主元表，按真实配对和原行下标求值。外部值与率仅借用一次。
/* An optional directory on an existing V4 group. Each value callback
 * isolates the source-certified literal pivot on the original row indices
 * and actual M. The instance copies this table before initialization.
 * Fixed exterior values/rates are borrowed for one private evaluation only. */
typedef struct {
  uint64_t equation, variable;
  double diagonal;
  MarcoC2PrivateResidualV2 value;
} MarcoC2FixedExteriorRowV1;
int32_t _MidaRegisterC2FixedExteriorV1(void *instance,uint64_t domain,uint64_t epoch,
    uint64_t group,uint64_t rowBytes,uint64_t count,const MarcoC2FixedExteriorRowV1 *rows);
// 中文：稳定侧偏导沿用原组的证明、行和恢复约定，数值仅在本次私有线性化内有效。
/* Additive stable-side binding. The existing group owns the source proof,
 * original local F/J, exact accesses and recovery. Bind the exterior callbacks
 * to those same rows. Numeric values never outlive a private linearization. */
typedef struct {
  uint64_t equation, variable;
  const void *original;
  MarcoIDASeededJacobianV1 seeded;
  MarcoIDAIndexedJacobianV1 indexed;
} MarcoC2StablePartialV1;
int32_t _MidaRegisterC2StableBlockV1(void *instance, uint64_t domain, uint64_t epoch,
    uint64_t group, uint64_t rowCount, const uint64_t *rows, uint64_t entryBytes,
    uint64_t partialCount, const MarcoC2StablePartialV1 *partials);
#ifdef __cplusplus
}
#endif
#endif
