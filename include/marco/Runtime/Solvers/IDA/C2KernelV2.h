// 中文：原回调确定登记身份，私有回调在局部试探值上求解，实际配对决定消元目标。
// English: Original callbacks establish identity. Private callbacks evaluate trial values and the actual matching selects elimination targets.
#ifndef MARCO_RUNTIME_IDA_C2KERNELV2_H
#define MARCO_RUNTIME_IDA_C2KERNELV2_H
#include <stdint.h>

/* 中文：两个scope槽同时为此值时，绑定既有普通execution group，不创建
 * 虚假epoch。其它值仍是实际已注册domain/epoch；两种模式不能混用。
 * Both scope slots use this tag for an ordinary registered execution group.
 * No synthetic epoch is created. Otherwise they are real registered IDs. */
#define MARCO_C2_ORDINARY_SCOPE_V2 UINT64_MAX

#ifdef __cplusplus
extern "C" {
#endif

/* 中文：V2仅扩展局部求值表示，旧V1布局／符号和完整闭包字段不变。
 * 描述中的ID属于当前IDA实例；context和回调须活到实例销毁。
 * V2 extends a local evaluation representation, never V1 layout/semantics.
 * IDs belong to this IDA instance. Context/callbacks outlive the instance.
 * privateValues follows descriptor variable-block order, block row-major.
 * Equation indices are registered equation coordinates; variable coordinates
 * are block-local, exactly as in existing getters/Jacobian callbacks. */
typedef double (*MarcoC2PrivateResidualV2)(void *, double, const double *, const int64_t *);
typedef double (*MarcoC2PrivateJacobianV2)(void *, double, const double *, const int64_t *,
                                        const uint64_t *, double, uint64_t, const uint64_t *);
typedef double (*MarcoC2PrivateDefinitionV2)(void *, double, const double *, const uint64_t *);
typedef void (*MarcoC2CoordinateMapV2)(const int64_t *, uint64_t *);

// 中文：私有值按变量块登记顺序排列，块内为行主序。方程索引沿用原域，变量索引相对本块。
typedef struct {
  uint64_t variable;
  const void *originalGetter, *originalSetter;
} MarcoC2VariableV2;
typedef struct {
  uint64_t equation;
  const void *originalResidual;
  MarcoC2PrivateResidualV2 evaluate;
  uint64_t selectedVariable;
  MarcoC2CoordinateMapV2 selectedMatching;
} MarcoC2EquationV2;
typedef struct {
  uint64_t equation, variable;
  const void *originalJacobian;
  MarcoC2PrivateJacobianV2 evaluate;
} MarcoC2JacobianV2;
typedef struct {
  uint64_t equation, variable, order;
  int32_t diagonal, reserved;
  MarcoC2CoordinateMapV2 directDefinitionAccess;
  MarcoC2PrivateDefinitionV2 evaluate;
} MarcoC2DefinitionV2;
typedef struct {
  uint32_t version, descriptorBytes;
  uint64_t domain, epoch, executionGroup;
  uint64_t variableCount, equationCount, jacobianCount, definitionCount;
  const MarcoC2VariableV2 *variables;
  const MarcoC2EquationV2 *equations;
  const MarcoC2JacobianV2 *jacobians;
  const MarcoC2DefinitionV2 *definitions;
  void *context;
} MarcoC2KernelV2;

enum MarcoC2RegistrationStatusV2 {
  MARCO_C2_V2_SUCCESS = 0,
  MARCO_C2_V2_VERSION = -1,
  MARCO_C2_V2_BINDING = -2,
  MARCO_C2_V2_RESOURCE = -3,
  MARCO_C2_V2_INTERNAL = -4,
  MARCO_C2_V2_CALLBACK = -5
};

/* 中文：前者附加运输同一真实M；后者须在普通注册全部完成后调用并检查返回。
 * Transport the same actual M additively. Register V2 only after ordinary
 * registration completes; generated code must check every return status. */
int32_t _MidaSetConstraintEquationMatchingV1(void *owner, uint64_t domain,
    uint64_t epoch, uint64_t group, uint64_t equation, uint64_t variable,
    MarcoC2CoordinateMapV2 matching);
/* Source producer's actual M plus keep obligation, including absorbed support
 * that deliberately has no semantic-component catalog entry. No role choice. */
int32_t _MidaSetConstraintEquationMatchingV2(void *owner, uint64_t domain,
    uint64_t epoch, uint64_t group, uint64_t equation, uint64_t variable,
    MarcoC2CoordinateMapV2 matching, uint32_t protectedRow);
int32_t _MidaRegisterC2KernelV2(void *owner, const MarcoC2KernelV2 *);
/* Generated registration consumes each status through this checked boundary.
 * 中文：生成入口显式检查返回值；失败在数值初始化前诊断并非零终止。 */
void _MidaCheckC2StatusV2(int32_t status);

#ifdef __cplusplus
}
#endif
#endif
