// 中文：生成端提供仿射闭包及其输入角色，求解端仍需逐次检查实际数值。
// English: Generated code supplies an affine closure and its input roles. The solver still validates each numerical evaluation.
#ifndef MARCO_RUNTIME_IDA_PUBLICATIONAFFINEV1_H
#define MARCO_RUNTIME_IDA_PUBLICATIONAFFINEV1_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/* Source-proved CLOSED block of the original registered equations. The
 * compiler binds exact domains, actual M and prepared source dependencies;
 * runtime never infers affinity from a sampled Jacobian. Handles refer to the
 * existing immutable registry. Metadata is copied; callback/code lifetime is
 * the original model lifetime. No existing ABI or ownership is replaced.
 * 中文：源证明闭合块；复用原域/句柄/回调，不能由运行点J反推仿射性。 */
typedef struct {
  uint32_t version, descriptorBytes;
  uint64_t variableCount, equationCount;
  const uint64_t *variables, *equations;
  const uint8_t *rateVariables;
} MarcoIDAPublicationAffineV1;

/* Additive execution view. Definition order/maps are supplied by the SAME
 * shared plan used by initialization/C2; they are not a replacement actual M.
 * A map writes relative registered coordinates, UINT64_MAX outside its domain.
 * 中文：附加数值视图；复用共享计划，不改变原实际M或域。 */
typedef struct {
  uint64_t equation, variable, order;
  int32_t diagonal, reserved;
  void (*access)(const int64_t *, uint64_t *);
} MarcoIDAPublicationDefinitionV2;
typedef struct {
  uint32_t version, descriptorBytes;
  uint64_t variableCount, equationCount;
  const uint64_t *variables, *equations;
  const uint8_t *rateVariables;
  uint64_t definitionCount;
  const MarcoIDAPublicationDefinitionV2 *definitions;
} MarcoIDAPublicationAffineV2;

/* V3 transports the shared definition DAG's dependency directory. IDA's
 * legacy Jacobian pattern merges y/y'; a fixed-y view must not interpret a
 * value-only edge as a rate edge. Offsets have definitionCount+1 entries;
 * variables are ORIGINAL registered handles, not numeric guesses. The
 * consumer still evaluates and verifies every excluded original-J entry.
 * 中文：仅运输已有角色依赖；保留V1/V2，源证明不由采样零值替代。 */
typedef struct {
  uint32_t version, descriptorBytes;
  uint64_t variableCount, equationCount;
  const uint64_t *variables, *equations;
  const uint8_t *rateVariables;
  uint64_t definitionCount;
  const MarcoIDAPublicationDefinitionV2 *definitions;
  uint64_t dependencyCount;
  const uint64_t *dependencyOffsets, *dependencyVariables;
} MarcoIDAPublicationAffineV3;

enum MarcoIDAPublicationAffineStatusV1 {
  MARCO_IDA_AFFINE_V1_SUCCESS = 0,
  MARCO_IDA_AFFINE_V1_VERSION = -1,
  MARCO_IDA_AFFINE_V1_BINDING = -2,
  MARCO_IDA_AFFINE_V1_RESOURCE = -3
};
int32_t _MidaRegisterPublicationAffineV1(void *, const MarcoIDAPublicationAffineV1 *);
void _MidaCheckPublicationAffineStatusV1(int32_t);
int32_t _MidaRegisterPublicationAffineV2(void *, const MarcoIDAPublicationAffineV2 *);
int32_t _MidaRegisterPublicationAffineV3(void *, const MarcoIDAPublicationAffineV3 *);
// 中文：序号只定位已有源方程族，偏导值沿用原回调、稀疏槽与种子角色。
/* Ordinals select existing source families. Numeric entries come from their
 * original callbacks and retain their exact CSR coordinates and seed roles. */
typedef struct {
  uint64_t rowOrdinal, variableOrdinal;
  const void *original, *seeded;
} MarcoIDAPublicationPartialV1;
int32_t _MidaBindPublicationPartialsV1(void *, uint32_t version,
    uint32_t elementBytes, uint64_t count, const MarcoIDAPublicationPartialV1 *);
typedef void (*MarcoIDAPublicationAccess)(const int64_t *,uint64_t *);
typedef double (*MarcoIDAPublicationInputValue)(double,const int64_t *);
int32_t _MidaRegisterPublicationInputV1(void *,uint64_t,uint64_t,
    MarcoIDAPublicationAccess,MarcoIDAPublicationInputValue);
#ifdef __cplusplus
}
#endif
#endif
