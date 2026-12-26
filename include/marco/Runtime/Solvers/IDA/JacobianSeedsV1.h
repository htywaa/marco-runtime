// 中文：将值方向和率方向绑定到同一份导数正文，保留原回调作为身份依据。
// English: Bind value and rate directions to one derivative body, using the legacy callback to establish identity.
#ifndef MARCO_RUNTIME_IDA_JACOBIANSEEDSV1_H
#define MARCO_RUNTIME_IDA_JACOBIANSEEDSV1_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Independent weights for the SAME typed body as the legacy callback.
 * 中文：绑定原Jacobian，不以J相减或额外primal调用补率列。 */
typedef double (*MarcoIDASeededJacobianV1)(double, const int64_t *,
    const uint64_t *, double, double, uint64_t, const uint64_t *);

/* Row-major tables contain count * registeredRank indices. Explicit strides
 * are the registered storage ranks, which can include the existing unit axis
 * for a scalar callback with NO semantic indices. Do not infer one from the
 * other. Weight/output
 * arrays contain count entries. All inputs belong to one current trial.
 * Output is caller-private scratch: ANY nonzero return invalidates all of it.
 * The adapter traverses index pairs, never expands the semantic graph.
 * 中文：显式索引表供域／块消费者使用，失败的部分scratch不得发布。 */
typedef int32_t (*MarcoIDAIndexedJacobianV1)(double, uint64_t,
    const int64_t *, uint64_t, const uint64_t *, uint64_t,
    const double *, const double *,
    uint64_t, const uint64_t *, double *);

typedef struct {
  uint32_t version, descriptorBytes;
  uint64_t equationRank, variableRank, seedCount;
  const void *legacyJacobian;
  MarcoIDASeededJacobianV1 evaluate;
  MarcoIDAIndexedJacobianV1 evaluateIndexed;
} MarcoIDAJacobianSeedsV1;

enum MarcoIDAJacobianSeedsStatusV1 {
  MARCO_IDA_SEEDS_V1_SUCCESS = 0,
  MARCO_IDA_SEEDS_V1_VERSION = -1,
  MARCO_IDA_SEEDS_V1_BINDING = -2,
  MARCO_IDA_SEEDS_V1_RESOURCE = -3,
  MARCO_IDA_SEEDS_V1_CALLBACK = -4
};

// 中文：在原登记后复制元数据。描述符可随即释放，函数必须比实例活得更久。
/* Copies immutable metadata after legacy registration; frozen before numeric
 * initialization. Callbacks outlive the instance, descriptors need not.
 * Existing opaque C handles, symbols and signatures are unchanged. */
int32_t _MidaRegisterJacobianSeedsV1(void *, uint64_t, uint64_t,
                                   const MarcoIDAJacobianSeedsV1 *);
/* Additive compact binding after legacy registration: ranks/seed counts come
 * from that exact registration, not a second serialized directory. The
 * supplied legacy pointer must still match. Full V1 descriptors remain valid.
 * 中文：复用原登记目录；类型化生产端和Runtime分别核对实际句柄与旧回调。 */
int32_t _MidaBindJacobianSeedsV1(void *, uint64_t, uint64_t, const void *,
                              MarcoIDASeededJacobianV1, MarcoIDAIndexedJacobianV1);
void _MidaCheckJacobianSeedsStatusV1(int32_t);
#ifdef __cplusplus
}
#endif
#endif
