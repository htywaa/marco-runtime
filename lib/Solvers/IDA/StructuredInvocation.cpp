// 中文：调用线程把已有区间核绑定到当前实例，工作线程只接收切片所需的实参。
// English: Bind range kernels to the current instance on the calling thread. Workers receive only the arguments needed by their tiles.
#ifdef SUNDIALS_ENABLE
#include "StructuredInvocation.h"
#include "KrylovVectors.h"
#include "DeviceField.h"
#include "../SolverTiles.h"
#include "marco/Runtime/Solvers/IDA/Instance.h"
#include "marco/Runtime/Simulation/Options.h"
#include <algorithm>
#include <cmath>
#include <iostream>

namespace marco::runtime::sundials::ida {
namespace structured {
Frame::~Frame() {
  if (!counts.calls) return;
  std::cerr << "[ida-structured] elements=" << elements << " calls=" << counts.calls
            << " parallel=" << counts.parallel << " tiles=" << counts.maxTiles
            << " points=" << counts.points << " rank1=" << counts.ranks[1]
            << " rank2=" << counts.ranks[2] << " rank3=" << counts.ranks[3] << "\n";
}
static thread_local Invocation *active = nullptr;
Invocation *Invocation::current() noexcept { return active; }
Invocation::Invocation(Frame &f, ThreadPool &p)
    : frame(f), pool(p), previous(active) {
  active = this;
}
Invocation::~Invocation() { active = previous; }
} // namespace structured

void IDAInstance::reserveStructuredFrame(int64_t elements) {
  // All vector-families run synchronously. Reserve the largest live frame
  // just once at preparation, never while executing a residual or direction.
  // 只登记临时区上界，不保存数值结果。准备期由实例统一付费并分配。
  if (initialized || elements < 1 || elements > (1 << 21) ||
      frameElements) {
    batchResidualRegistrationValid = false;
    return;
  }
  frameElements = uint64_t(elements);
}

bool IDAInstance::prepareStructuredFrame() {
  if (!frameElements || structuredFrame) return true;
  const uint64_t n = frameElements;
  if (!chargeRequiredPreparation(n, sizeof(double)*n + sizeof(structured::Frame) + 64))
    return false;
  structuredFrame = std::make_shared<structured::Frame>();
  structuredFrame->elements = n;
  structuredFrame->values.resize(n);
  return true;
}
} // namespace marco::runtime::sundials::ida

using namespace marco::runtime::sundials;
using namespace marco::runtime::sundials::ida;

extern "C" void marcoIDAReserveFrame(void *instance, int64_t elements) {
  static_cast<IDAInstance *>(instance)->reserveStructuredFrame(elements);
}
extern "C" double *marcoIDABorrowFrame(int64_t elements) {
  auto *owner = structured::Invocation::current();
  if (!owner || elements <= 0 ||
      uint64_t(elements) > owner->frame.values.size()) return nullptr;
  return owner->frame.values.data();
}
extern "C" int32_t marcoIDAFrameStatus() {
  auto *owner = structured::Invocation::current();
  return owner ? owner->status : -1;
}

extern "C" void marcoIDAExecuteTiles(MarcoRangeKernelFn fn,
                                     const MarcoRangeKernelDesc *d,
                                     double time, int64_t weight) {
  auto *owner = structured::Invocation::current();
  if (!owner || owner->status) return;
  int64_t n = 0;
  if (!fn || !d || weight < 1 || weight > 4096 || !std::isfinite(time) ||
      !structured::validFields(*d, n)) {
    owner->status = -1;
    return;
  }
  if (d->roleFlags & MARCO_RANGE_SEPARABLE_RHS) {
    // Only scheduling evidence: the actual callback must certify again
    // during extraction. This flag cannot grant a new solver admission.
    // 仅供调度预选。真正接入必须从本次 F 回调重新认证。
    owner->frame.terminalSeen = true;
    if (owner->frame.capture && !owner->frame.capture->observe(*d)) {
      owner->status = -1;
      return;
    }
  }
  // Trigger by useful work, not by model or array identity. CPU-only
  // direct calls keep their original operation order. Workers never write
  // prepared primals, share seed ownership or perform a scalar retry.
  // 仅按计算工作量切片。预备值、种子归属和失败回滚仍由调用者管理。
  // Require at least 4096 elements per worker. Smaller proven kernels
  // still use the identical descriptor with one synchronous invocation.
  // 小片的同步成本高于计算，仍走同一描述符，不另存标量副本。
  const uint64_t grain = std::max<int64_t>(4096, 32768 / weight);
  unsigned threads = std::max<uint64_t>(
      1, std::min<uint64_t>(tiles::capacity(&owner->pool), n / grain));
  if (marco::runtime::simulation::getOptions().profiling) {
    auto &c = owner->frame.counts;
    ++c.calls;
    ++c.ranks[d->rank];
    c.parallel += threads > 1;
    c.points += n;
    c.maxTiles = std::max<uint64_t>(c.maxTiles, threads);
  }
  owner->status = tiles::run(owner->pool, threads, n,
      [&](unsigned, int64_t first, int64_t last) {
        return fn(time, d, first, last, nullptr);
      },owner->frame.vectorTeam ? vectors::schedule : nullptr);
}
#endif
