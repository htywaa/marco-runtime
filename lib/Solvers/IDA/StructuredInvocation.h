#pragma once
#include "StructuredKernelRegistry.h"
#include "ColorStream.h"
#include <array>
#include <cstddef>
#include <vector>

namespace marco::runtime::sundials::ida { struct TerminalField; }
namespace marco::runtime::sundials::ida::structured {
// One frame belongs to the serial owner of the current IDA invocation. The
// V1/V2/V3 thunks have no context parameter. Only their caller uses the lease.
// Workers receive the existing range descriptor; no worker reads this TLS.
// 旧调用约定没有上下文参数。只有调用线程借用实例工作区，分块线程只读本次描述符。
struct Counters {
  uint64_t calls = 0, parallel = 0, points = 0, maxTiles = 0;
  std::array<uint64_t, 4> ranks{};
};

struct Frame {
  ~Frame();
  // Only callback-owned frames have an attached scratch owner.
  // 中文：普通批帧不借用标量回调的私有种子。
  struct CallbackWorker *callback = nullptr;
  uint64_t elements = 0;
  std::vector<double> values;
  Counters counts;
  TerminalField *capture = nullptr;
  bool terminalSeen = false;
  bool vectorTeam = false;
  ColorStream stream;
};

// 中文：嵌套调用退出时恢复上一层绑定，禁止把临时借用留给后续回调。
// English: Restore the previous binding on scope exit so nested calls cannot leak a lease to the next callback.
class Invocation {
public:
  Invocation(Frame &frame, ThreadPool &pool);
  ~Invocation();
  Invocation(const Invocation &) = delete;
  Invocation &operator=(const Invocation &) = delete;

  Frame &frame;
  ThreadPool &pool;
  int32_t status = 0;
  static Invocation *current() noexcept;
private:
  Invocation *previous;
};

// Rectangular sweeps can read a boundary plane or a halo, neither of
// which has the flat extent of the output tile. Validate whole-view bounds.
// 只读输入可为边界面或带晕区的场，包络校验按实际分配长度进行。
bool validFields(const MarcoRangeKernelDesc &d, int64_t &points) noexcept;
} // namespace marco::runtime::sundials::ida::structured

extern "C" {
void marcoIDAReserveFrame(void *instance, int64_t elements);
double *marcoIDABorrowFrame(int64_t elements);
int32_t marcoIDAFrameStatus();
void marcoIDAExecuteTiles(MarcoRangeKernelFn fn, const MarcoRangeKernelDesc *d,
                          double time, int64_t weight);
}
