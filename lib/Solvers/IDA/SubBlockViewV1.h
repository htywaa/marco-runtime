#pragma once
#include "marco/Runtime/Solvers/IDA/SubBlockViewV1.h"
#include <vector>
#include <utility>
namespace marco::runtime::sundials::ida {
// Lifetime: one pending active execution group. The actual M supplied for this
// epoch is the only owner of pairing. Partial writes cannot be published.
// 生命周期仅限一次待提交的执行组准备。仅从当前 epoch 实际 M 读取配对。
class SliceWriters {
  std::vector<unsigned char> claimed;
  uint64_t outstanding = 0;
  bool failed = false;
public:
  explicit SliceWriters(uint64_t n) : claimed(n) {}
  bool write(uint64_t base, uint64_t physicalSize, uint64_t offset);
  bool complete() const { return !failed && outstanding==0; }
};
using SliceRows = std::vector<std::pair<uint64_t,std::vector<int64_t>>>;
using SliceMap = void (*)(const int64_t *,uint64_t *);
// 中文：原行绑定必须覆盖完整物理块，不能让两条局部定义写到同一槽。
// English: Bindings must cover the physical block without letting two local definitions write the same slot.
bool bindSliceRows(SliceWriters &writers, uint64_t handle, uint64_t rank,
                   const uint64_t *shape, uint64_t base, uint64_t eq, uint64_t row,
                   uint64_t count, const SliceRows &rows, uint64_t owner,
                   SliceMap actual, std::vector<uint64_t> &conditionRows,
                   std::vector<uint64_t> &conditionColumns);
} // namespace marco::runtime::sundials::ida
