#ifndef MARCO_RUNTIME_IDA_STABLEPOINTVALUES_H
#define MARCO_RUNTIME_IDA_STABLEPOINTVALUES_H

#include <algorithm>
#include <cfenv>
#include <cstdint>
#include <functional>
#include <limits>
#include <new>
#include <stdexcept>
#include <vector>

namespace marco::runtime::sundials::ida {

// 中文：实例只保留容量；每次局部恢复后的直接遍历都要重新借用数值缓存，包括第二个方向。
// The instance retains capacity. The owner opens a new numeric lease for
// each direct traversal after local recovery, including the second direction.
class StablePointValues {
  struct Slot {
    const void *identity;
    std::vector<uint64_t> words;
    uint64_t extent;
    bool pinned;
    bool ready;
    int rounding;
    uint64_t generation;
  };
  std::vector<Slot> slots;
  size_t totalWords = 0;
  friend class StablePointLease;

  // Only the owner of a serial callback sequence can release the pins.
  // The numbers remain valid for their original identity until overwritten.
  // 只有已返回的方程才可交回缓冲，交给另一身份时必须清空。
  void releasePins() {
    for (Slot &slot : slots) slot.pinned = false;
  }

public:
  void invalidate() {
    for (Slot &slot : slots) slot.ready = false;
  }
  template<class Charge>
  uint64_t *borrow(const void *identity, uint64_t words, Charge &&reserve,
                   uint64_t generation = 0) {
    if (!identity || !words)
      throw std::invalid_argument("invalid stable point workspace binding");
    const int rounding = std::fegetround();
    if (rounding < 0) return nullptr;
    constexpr size_t maximumWords = 8192, maximumLayouts = 32;
    auto acquire = [&](Slot &slot) {
      if (!slot.ready || slot.rounding != rounding || slot.generation != generation) {
        std::fill_n(slot.words.begin(), words, uint64_t(0));
        slot.rounding = rounding;
        slot.generation = generation;
        slot.ready = true;
      }
      slot.pinned = true;
      return slot.words.data();
    };
    size_t index = 0;
    for (; index < slots.size(); ++index) {
      Slot &slot = slots[index];
      if (slot.identity != identity) continue;
      if (slot.extent != words)
        throw std::logic_error("stable point workspace layout changed");
      if (!slot.words.empty()) return acquire(slot);
      break;
    }
    const bool create = index == slots.size();
    if ((create && index >= maximumLayouts) || words > maximumWords)
      return nullptr;

    // 中文：容量紧张时只转移缓冲空间，不继承其他族的数据或布局；扩容期间按索引定位。
    // Under pressure transfer capacity, never the contents or layout.
    // Use indices across push_back. Temperatures, seeds and coordinates of
    // other families are not evidence of a valid cell in this layout.
    size_t donor = slots.size();
    if (words > maximumWords - totalWords) {
      for (size_t i = 0; i < slots.size(); ++i)
        if (!slots[i].pinned && slots[i].words.size() >= words &&
            (donor == slots.size() || slots[i].words.size() < slots[donor].words.size()))
          donor = i;
      if (donor == slots.size()) return nullptr;
    }
    const bool transfer = donor < slots.size();
    const size_t extra = transfer ? 0 : words;
    if ((create || extra) &&
        !reserve(extra + create, extra * sizeof(uint64_t) + (create ? 2 * sizeof(Slot) : 0)))
      return nullptr;
    try {
      std::vector<uint64_t> buffer(extra);
      if (create)
        slots.push_back({identity, {}, words, false, false, rounding, generation});
      if (transfer) {
        slots[donor].words.swap(buffer);
        slots[donor].ready = false;
      }
      slots[index].words.swap(buffer);
      slots[index].ready = !transfer;
      slots[index].rounding = rounding;
      slots[index].generation = generation;
      totalWords += extra;
      return acquire(slots[index]);
    } catch (const std::bad_alloc &) {
      return nullptr;
    }
  }
};

// 中文：固定物理输入下同步遍历，嵌套求值不继承数值，返回后恢复外层借用；私有缓存不对外发布。
// One synchronous traversal at fixed physical inputs. Calls through another
// evaluation frame receive no inherited numbers; the outer lease resumes
// when that frame returns. The owner never publishes this private storage.
class StablePointLease {
public:
  using Reserve = std::function<bool(uint64_t, uint64_t)>;
  inline static thread_local StablePointLease *current = nullptr;

  StablePointLease(StablePointValues *storage, const Reserve &charge, uint64_t generation = 0)
      : previous(current), values(previous ? nullptr : storage), reserve(charge),
        generation(generation) {
    if (values && !generation) values->invalidate();
    // Even a disabled frame masks its parent's lease until it unwinds.
    // 禁用帧也占据栈顶，第三层不能重新取得外层工作区。
    current = this;
  }
  ~StablePointLease() {
    if (values && !retain) values->invalidate();
    current = previous;
  }
  static bool freshTraversal() {
    return current && current->values && !current->generation;
  }
  static uint64_t *borrow(const void *identity, uint64_t words) {
    if (!current || !current->values) return nullptr;
    return current->values->borrow(identity, words, current->reserve, current->generation);
  }
  // 中文：仅可在同步外层方程回调之间调用；嵌套遍历或未持有借用的线程不得影响所有者。
  // Call only between synchronous outer equation callbacks. A nested
  // traversal or a worker without this lease cannot affect the owner.
  void selectEquation(uint64_t next) {
    if (current != this || !values || (selected && equation == next)) return;
    values->releasePins();
    equation = next;
    selected = true;
  }
  // An incomplete/failed traversal always revokes its values. The point
  // owner also closes this scope on rollback and successful publication.
  // 只在遍历成功后允许同一完整点代次的下一消费者读取。
  void finish() { retain = generation != 0; }
  StablePointLease(const StablePointLease &) = delete;
  StablePointLease &operator=(const StablePointLease &) = delete;
private:
  StablePointLease *previous;
  StablePointValues *values;
  const Reserve &reserve;
  uint64_t generation;
  uint64_t equation = 0;
  bool selected = false;
  bool retain = false;
};

} // namespace marco::runtime::sundials::ida
#endif
