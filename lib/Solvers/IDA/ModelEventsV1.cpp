// 中文：将关系族映射到 IDA 根函数；候选事件侧在迭代成功并显式提交前与已接受状态隔离。
// English: Map relation families to IDA roots. Keep the proposed event side separate until iteration succeeds and the owner commits it.
#include "marco/Runtime/Solvers/IDA/ModelEventsV1.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <new>
#include <stdexcept>

namespace marco::runtime::sundials::ida {
namespace {
// 中文：只在关系提案回调期间按需读取同一次提案的祖先条件。既有
// current/anchor 不被改写；普通 F/J 和根搜索仍读取已发布的关系侧。
// Demand-read guard dependencies within one proposal. This is an expression
// evaluation scope, not another event iteration or restart loop. Keep the
// class layout and the versioned C registration ABI unchanged.
struct ProposalReadScope {
  const ModelEventsRegistryV1 *owner;
  const std::function<bool(uint64_t, uint64_t)> &read;
  ProposalReadScope *previous;
  static thread_local ProposalReadScope *active;
  ProposalReadScope(const ModelEventsRegistryV1 *owner,
                    const std::function<bool(uint64_t, uint64_t)> &read)
      : owner(owner), read(read), previous(active) { active = this; }
  ~ProposalReadScope() { active = previous; }
};
thread_local ProposalReadScope *ProposalReadScope::active = nullptr;

struct ProposalFailure : std::runtime_error {
  using std::runtime_error::runtime_error;
};
} // namespace

bool ModelEventsRegistryV1::hasOnlyKnownTimeRoots() const {
  return configured && std::all_of(families.begin(), families.end(),
      [](const Family &family) { return family.timeDirection != 0; });
}

bool ModelEventsRegistryV1::fail(const std::string &message) {
  failure = "ModelEventsV1: " + message;
  return false;
}

bool ModelEventsRegistryV1::configure(const ModelEventsV1 &description) {
  if (configured || initialized)
    return fail("registration is immutable after configuration");
  if (description.version != 1 || description.structSize < sizeof(ModelEventsV1) ||
      (description.familyCount && !description.families) ||
      (description.modelStateBytes && (!description.save || !description.restore)))
    return fail("invalid version, size, directory or checkpoint callbacks");
  // 中文：各族共用累计登记额度，扩展根表前计费；每根的估算包含状态、方向及事务副本。
  // Necessary registration has a bounded cumulative metadata envelope, not a
  // per-family/depth allowance. Account before directory/domain/root allocation.
  // The 128-byte root units cover relation state, directions and transaction
  // scratch copies; they are accounting units, not an RSS measurement.
  uint64_t remainingWork = 1000000, remainingBytes = 16000000;
  auto charge = [&](uint64_t work, uint64_t storage) {
    if (work > remainingWork || storage > remainingBytes)
      return false;
    remainingWork -= work;
    remainingBytes -= storage;
    return true;
  };
  if (description.familyCount > remainingBytes / (3 * sizeof(Family)) ||
      description.modelStateBytes > remainingBytes / 4 ||
      !charge(description.familyCount, 3 * sizeof(Family) * description.familyCount) ||
      !charge(0, 4 * description.modelStateBytes))
    return fail("resource_limit: event registration metadata budget exhausted");
  try {
  std::vector<Family> copied;
  uint64_t total = 0;
  for (uint64_t i = 0; i < description.familyCount; ++i) {
    const auto &source = description.families[i];
    if (source.structSize < sizeof(ModelEventFamilyV1) ||
        static_cast<uint32_t>(source.relation) > 3 ||
        source.direction < -1 || source.direction > 1 ||
        source.timeDirection < -1 || source.timeDirection > 1 ||
        (source.timeDirection && !std::isfinite(source.time)) ||
        !source.evaluate || (source.rank && !source.domain) ||
        source.rank > std::numeric_limits<size_t>::max() / 2)
      return fail("invalid event family descriptor");
    if (source.rank > remainingBytes / (2 * sizeof(int64_t)) ||
        !charge(source.rank, source.rank * 2 * sizeof(int64_t)))
      return fail("resource_limit: event domain metadata budget exhausted");
    Family family{source.relation, {}, total, 1, source.direction,
                  source.timeDirection, source.time, source.evaluate};
    for (uint64_t axis = 0; axis < source.rank; ++axis) {
      int64_t begin = source.domain[2 * axis], end = source.domain[2 * axis + 1];
      if (end < begin)
        return fail("reversed event domain");
      uint64_t extent = static_cast<uint64_t>(end) - static_cast<uint64_t>(begin);
      if (extent && family.count > std::numeric_limits<uint64_t>::max() / extent)
        return fail("event domain size overflow");
      family.count *= extent;
      family.domain.push_back(begin);
      family.domain.push_back(end);
    }
    // 中文：分配前先确认根数能由 IDARootInit 的整型参数表示，避免截断。
    // IDARootInit takes an int. Reject before allocation rather than truncate.
    if (family.count > static_cast<uint64_t>(std::numeric_limits<int>::max()) - total)
      return fail("event roots exceed the public IDA root-count domain");
    if (family.count > remainingBytes / 128 || !charge(0, family.count * 128))
      return fail("resource_limit: event root-state budget exhausted");
    total += family.count;
    copied.push_back(std::move(family));
  }
  State initial;
  initial.truth.resize(total);
  initial.active.resize(total);
  families = std::move(copied);
  current = std::move(initial);
  context = description.modelContext;
  bytes = description.modelStateBytes;
  saveCallback = description.save;
  restoreCallback = description.restore;
  updateCallback = description.update;
  timeCallback = description.setTime;
  configured = true;
  return true;
  } catch (const std::bad_alloc &) {
    return fail("resource_limit: event registration allocation failed");
  } catch (const std::length_error &) {
    return fail("resource_limit: event registration container capacity exceeded");
  }
}

bool ModelEventsRegistryV1::evaluate(double time, std::vector<double> &gaps,
                                    std::vector<uint8_t> &active) {
  if (!configured || !std::isfinite(time))
    return fail("evaluation before registration or at invalid time");
  gaps.assign(size(), 0);
  active.assign(size(), 0);
  try {
    // 中文：族间仅复用本次调用的缓冲容量，坐标和值均须重算。
    // Invocation-local capacity is reusable across families, while coordinates
    // and all callback values are recomputed. No cache crosses a trial, epoch,
    // recursive callback or instance, and no public ABI/layout changes.
    std::vector<int64_t> coordinate;
    for (const Family &family : families) {
      coordinate.resize(family.domain.size() / 2);
      for (uint64_t flat = 0; flat < family.count; ++flat) {
        uint64_t remaining = flat;
        for (size_t axis = coordinate.size(); axis-- > 0;) {
          uint64_t extent = static_cast<uint64_t>(family.domain[2 * axis + 1]) -
                            static_cast<uint64_t>(family.domain[2 * axis]);
          coordinate[axis] = static_cast<int64_t>(
              static_cast<__int128>(family.domain[2 * axis]) + remaining % extent);
          remaining /= extent;
        }
        auto offset = family.offset + flat;
        if (family.evaluate(context, time, coordinate.data(), &gaps[offset],
                            &active[offset]) != 0)
          return fail("relation callback failed");
        if (active[offset] > 1 || (active[offset] && !std::isfinite(gaps[offset])))
          return fail("relation callback returned invalid values");
      }
    }
  } catch (...) {
    return fail("relation callback threw an exception");
  }
  return true;
}

static bool compare(ModelRelationV1 relation, double gap) {
  switch (relation) {
  case ModelRelationV1::Less: return gap < 0;
  case ModelRelationV1::LessEqual: return gap <= 0;
  case ModelRelationV1::Greater: return gap > 0;
  case ModelRelationV1::GreaterEqual: return gap >= 0;
  }
  return false;
}

bool ModelEventsRegistryV1::initialize(double time) {
  if (initialized)
    return fail("duplicate initialization");
  State proposed;
  if (!formProposal(time, {}, proposed, true))
    return false;
  current = std::move(proposed);
  initialized = true;
  return true;
}

bool ModelEventsRegistryV1::roots(double time, double *output) {
  std::vector<double> gaps;
  std::vector<uint8_t> active;
  if (!initialized || (size() && !output) || !evaluate(time, gaps, active))
    return fail("root evaluation failed");
  for (const Family &family : families)
    for (uint64_t coordinate = 0; coordinate < family.count; ++coordinate) {
      const uint64_t i = family.offset + coordinate;
      output[i] = active[i] ? gaps[i] : 1.0;
      if (!active[i] || gaps[i] != 0)
        continue;
      // 中文：用精确零处的关系侧标记搜索方向，避免漏掉离开零面的事件；不改物理间隙或相邻时刻。
      // IDA excludes an initially zero root from the crossing history. Encode
      // the relation's exact-zero side as a sign, so departure from a zero
      // surface is monitored too. This is only a root-search indicator: the
      // physical gap, literal initialization and event iteration are unchanged.
      // No interval around zero or nearby physical times is collapsed.
      bool side = compare(family.relation, 0);
      if (current.anchorDirections.size() == size() &&
          current.anchorDirections[i] && current.anchorGaps[i] == 0)
        side = current.truth[i];
      const bool less = family.relation == ModelRelationV1::Less ||
                        family.relation == ModelRelationV1::LessEqual;
      output[i] = side == less ? -1.0 : 1.0;
    }
  return true;
}

bool ModelEventsRegistryV1::propose(double time, const std::vector<int> &crossings,
                                   State &output) {
  if (!initialized || (!crossings.empty() && crossings.size() != size()))
    return fail("invalid event iteration lifecycle or crossing vector");
  return formProposal(time, crossings, output, false);
}

bool ModelEventsRegistryV1::formProposal(double time,
    const std::vector<int> &crossings, State &output, bool literal) {
  if (!configured || !std::isfinite(time))
    return fail("evaluation before registration or at invalid time");
  // 中文：整个提案共享临时空间额度，延迟回调在执行前计入嵌套调用帧开销。
  // Same cumulative scratch envelope as registration. In addition to the
  // root-state workspace, charge every deferred callback before entering it;
  // the 4096-byte unit conservatively accounts for its nested call frame.
  // No allowance resets at another family or dependency of this proposal.
  uint64_t work = 1000000, storage = 16000000;
  auto charge = [&](uint64_t operations, uint64_t bytes) {
    if (operations > work || bytes > storage)
      throw ProposalFailure("resource_limit: relation proposal evaluation");
    work -= operations;
    storage -= bytes;
  };
  try {
    if (size() > storage / 128)
      throw ProposalFailure("resource_limit: relation proposal workspace");
    charge(0, size() * 128);
    State proposed;
    proposed.truth.resize(size());
    proposed.active.resize(size());
    std::vector<double> gaps(size());
    std::vector<uint8_t> status(size()); // unvisited, evaluating, complete
    const bool anchored = !literal && current.anchorTime == time &&
        current.anchorDirections.size() == size();
    std::function<bool(uint64_t, uint64_t, bool)> resolve;
    resolve = [&](uint64_t familyIndex, uint64_t flat, bool deferred) {
      charge(1, 0);
      if (familyIndex >= families.size() || flat >= families[familyIndex].count)
        throw ProposalFailure("invalid relation dependency coordinate");
      const auto &family = families[familyIndex];
      const uint64_t offset = family.offset + flat;
      if (status[offset] == 2)
        return proposed.truth[offset] != 0;
      if (status[offset] == 1)
        throw ProposalFailure("invalid cyclic relation activation dependency");
      charge(1, (deferred ? 4096 : 0) +
                    family.domain.size() / 2 * sizeof(int64_t));
      status[offset] = 1;
      std::vector<int64_t> coordinate(family.domain.size() / 2);
      uint64_t remaining = flat;
      for (size_t axis = coordinate.size(); axis-- > 0;) {
        const uint64_t extent = static_cast<uint64_t>(family.domain[2 * axis + 1]) -
                                static_cast<uint64_t>(family.domain[2 * axis]);
        coordinate[axis] = static_cast<int64_t>(
            static_cast<__int128>(family.domain[2 * axis]) + remaining % extent);
        remaining /= extent;
      }
      if (family.evaluate(context, time, coordinate.data(), &gaps[offset],
                          &proposed.active[offset]) != 0)
        throw ProposalFailure("relation callback failed");
      if (proposed.active[offset] > 1 ||
          (proposed.active[offset] && !std::isfinite(gaps[offset])))
        throw ProposalFailure("relation callback returned invalid values");
      int direction = crossings.empty() ? 0 : crossings[offset];
      if (!direction && anchored && current.anchorGaps[offset] == gaps[offset])
        direction = current.anchorDirections[offset];
      if (direction < -1 || direction > 1)
        throw ProposalFailure("invalid root direction");
      const double gap = gaps[offset];
      const bool truth = literal ? compare(family.relation, gap)
          : direction ? compare(family.relation, direction)
          : gap == 0 && current.active[offset] ? current.truth[offset]
                                              : compare(family.relation, gap);
      proposed.truth[offset] = proposed.active[offset] && truth;
      status[offset] = 2;
      return proposed.truth[offset] != 0;
    };
    const std::function<bool(uint64_t, uint64_t)> read =
        [&](uint64_t family, uint64_t flat) { return resolve(family, flat, true); };
    ProposalReadScope scope(this, read);
    for (size_t family = 0; family < families.size(); ++family)
      for (uint64_t flat = 0; flat < families[family].count; ++flat)
        resolve(family, flat, false);
    if (!crossings.empty()) {
      proposed.anchorTime = time;
      proposed.anchorGaps = std::move(gaps);
      proposed.anchorDirections = crossings;
    } else if (anchored) {
      proposed.anchorTime = current.anchorTime;
      proposed.anchorGaps = current.anchorGaps;
      proposed.anchorDirections = current.anchorDirections;
    }
    output = std::move(proposed);
    return true;
  } catch (const ProposalFailure &error) {
    return fail(error.what());
  } catch (const std::bad_alloc &) {
    return fail("resource_limit: relation proposal allocation");
  } catch (...) {
    // 中文：由事件所有者直接执行的回调若抛错，先解除候选读取作用域再回滚事务。
    // These callbacks are evaluated by the event owner, outside SUNDIALS.
    // Unwind the proposal scope before the existing transaction rolls back.
    return fail("relation callback threw an exception");
  }
}

bool ModelEventsRegistryV1::publish(const State &state) {
  if (!initialized || state.truth.size() != size() || state.active.size() != size() ||
      (!state.anchorDirections.empty() &&
       (state.anchorDirections.size() != size() || state.anchorGaps.size() != size() ||
        !std::isfinite(state.anchorTime) ||
        std::any_of(state.anchorDirections.begin(), state.anchorDirections.end(),
                    [](int x) { return x < -1 || x > 1; }))) ||
      std::any_of(state.truth.begin(), state.truth.end(), [](uint8_t x) { return x > 1; }) ||
      std::any_of(state.active.begin(), state.active.end(), [](uint8_t x) { return x > 1; }))
    return fail("invalid relation state publication");
  current = state;
  return true;
}

bool ModelEventsRegistryV1::proposalActive() const {
  for (auto *s = ProposalReadScope::active; s; s = s->previous)
    if (s->owner == this) return true;
  return false;
}

bool ModelEventsRegistryV1::truth(uint64_t family, uint64_t coordinate, bool &value) const {
  for (auto *scope = ProposalReadScope::active; scope; scope = scope->previous)
    if (scope->owner == this) {
      value = scope->read(family, coordinate);
      return true;
    }
  if (!initialized || family >= families.size() || coordinate >= families[family].count)
    return false;
  value = current.truth[families[family].offset + coordinate];
  return true;
}

std::string ModelEventsRegistryV1::signature() const {
  std::string result;
  for (uint64_t i = 0; i < size(); ++i) {
    result.push_back(current.active[i] ? 'a' : 'i');
    result.push_back(current.truth[i] ? '1' : '0');
  }
  return result;
}

std::vector<int> ModelEventsRegistryV1::directions() const {
  std::vector<int> result;
  for (const auto &family : families)
    result.insert(result.end(), family.count, family.direction);
  return result;
}

double ModelEventsRegistryV1::nextTime(double after, double end) const {
  double next = std::numeric_limits<double>::infinity();
  for (const auto &family : families)
    if (family.count && family.timeDirection && family.time > after && family.time <= end)
      next = std::min(next, family.time);
  return next;
}

std::vector<int> ModelEventsRegistryV1::timeDirections(double time) const {
  std::vector<int> result(size());
  for (const auto &family : families)
    if (family.timeDirection && family.time == time)
      std::fill(result.begin() + family.offset,
                result.begin() + family.offset + family.count, family.timeDirection);
  return result;
}

bool ModelEventsRegistryV1::save(std::vector<uint8_t> &output) {
  std::vector<uint8_t> temporary(bytes);
  try {
    if (bytes && saveCallback(context, temporary.data(), bytes) != 0)
      return fail("model checkpoint callback failed");
  } catch (...) {
    return fail("model checkpoint callback threw an exception");
  }
  output = std::move(temporary);
  return true;
}

bool ModelEventsRegistryV1::restore(const std::vector<uint8_t> &input) {
  if (input.size() != bytes)
    return fail("model checkpoint size mismatch");
  try {
    if (bytes && restoreCallback(context, input.data(), bytes) != 0)
      return fail("model restore callback failed");
  } catch (...) {
    return fail("model restore callback threw an exception");
  }
  std::vector<uint8_t> verification;
  if (!save(verification) || input != verification)
    return fail("model checkpoint restore verification failed");
  return true;
}

bool ModelEventsRegistryV1::update(double time) {
  try {
    if (updateCallback && updateCallback(context, time) != 0)
      return fail("model update callback failed");
  } catch (...) {
    return fail("model update callback threw an exception");
  }
  return true;
}

bool ModelEventsRegistryV1::restoreTime(double time) {
  try {
    if (timeCallback && timeCallback(context, time) != 0)
      return fail("model time restore callback failed");
  } catch (...) {
    return fail("model time restore callback threw an exception");
  }
  return true;
}
} // namespace marco::runtime::sundials::ida
