// 中文：分离已提交关系与事件提案，使失败的事件迭代不能泄漏新的分支选择。
// English: Separate committed relations from event proposals so failed iterations cannot leak new branch choices.
#ifndef MARCO_RUNTIME_SOLVERS_IDA_MODEL_EVENTS_V1_H
#define MARCO_RUNTIME_SOLVERS_IDA_MODEL_EVENTS_V1_H

#include <cstdint>
#include <string>
#include <vector>

namespace marco::runtime::sundials::ida {

// Additive ABI. Descriptors and domains are copied before initialization;
// callback/context lifetimes extend to destruction of their owning instance.
// 附加式接口：注册目录由实例复制，回调及上下文在实例销毁前保持有效。
enum class ModelRelationV1 : uint32_t { Less, LessEqual, Greater, GreaterEqual };
using ModelRelationCallbackV1 = int32_t (*)(void *, double, const int64_t *,
                                           double *, uint8_t *);
using ModelSaveCallbackV1 = int32_t (*)(void *, uint8_t *, uint64_t);
using ModelRestoreCallbackV1 = int32_t (*)(void *, const uint8_t *, uint64_t);
using ModelUpdateCallbackV1 = int32_t (*)(void *, double);

struct ModelEventFamilyV1 {
  uint32_t structSize;
  ModelRelationV1 relation;
  uint64_t rank;
  // 中文：行主序半开域，各轴依次给出起点与排他终点。
  // Row-major half-open domains: begin[0], end[0], begin[1], end[1], ...
  const int64_t *domain;
  int32_t direction; // -1, 0 (both), +1 for public IDA root detection.
  int32_t timeDirection; // 0: state root; +/-1: known affine time root.
  double time;
  ModelRelationCallbackV1 evaluate;
};

struct ModelEventsV1 {
  uint32_t version;
  uint32_t structSize;
  uint64_t familyCount;
  const ModelEventFamilyV1 *families;
  void *modelContext;
  uint64_t modelStateBytes;
  ModelSaveCallbackV1 save;
  ModelRestoreCallbackV1 restore;
  ModelUpdateCallbackV1 update;
  ModelUpdateCallbackV1 setTime;
};

class ModelEventsRegistryV1 {
public:
  struct State {
    std::vector<uint8_t> truth, active;
    // 中文：根方向只在原事件时刻且新算的间隙完全相同时有效，不用近零带代替相等。
    // Public root-direction facts live only at this physical event time.
    // Reuse requires an exactly unchanged freshly evaluated gap; no numeric
    // zero band or permanently cached health/structure fact is introduced.
    double anchorTime{0};
    std::vector<double> anchorGaps;
    std::vector<int> anchorDirections;
    bool operator==(const State &other) const {
      return truth == other.truth && active == other.active;
    }
    bool operator!=(const State &other) const { return !(*this == other); }
  };

  bool configure(const ModelEventsV1 &description);
  bool initialize(double time);
  bool isConfigured() const { return configured; }
  bool hasOnlyKnownTimeRoots() const;
  bool hasCompleteCheckpoint() const {
    return configured && bytes && saveCallback && restoreCallback && timeCallback;
  }
  // Registered immutable storage, for the owner's pre-allocation accounting.
  // 中文：只读暴露原注册字节数，供事务owner分配前计费，不另推断模型布局。
  uint64_t checkpointBytes() const { return bytes; }
  bool isInitialized() const { return initialized; }
  bool proposalActive() const;
  uint64_t size() const { return current.truth.size(); }
  const State &state() const { return current; }
  const std::string &error() const { return failure; }
  std::string signature() const;
  std::vector<int> directions() const;
  double nextTime(double after, double end) const;
  std::vector<int> timeDirections(double time) const;
  bool roots(double time, double *output);
  bool propose(double time, const std::vector<int> &crossings, State &output);
  bool publish(const State &state);
  bool truth(uint64_t family, uint64_t coordinate, bool &value) const;
  bool save(std::vector<uint8_t> &bytes);
  bool restore(const std::vector<uint8_t> &bytes);
  bool update(double time);
  bool restoreTime(double time);

private:
  struct Family {
    ModelRelationV1 relation;
    std::vector<int64_t> domain;
    uint64_t offset, count;
    int direction, timeDirection;
    double time;
    ModelRelationCallbackV1 evaluate;
  };
  bool evaluate(double time, std::vector<double> &gaps,
                 std::vector<uint8_t> &active);
  bool formProposal(double time, const std::vector<int> &crossings,
                    State &output, bool literal);
  bool fail(const std::string &message);
  std::vector<Family> families;
  void *context{nullptr};
  uint64_t bytes{0};
  ModelSaveCallbackV1 saveCallback{nullptr};
  ModelRestoreCallbackV1 restoreCallback{nullptr};
  ModelUpdateCallbackV1 updateCallback{nullptr}, timeCallback{nullptr};
  bool configured{false}, initialized{false};
  State current;
  std::string failure;
};
} // namespace marco::runtime::sundials::ida
#endif
