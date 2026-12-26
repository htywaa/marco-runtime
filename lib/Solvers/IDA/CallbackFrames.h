#pragma once
#ifdef SUNDIALS_ENABLE
#include "../../Support/IsolatedCall.h"
#include "StructuredInvocation.h"
#include "marco/Runtime/Solvers/IDA/Instance.h"
#include <array>
#include <unordered_map>

namespace marco::runtime::sundials::ida {

// A schedule for the original registered functions, not another kernel ABI.
// All coordinates and results are owned by the actual instance/epoch.
// 中文：沿用原登记回调；结构按本次映射重建，求值时才借用数值和输出槽。
namespace structured {
struct CallbackWorker {
  Frame frame;
  std::array<double *, 64> seeds{};
  const IDAInstance *owner = nullptr;
  std::vector<uint64_t> ids;
  std::vector<std::max_align_t> arena;
  struct Cache {
    const void *layout;
    uint64_t begin, count;
  };
  std::array<Cache, 32> caches;
  std::vector<uint64_t> storage;
  unsigned layouts = 0;
  uint64_t used = 0;
  isolated::Call memory;
  uint64_t *borrow(const void *, uint64_t);
};

} // namespace structured
class CallbackFrames {
public:
  using Group = IDAInstance::ConstraintComponentExecutionRuntime;
  using Local = IDAInstance::C2ReconstructionExecution;
  using Owner = IDAInstance;
  enum Role {
    Residual,
    Partial,
    Original,
    Private,
    LocalColumn,
    Exterior,
    Roles
  };
  // 中文：行列坐标借自当前布局，输出槽只对该次绑定有效。
  // English: Row and column coordinates borrow the current layout. Output slots are valid only for this binding.
  struct Job {
    const void *fn = nullptr;
    const int64_t *row = nullptr;
    const uint64_t *column = nullptr;
    uint32_t out = 0, seeds = 0;
    const void *local = nullptr;
    const void *target(Role r) const { return r == Private ? local : fn; }
  };
  struct Terms {
    std::vector<Job> jobs;
    bool ready = false;
  };
  CallbackFrames(Owner &, uint64_t, const void *const *);
  ~CallbackFrames();
  void prepare();
  bool visit(Equation, double, double, double *);
  bool local(Group &, Local &, bool installed, double time, const double *point,
             const std::vector<uint64_t> *subset, double *out,
             uint64_t &position, uint64_t &next);
  bool append(Terms &, Equation, const std::vector<int64_t> &,
              const JacobianColumn &, uint64_t);
  bool evaluate(Role, const Terms &, double, double, double *);
  bool reserve(Terms &, uint64_t);
  bool enabled() const {
    return !workers.empty() && !x.pendingBasisSwitch &&
           !x.evaluatingBasisCandidate && !x.modelEventConsistencyActive &&
           !x.physicalEventEntry && !x.fixedTimeTrialActive();
  }
  static void checkEventOwner(const Owner *);
  static uint64_t *borrow(const void *, uint64_t);

private:
  struct Direct {
    struct Slot {
      uint32_t row, offset;
    };
    std::vector<int64_t> coordinates;
    std::vector<std::array<uint64_t, 4>> indices;
    std::vector<Slot> slots;
    std::vector<double> values;
    Terms f, j;
  };
  using Worker = structured::CallbackWorker;
  struct Task {
    Role role;
    const Job *jobs;
    double time, alpha;
    double *out;
    const double *point;
    void *context;
    const uint32_t *order = nullptr;
  };
  static Worker *active();
  static int invoke(Worker &, const Task &, uint64_t, uint64_t);
  bool run(const Task &, uint64_t);
  bool charge(uint64_t, uint64_t);
  bool eligible(const void *p) const { return allowed.count(p); }
  void prepareDirect(Equation, Direct &, uint64_t);
  Owner &x;
  std::unordered_map<const void *, uint32_t> allowed;
  std::vector<uint64_t> measured;
  std::vector<Direct> direct;
  std::vector<uint32_t> order, stamp;
  uint32_t generation = 0;
  uint64_t couplingCredit = 0;
  std::vector<Worker> workers;
  uint64_t epoch = 0;
  struct Counts {
    uint64_t calls = 0, points = 0, replayed = 0, lanes = 0;
  };
  std::array<Counts, Roles> stats{};
};
} // namespace marco::runtime::sundials::ida
#endif
