// 中文：每个实例分别持有固定时刻求解工作区和事件试探上下文，试探结果不跨作用域传递。
// English: Each instance keeps its own fixed-time workspace and event trial context. Trial results stay within their scope.
#ifndef MARCO_RUNTIME_IDA_FIXEDTIMEEXECUTION_H
#define MARCO_RUNTIME_IDA_FIXEDTIMEEXECUTION_H

#ifdef SUNDIALS_ENABLE
#include "marco/Runtime/Solvers/IDA/AlgebraicExecution.h"
#include "marco/Runtime/Solvers/IDA/ModelEventsV1.h"
#include "PublicationAffineExecution.h"
#include "CoupledNewtonConvergence.h"
#include "StablePointValues.h"
#include "PublicationCertificate.h"
#include "DenseOutput.h"
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace marco::runtime::sundials::ida {
// Copy one assembled sparse view into an existing SUNDIALS CSR buffer.
// 中文：同一稀疏布局可承载当前调用的直接项或最终结果，不持有跨 trial 的数值。
bool writeJacobianRows(SUNMatrix matrix,
    const std::vector<std::vector<std::pair<sunindextype, double>>> &rows,
    uint64_t entries);

// Numeric packing only. Roles, F/J, scales and the complete-model transaction
// are supplied by the existing registration/owner, never inferred here.
// 中文：只适配数值打包；角色、F/J、尺度和全模型事务由既有权威/owner提供。
class FixedStatePointExecution {
public:
  using Residual = std::function<int(double, N_Vector, N_Vector, N_Vector)>;
  using Jacobian = std::function<int(double, N_Vector, N_Vector, N_Vector, SUNMatrix)>;
  FixedStatePointExecution(AlgebraicExecution::Kernel::Configuration configuration,
      std::vector<uint8_t> states, Residual residual, Jacobian jacobian,
      std::vector<double> nominals, std::vector<double> absoluteTolerances,
      double relativeTolerance);
  ~FixedStatePointExecution();
  bool solve(double time, N_Vector values, N_Vector derivatives);
  bool solve(double time, N_Vector values, N_Vector derivatives,
             PublicationAffineExecution *completion);
  bool solve(double time, N_Vector values, N_Vector derivatives,
             PublicationAffineExecution *completion, std::optional<double> functionNormLimit,
             bool completionOnly = false);
  bool solveTrial(double time, N_Vector values, N_Vector derivatives,
                  PublicationAffineExecution *completion, std::optional<double> functionNormLimit,
                  bool completionOnly, bool tryPublication, bool blockCorrection=false);
  PublicationCertificate certificate;
  void certifyPublication(uint64_t epoch, const ModelEventsRegistryV1::State &side);
  bool needsFullSolve() const { return retryFull; }
  bool smoothTrial() const { return active && quickActive; }
  double observedNorm() const { return publicationNorm; }
  bool isActive() const { return active; }
  void requirePhysicalResidualScale() { physicalScaleRequired = true; }
  bool needsPhysicalResidualScale() const { return active && physicalScalePending; }
  bool capturePhysicalJacobian(
      const std::vector<std::vector<std::pair<sunindextype, double>>> &rows);
  const std::string &error() const { return failure; }
  void printStatistics() const;

private:
  bool unpack(N_Vector unknowns);
  std::vector<uint8_t> states;
  Residual residual;
  Jacobian jacobian;
  std::unique_ptr<AlgebraicExecution> execution;
  std::vector<double> physicalNominals, physicalResidualScale;
  bool retryFull{false};
  bool quickActive{false};
  double publicationNorm{0};
  bool physicalScaleRequired{false}, physicalScaleValid{false};
  bool physicalScalePending{false};
  N_Vector pointValues{nullptr}, pointDerivatives{nullptr}, unknowns{nullptr};
  bool active{false};
  std::string failure;
};

// Preserve the outer instance's single unique_ptr slot and keep the two
// execution scopes explicit. Capacity is owned here; no numerical result is
// an epoch-independent cache. Only one mode is installed for an instance.
// 中文：复用原实例单一指针槽；纯代数与混合点明确区分，容量不代表数值有效。
struct FixedTimeExecution {
  std::shared_ptr<class IntegrationKrylov> krylov;
  bool inLinearStep = false;
  bool initialLinearization = false;
  class AugmentedLinearSolver *checkingInitial = nullptr;
  double linearStepStart = 0;
  std::shared_ptr<class DeviceExecutionBackend> device;
  StablePointValues directPointValues;
  DenseOutputStep dense;
  // 中文：从外层登记行派生的只是列索引；每次积分重新提供雅可比数值。
  // Private integration layout, derived once from the registered outer rows.
  // These are index maps only. Each call supplies all current Jacobian values.
  std::vector<sunindextype> integrationColumnStarts, integrationColumnSlots;
  // 中文：私有存储保持实例公开布局不变，积分校正器不访问发表缓存。
  // Private per-instance storage preserves the public IDAInstance layout.
  // The integration corrector has no access to point publication or its cache.
  std::unique_ptr<CoupledNewtonConvergence> integrationCorrector;
  std::unique_ptr<AlgebraicExecution> algebraic;
  std::unique_ptr<FixedStatePointExecution> point;
  std::unique_ptr<PublicationAffineExecution> publication;
  bool publicationRegistrationValid{true};
  uint64_t pointEpoch{0};
  // 中文：一致化期间借用事件协调器持有的候选侧，不能在此提交物理点、基或检查点。
  // The event coordinator owns the proposed side throughout its consistency
  // call. No physical point, basis candidate or checkpoint is published here.
  struct EventExterior {
    const ModelEventsRegistryV1::State &relations;
    double time;
    uint64_t epoch;
    bool preparePointStart;
    bool matches(double t,uint64_t activeEpoch,const ModelEventsRegistryV1::State &active) const {
      return t==time && activeEpoch==epoch && active==relations;
    }
  };
  const EventExterior *eventExterior{nullptr};
  uint64_t eventExteriorGeneration{0};
  bool holdsEventPointScope(double t,uint64_t epoch,const ModelEventsRegistryV1::State &side) const {
    return eventExterior && eventExterior->preparePointStart && eventExterior->matches(t,epoch,side);
  }
  template<class Consistency>
  bool atEventExterior(const ModelEventsRegistryV1::State &side,double t,uint64_t epoch,
                       Consistency &&consistent,bool preparePointStart=false) {
    // 中文：既有 C2 试探标识的低两位保留给阶段。
    // Two low bits of the existing opaque C2 trial side identify its phase.
    if(eventExterior || eventExteriorGeneration==(std::numeric_limits<uint64_t>::max()>>2)) return false;
    EventExterior input{side,t,epoch,preparePointStart};
    struct End {const EventExterior *&slot;~End(){slot=nullptr;}} end{eventExterior};
    ++eventExteriorGeneration;
    eventExterior=&input;
    return consistent();
  }
  // A successful native return fixes the exterior for checkpoint preparation.
  // Borrow that caller's purpose only until its existing refresh completes.
  // 借用接受返回后的既有恢复阶段；不保存第二种检查点或改写积分历史。
  bool checkingReturnedExterior{false};
  template<class Refresh> bool atReturnedExterior(Refresh &&refresh) {
    if (checkingReturnedExterior) return false;
    struct Reset {bool &flag;~Reset(){flag=false;}} reset{checkingReturnedExterior};
    checkingReturnedExterior=true;
    return refresh();
  }
};
} // namespace marco::runtime::sundials::ida
#endif
#endif
