// 中文：由实例持有固定时刻的原式绑定，区分登记期的结构信息与单次有效的数值凭据。
// English: The instance owns the fixed-time source bindings. Keep registration metadata separate from single-trial numerical evidence.
#ifndef MARCO_RUNTIME_IDA_PUBLICATIONAFFINEEXECUTION_H
#define MARCO_RUNTIME_IDA_PUBLICATIONAFFINEEXECUTION_H
#ifdef SUNDIALS_ENABLE
#include "marco/Runtime/Solvers/IDA/PublicationAffineV1.h"
#include "marco/Runtime/Solvers/IDA/AlgebraicExecution.h"
#include <memory>

namespace marco::runtime::sundials::ida {
class IDAInstance;
// 中文：每个原式消费者单独限定操作数作用域；同组私有行与外部方向可以分别请求。
// Each original consumer owns its dynamic scope, including disabled frames.
// The same group can request private rows and exterior directions separately.
class InstalledRowOperands {
public:
  enum class Use { OriginalRows, ExternalResponse };
  InstalledRowOperands(const void *group, uint64_t generation, uint64_t sourceGeneration,
                       Use use = Use::OriginalRows)
      : previous(active), group(group), generation(generation),
        sourceGeneration(sourceGeneration), use(use) { active = this; }
  ~InstalledRowOperands() { active = previous; }
  InstalledRowOperands(const InstalledRowOperands &) = delete;
  InstalledRowOperands &operator=(const InstalledRowOperands &) = delete;
  static bool matches(const void *group, uint64_t generation, Use use = Use::OriginalRows) {
    return active && group && active->group == group && active->use == use &&
           active->generation == generation;
  }
  static uint64_t source(const void *group, uint64_t generation, Use use = Use::OriginalRows) {
    return matches(group,generation,use) ? active->sourceGeneration : 0;
  }
private:
  static thread_local const InstalledRowOperands *active;
  const InstalledRowOperands *previous;
  const void *group;
  uint64_t generation, sourceGeneration;
  Use use;
};
// One numeric workspace for a compact source block, owned by the original
// point transaction. No model writes survive failure independently of owner.
// 中文：原发布事务持有一个闭合块工作区；不另建发布/恢复循环。
class PublicationAffineExecution {
public:
  static std::unique_ptr<PublicationAffineExecution> create(
      IDAInstance &, const MarcoIDAPublicationAffineV1 &, int32_t &status);
  static std::unique_ptr<PublicationAffineExecution> create(
      IDAInstance &, const MarcoIDAPublicationAffineV2 &, int32_t &status);
  static std::unique_ptr<PublicationAffineExecution> create(
      IDAInstance &, const MarcoIDAPublicationAffineV3 &, int32_t &status);
  ~PublicationAffineExecution();
  const std::vector<uint8_t> *complete(double, N_Vector, N_Vector, N_Vector);
  bool validateRecovered(double, N_Vector, N_Vector, N_Vector);
  bool matchesCompleted(double);
  uint64_t completedGeneration(double);
  uint64_t arithmeticGeneration(double);
  int32_t bindPartials(uint32_t version, uint32_t elementBytes, uint64_t count,
                       const MarcoIDAPublicationPartialV1 *);
  bool hasSharedPartials() const;
  enum class PartialConsumer { Outer, LocalRows, LocalResponse };
  // 中文：返回指定种子的原始偏导；未覆盖坐标为零，活动绑定失效则返回负值。
  // One raw partial for the specified seed, zero for an uncovered coordinate,
  // or a negative status when an active binding is invalid.
  int readPartial(uint64_t generation, uint64_t equation, uint64_t rowOffset,
                  uint64_t variable, uint64_t variableOffset, bool rate,
                  double &value, PartialConsumer consumer = PartialConsumer::Outer) const;
  // 中文：事件所有者提供的是候选值，局部消费者仍须按本次方程与雅可比验证。
  // Identify the event owner's supplied values. The local consumer must
  // validate them against its own equations and Jacobian for this call.
  int identifyEventInitialGuess(double time, bool &identical);
  // Immutable source-family identities. Restricting the certified affine
  // variables to a subset with more inputs fixed does not publish a point.
  // 只借用源证明目录，子集上的初猜不运输发布资格、数值或分解。
  const std::vector<uint64_t> &sourceVariables() const;
  const std::vector<uint64_t> &sourceEquations() const;
  bool matchesActiveRoles() const;
  bool captureObservation(double time, std::vector<double> &frame);
  bool writeObservation(double time, const std::vector<double> &a,
                        const std::vector<double> &b, double fraction);
  bool coversRatesOnly() const;
  bool hasStableCorrection(double time) const;
  bool advanceFeedback(double time, N_Vector values,
                       const std::vector<double> &direction, double fraction);
  int32_t addDirectInput(uint64_t,uint64_t,MarcoIDAPublicationAccess,MarcoIDAPublicationInputValue);
  const std::string &error() const;

private:
  friend class AugmentedLinearSolver;
  explicit PublicationAffineExecution(IDAInstance &);
  bool prepare();
  bool readPoint();
  bool solveBoundPoint(double time);
  bool prepareDirectInputs();
  bool applyDirectInputs(double,N_Vector,N_Vector);
  bool writePoint(const double *);
  int source(double, const double *, double *, double *);
  bool sameSourceBinding(double time) const;
  bool unchangedContext(double) const;
  struct Storage;
  IDAInstance &owner;
  std::unique_ptr<Storage> data;
};
} // namespace marco::runtime::sundials::ida
#endif
#endif
