#include "marco/Runtime/Multithreading/Options.h"
#include "marco/Runtime/Solvers/IDA/Instance.h"
#include "marco/Runtime/Solvers/IDA/Options.h"
#include "gtest/gtest.h"
#include <array>
#include <cmath>
#include <limits>

using namespace marco::runtime::sundials::ida;

namespace {
// A registered scope is also an identity for checkpoints. It is not proof
// that a transition is available. Use a nonsingular, mildly ill-conditioned
// local block to distinguish the soft request from the unchanged hard limit.
// 中文：以真实注册和局部求解区分域身份与可达候选，不能仅测试条件数分类函数。
enum class Registry { Static, Legacy, SingleEpoch, DisconnectedEpoch,
                      SupportOnly, ImplicitSupport, SupportWithoutAuthority };
double state, derivative, delta;
bool failingLocalCallback=false;
std::array<double, 2> local;
double getState(const uint64_t *) { return state; }
void setState(double value, const uint64_t *) { state = value; }
double getDerivative(const uint64_t *) { return derivative; }
void setDerivative(double value, const uint64_t *) { derivative = value; }
double getLocal(const uint64_t *i) { return local[i[0]]; }
void setLocal(double value, const uint64_t *i) { local[i[0]] = value; }
void first(const int64_t *, uint64_t *i) { i[0] = 0; }
void second(const int64_t *, uint64_t *i) { i[0] = 1; }
double innerResidual(double, const int64_t *row) {
  if (failingLocalCallback) return std::numeric_limits<double>::quiet_NaN();
  return local[0] - 2 + (row[0] ? 1 + delta : 1) * (local[1] + 1);
}
double innerJacobian(double, const int64_t *row, const uint64_t *column,
                     double, uint64_t, const uint64_t *) {
  return row[0] && column[0] ? 1 + delta : 1;
}
double outerResidual(double, const int64_t *) { return derivative + state; }
double outerJacobian(double, const int64_t *, const uint64_t *, double alpha,
                     uint64_t, const uint64_t *) { return 1 + alpha; }

struct Guard {
  Options options = getOptions();
#ifdef THREADS_ENABLE
  marco::runtime::multithreading::MultithreadingOptions threads =
      marco::runtime::multithreading::multithreadingOptions();
#endif
  explicit Guard(unsigned workers) {
#ifdef THREADS_ENABLE
    auto &t = marco::runtime::multithreading::multithreadingOptions();
    t.enableMultithreading = true;
    t.numOfThreads = workers;
#endif
    getOptions().absoluteTolerance = getOptions().relativeTolerance = 1e-12;
    getOptions().equidistantTimeGrid = true;
    state = .7;
    derivative = -.7;
    local = {2, -1};
    failingLocalCallback=false;
  }
  ~Guard() {
    getOptions() = options;
#ifdef THREADS_ENABLE
    marco::runtime::multithreading::multithreadingOptions() = threads;
#endif
  }
};

void prepare(IDAInstance &instance, Registry registry, bool invalidTarget = false,
             bool reverseEpochOrder = false) {
  uint64_t one[] = {1}, two[] = {2};
  int64_t row[] = {0, 1}, rows[] = {0, 2};
  auto x = instance.addStateVariable(1, one, getState, setState,
                                     getDerivative, setDerivative, "x");
  auto z = instance.addAlgebraicVariable(1, two, getLocal, setLocal, "z");
  auto inner = instance.addEquation(rows, 1, "G*(z-{2,-1})=0");
  auto outer = instance.addEquation(row, 1, "der(x)+x=0");
  instance.addVariableAccess(inner, z, first);
  instance.addVariableAccess(inner, z, second);
  instance.addVariableAccess(outer, x, first);
  instance.setResidualFunction(inner, innerResidual);
  instance.setResidualFunction(outer, outerResidual);
  instance.addJacobianFunction(inner, z, innerJacobian, 0, nullptr);
  instance.addJacobianFunction(outer, x, outerJacobian, 0, nullptr);
  instance.registerConstraintComponent(7);
  bool supportOnly=registry==Registry::SupportOnly || registry==Registry::ImplicitSupport ||
                   registry==Registry::SupportWithoutAuthority;
  if(registry!=Registry::SupportWithoutAuthority)
    instance.registerConstraintComponentRoleOwnership(7, supportOnly?"auxiliary_support":"position", 2, 2);
  instance.registerConstraintVariable(7, z, supportOnly?"algebraic":"dependent", "z");
  instance.registerConstraintEquation(7, inner, supportOnly?"auxiliary_support":"position", 0, "z");
  if (registry == Registry::Static || registry == Registry::Legacy || supportOnly) {
    instance.registerSolverExecutionGroup(31, "constraint",
        registry==Registry::SupportOnly?"exact_causalized":"implicit_closure", 0);
    instance.registerSolverExecutionGroupCertificate(31, 0, 0, 2, 2);
    instance.registerSolverExecutionGroupMember(31, 7);
    instance.enableConstraintComponentExecution(31);
    instance.registerConstraintVariableExecution(31, z, "local");
    instance.registerConstraintEquationExecution(31, inner, "local");
    if (registry == Registry::Legacy) {
      instance.registerConstraintStateSet(7, 10, true, "single");
      instance.registerConstraintStateSetVariable(7, 10, z, "local", "z");
      instance.registerConstraintStateSetEquation(
          7, 10, inner, "local", "position", 0, "z");
    }
  } else {
    const std::array<uint64_t, 2> epochs =
        reverseEpochOrder ? std::array<uint64_t, 2>{11, 10}
                          : std::array<uint64_t, 2>{10, 11};
    for (uint64_t epoch : epochs) {
      if (epoch == 11 && registry != Registry::DisconnectedEpoch) continue;
      instance.registerConstraintExecutionEpoch(
          17, epoch, epoch == 10, epoch == 10 ? "active" : "disconnected",
          0, 0, 0);
      instance.registerConstraintExecutionEpochGroup(
          17, epoch, 31, "constraint", "implicit_closure", 0, 0, 0, 2, 2);
      instance.registerConstraintExecutionEpochGroupMember(17, epoch, 31, 7);
      instance.registerConstraintExecutionEpochVariable(
          17, epoch, 31, z, "local", "z");
      instance.registerConstraintExecutionEpochEquation(
          17, epoch, 31, inner, "local");
      instance.registerConstraintExecutionEpochEquationMetadata(
          17, epoch, inner, "position", 0, "z");
    }
    if (invalidTarget)
      instance.registerConstraintExecutionEpochTransition(17, 10, 99);
  }
  instance.setEndTime(.2);
  instance.setTimeStep(.02);
}
} // namespace

TEST(IDAConstraintScopeTest, SoftRequestNeedsReachableCandidate) {
  for (unsigned workers : {1u, 2u}) {
    for (auto registry : {Registry::Static, Registry::Legacy,
                          Registry::SingleEpoch, Registry::DisconnectedEpoch}) {
      for (bool reverse : {false, true}) {
        Guard guard(workers);
        delta = 1e-4;
        IDAInstance instance;
        prepare(instance, registry, false, reverse);
        ASSERT_TRUE(instance.calcIC()) << int(registry);
        for (unsigned i = 1; i <= 10; ++i) {
          ASSERT_TRUE(instance.step()) << int(registry);
          EXPECT_NEAR(state, .7 * std::exp(-.02 * i), 2e-10);
          EXPECT_NEAR(derivative + state, 0, 2e-10);
          EXPECT_NEAR(local[0], 2, 1e-12);
          EXPECT_NEAR(local[1], -1, 1e-12);
        }
      }
    }
  }
}

TEST(IDAConstraintScopeTest, MissingAlternativeDoesNotRelaxHardCondition) {
  for (auto registry : {Registry::Static, Registry::Legacy,
                        Registry::SingleEpoch, Registry::DisconnectedEpoch}) {
    Guard guard(1);
    delta = 1e-10;
    IDAInstance instance;
    prepare(instance, registry);
    testing::internal::CaptureStderr();
    EXPECT_FALSE(instance.calcIC()) << int(registry);
    auto diagnostic = testing::internal::GetCapturedStderr();
    EXPECT_NE(diagnostic.find("dynamic_state_selection_required"),
              std::string::npos);
    EXPECT_NE(diagnostic.find("unsafe_basis_health_certificate"),
              std::string::npos);
    EXPECT_DOUBLE_EQ(state, .7);
    EXPECT_DOUBLE_EQ(derivative, -.7);
    EXPECT_EQ(local, (std::array<double, 2>{2, -1}));
  }
}

TEST(IDAConstraintScopeTest, MissingTransitionTargetIsInvalidNotUnavailable) {
  Guard guard(1);
  delta = 1e-4;
  IDAInstance instance;
  prepare(instance, Registry::SingleEpoch, true);
  testing::internal::CaptureStderr();
  EXPECT_FALSE(instance.initialize());
  auto diagnostic = testing::internal::GetCapturedStderr();
  EXPECT_NE(diagnostic.find("transition_target_missing"), std::string::npos);
  EXPECT_DOUBLE_EQ(state, .7);
  EXPECT_EQ(local, (std::array<double, 2>{2, -1}));
}

TEST(IDAConstraintScopeTest, StaticAlgebraicSupportUsesFullClosureHealth) {
  // 中文：局部全代数与外层真实ODE并存；不能把混合DAE的全部代数量移走。
  // A local algebraic closure coexists with an actual outer ODE. This does not
  // reclassify all algebraic variables of a mixed DAE or fabricate a chart.
  for (unsigned workers:{1u,2u}) {
    for(auto registry:{Registry::SupportOnly,Registry::ImplicitSupport}) {
      Guard guard(workers);
      delta=1e-4;
      IDAInstance instance;
      prepare(instance,registry);
      ASSERT_TRUE(instance.calcIC());
      for (unsigned i=1;i<=10;++i) {
        ASSERT_TRUE(instance.step());
        EXPECT_NEAR(state,.7*std::exp(-.02*i),2e-10);
        EXPECT_NEAR(derivative+state,0,2e-10);
        EXPECT_NEAR(local[0],2,1e-12);
        EXPECT_NEAR(local[1],-1,1e-12);
      }
    }
  }
}

TEST(IDAConstraintScopeTest, MissingChartWithoutStaticAuthorityRemainsRejected) {
  Guard guard(1);
  delta=1e-4;
  IDAInstance instance;
  prepare(instance,Registry::SupportWithoutAuthority);
  testing::internal::CaptureStderr();
  EXPECT_FALSE(instance.calcIC());
  auto diagnostic=testing::internal::GetCapturedStderr();
  EXPECT_NE(diagnostic.find("condition_block_not_square"),std::string::npos) << diagnostic;
  EXPECT_DOUBLE_EQ(state,.7);
  EXPECT_EQ(local,(std::array<double,2>{2,-1}));
}

TEST(IDAConstraintScopeTest, SupportClosureZeroResidualDoesNotProveJacobianHealth) {
  Guard guard(1);
  delta=0;
  IDAInstance instance;
  prepare(instance,Registry::SupportOnly);
  testing::internal::CaptureStderr();
  EXPECT_FALSE(instance.calcIC());
  auto diagnostic=testing::internal::GetCapturedStderr();
  EXPECT_NE(diagnostic.find("local_algebraic_closure_failed"),std::string::npos) << diagnostic;
  EXPECT_DOUBLE_EQ(state,.7);
  EXPECT_EQ(local,(std::array<double,2>{2,-1}));
}

TEST(IDAConstraintScopeTest, SupportClosureCallbackFailureDoesNotPublishTrial) {
  Guard guard(1);
  delta=1e-4;
  failingLocalCallback=true;
  IDAInstance instance;
  prepare(instance,Registry::SupportOnly);
  testing::internal::CaptureStderr();
  EXPECT_FALSE(instance.calcIC());
  auto diagnostic=testing::internal::GetCapturedStderr();
  EXPECT_NE(diagnostic.find("initial_scaling_jacobian_unavailable"),std::string::npos);
  EXPECT_DOUBLE_EQ(state,.7);
  EXPECT_EQ(local,(std::array<double,2>{2,-1}));
}
