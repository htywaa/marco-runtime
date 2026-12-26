#include "marco/Runtime/Solvers/IDA/Instance.h"
#include "marco/Runtime/Solvers/IDA/Options.h"
#include "marco/Runtime/Multithreading/Options.h"
#include "gtest/gtest.h"
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

using namespace marco::runtime::sundials;
using namespace marco::runtime::sundials::ida;
namespace {
struct Model {
  double values[4]{0, 1, 1, 0}; // x, der(x), non-IDA q, auxiliary model value
  int64_t marker{9007199254740993LL};
  double time{0};
  double threshold{.3};
  ModelRelationV1 relation{ModelRelationV1::Less};
  IDAInstance *instance{nullptr};
  bool stateRoot{false}, throwCallback{false}, failRestore{false}, cycle{false};
  bool throwUpdate{false}, failRestart{false};
  bool adjacent{false};
  bool mixedAlgebraic{false}, throwPredictor{false};
};
Model *current;
struct Guard {
  Options options = getOptions();
#ifdef THREADS_ENABLE
  marco::runtime::multithreading::MultithreadingOptions threads =
      marco::runtime::multithreading::multithreadingOptions();
#endif
  Guard() {
    getOptions().equidistantTimeGrid = true;
    getOptions().relativeTolerance = getOptions().absoluteTolerance = 1e-11;
#ifdef THREADS_ENABLE
    marco::runtime::multithreading::multithreadingOptions().numOfThreads = 1;
#endif
  }
  ~Guard() {
    getOptions() = options;
#ifdef THREADS_ENABLE
    marco::runtime::multithreading::multithreadingOptions() = threads;
#endif
  }
};
constexpr uint64_t bytes = sizeof(Model::values) + sizeof(Model::marker);
int32_t save(void *context, uint8_t *out, uint64_t count) {
  auto &model = *static_cast<Model *>(context);
  if (count != bytes) return -1;
  std::memcpy(out, model.values, sizeof(model.values));
  std::memcpy(out + sizeof(model.values), &model.marker, sizeof(model.marker));
  return 0;
}
int32_t restore(void *context, const uint8_t *in, uint64_t count) {
  auto &model = *static_cast<Model *>(context);
  if (count != bytes || model.failRestore) return -1;
  std::memcpy(model.values, in, sizeof(model.values));
  std::memcpy(&model.marker, in + sizeof(model.values), sizeof(model.marker));
  return 0;
}
int32_t setTime(void *context, double time) {
  static_cast<Model *>(context)->time = time;
  return 0;
}
int32_t update(void *context, double time) {
  auto &model = *static_cast<Model *>(context);
  model.time = time;
  if (model.adjacent) {
    bool first = model.instance->modelEventTruthV1(0, 0, time > model.threshold);
    bool second = model.instance->modelEventTruthV1(
        1, 0, time > std::nextafter(model.threshold, INFINITY));
    model.values[2] = first + 2 * second;
    model.values[3] = time + model.values[2];
    return 0;
  }
  const double value = model.stateRoot ? model.values[0] : time;
  bool literal = false;
  switch (model.relation) {
  case ModelRelationV1::Less: literal = value < model.threshold; break;
  case ModelRelationV1::LessEqual: literal = value <= model.threshold; break;
  case ModelRelationV1::Greater: literal = value > model.threshold; break;
  case ModelRelationV1::GreaterEqual: literal = value >= model.threshold; break;
  }
  bool truth = model.instance->modelEventTruthV1(0, 0, literal);
  if (!truth && model.throwUpdate)
    throw std::runtime_error("injected update callback exception");
  model.values[2] = truth ? 1 : 2;
  if (!model.mixedAlgebraic)
    model.values[3] = time + model.values[2];
  return 0;
}
int32_t root(void *context, double time, const int64_t *, double *gap, uint8_t *active) {
  auto &model = *static_cast<Model *>(context);
  if (model.throwCallback && time > .25)
    throw std::runtime_error("injected root callback exception");
  if (model.failRestart && time >= .3)
    getOptions().maxStepSize = -1;
  *gap = model.stateRoot ? model.values[0] - model.threshold : time - model.threshold;
  if (model.cycle && time >= .3)
    *gap = model.values[2] == 1 ? 1 : -1;
  *active = 1;
  return 0;
}
int32_t secondRoot(void *context, double time, const int64_t *, double *gap,
                   uint8_t *active) {
  auto &model = *static_cast<Model *>(context);
  *gap = time - std::nextafter(model.threshold, INFINITY);
  *active = 1;
  return 0;
}
double getX(const uint64_t *) { return current->values[0]; }
double getD(const uint64_t *) { return current->values[1]; }
void setX(double value, const uint64_t *) { current->values[0] = value; }
void setD(double value, const uint64_t *) { current->values[1] = value; }
double getZ(const uint64_t *) { return current->values[3]; }
void setZ(double value, const uint64_t *) { current->values[3] = value; }
double residual(double time, const int64_t *) {
  if (current->mixedAlgebraic && current->throwPredictor &&
      current->values[2] == 2 && time > current->threshold)
    throw std::runtime_error("injected event predictor exception");
  return current->values[1] - current->values[current->mixedAlgebraic ? 3 : 2];
}
double algebraicResidual(double time, const int64_t *) {
  return current->values[3] - current->values[2] * time;
}
double jacobian(double, const int64_t *, const uint64_t *, double alpha,
                 uint64_t, const uint64_t *) { return alpha; }
double algebraicJacobian(double, const int64_t *, const uint64_t *, double,
                          uint64_t, const uint64_t *) { return 1; }
double stateAlgebraicJacobian(double, const int64_t *, const uint64_t *, double,
                               uint64_t, const uint64_t *) { return -1; }
void access(const int64_t *, uint64_t *out) { out[0] = 0; }
void setup(IDAInstance &instance, Model &model, bool ode) {
  current = &model;
  model.instance = &instance;
  instance.setStartTime(0);
  instance.setEndTime(1);
  instance.setTimeStep(.37);
  if (ode) {
    uint64_t dimensions[]{1};
    int64_t domain[]{0, 1};
    auto variable = instance.addStateVariable(1, dimensions, getX, setX, getD, setD, "physical x");
    auto equation = instance.addEquation(domain, 1, "der(x)=q");
    instance.addVariableAccess(equation, variable, access);
    instance.setResidualFunction(equation, residual);
    uint64_t seed = 1;
    instance.addJacobianFunction(equation, variable, jacobian, 0, &seed);
    if (model.mixedAlgebraic) {
      auto algebraic = instance.addAlgebraicVariable(1, dimensions, getZ, setZ, "algebraic z");
      auto constraint = instance.addEquation(domain, 1, "z=q*time");
      instance.addVariableAccess(equation, algebraic, access);
      instance.addVariableAccess(constraint, algebraic, access);
      instance.setResidualFunction(constraint, algebraicResidual);
      instance.addJacobianFunction(equation, algebraic, stateAlgebraicJacobian, 0, &seed);
      instance.addJacobianFunction(constraint, algebraic, algebraicJacobian, 0, &seed);
    }
  }
  ModelEventFamilyV1 families[]{{sizeof(ModelEventFamilyV1),
      model.adjacent ? ModelRelationV1::Greater : model.relation,
      0, nullptr, 0, model.stateRoot ? 0 : 1, model.threshold, root},
      {sizeof(ModelEventFamilyV1), ModelRelationV1::Greater, 0, nullptr, 0, 1,
       std::nextafter(model.threshold, INFINITY), secondRoot}};
  ModelEventsV1 description{1, sizeof(ModelEventsV1), model.adjacent ? 2u : 1u, families, &model,
      bytes, save, restore, update, setTime};
  instance.setModelEventsV1(&description);
}
}

TEST(IDAModelEvents, TimeAndStateRootsKeepOutputGridAndContinuousState) {
  Guard guard;
  for (bool state : {false, true}) {
    Model model;
    model.stateRoot = state;
    IDAInstance instance;
    setup(instance, model, true);
    ASSERT_TRUE(instance.calcIC());
    for (double time : {.37, .74, 1.0}) {
      ASSERT_TRUE(instance.step());
      EXPECT_DOUBLE_EQ(instance.getCurrentTime(), time);
      EXPECT_NEAR(model.values[0], .3 + 2 * (time - .3), 1e-9);
      EXPECT_NEAR(model.values[1], 2, 1e-10);
      EXPECT_DOUBLE_EQ(model.values[2], 2);
    }
  }
}

TEST(IDAModelEvents, KnownTimeQueueWorksWithoutOuterState) {
  Guard guard;
  Model model;
  IDAInstance instance;
  setup(instance, model, false);
  ASSERT_TRUE(instance.calcIC());
  ASSERT_TRUE(instance.step());
  EXPECT_DOUBLE_EQ(instance.getCurrentTime(), .37);
  EXPECT_DOUBLE_EQ(model.values[2], 2);
}

TEST(IDAModelEvents, MixedDAEPredictorIsInstalledAfterTheStableFixedPoint) {
  // 中文：x'=z，z=q*t；q在真实时间事件处从1跳到2。代数量可跳，
  // x必须连续，事件后z'的预测从1变为2；默认首步和原误差控制不变。
  // English: x'=z, z=q*t with q changing from 1 to 2 at the time event.
  // z may jump; x stays continuous and the new algebraic predictor is 2.
  Guard guard;
  getOptions().relativeTolerance = getOptions().absoluteTolerance = 1e-13;
  Model model;
  model.mixedAlgebraic = true;
  IDAInstance instance;
  setup(instance, model, true);
  ASSERT_TRUE(instance.calcIC());
  for (double time : {.37, .74, 1.0}) {
    ASSERT_TRUE(instance.step());
    EXPECT_DOUBLE_EQ(instance.getCurrentTime(), time);
    EXPECT_NEAR(model.values[0], time * time - .045, 1e-10);
    EXPECT_NEAR(model.values[1], 2 * time, 1e-10);
    EXPECT_NEAR(model.values[3], 2 * time, 1e-10);
    EXPECT_DOUBLE_EQ(model.values[2], 2);
  }
}

TEST(IDAModelEvents, EventPredictorFailureRestoresThePhysicalEntry) {
  // 中文：直接注入的回调异常只作事务防御证据；正常源可达性由工程内
  // 平滑／时间事件矩阵另验。失败不得发布事件后代数量或关系状态。
  // English: The injected callback failure is defensive transaction evidence;
  // normal source reachability is checked separately. No post-event values or
  // relation state may escape the failed predictor installation.
  Guard guard;
  Model model;
  model.mixedAlgebraic = true;
  IDAInstance instance;
  setup(instance, model, true);
  ASSERT_TRUE(instance.calcIC());
  model.throwPredictor = true;
  EXPECT_FALSE(instance.step());
  EXPECT_DOUBLE_EQ(instance.getCurrentTime(), .3);
  EXPECT_NEAR(model.values[0], .045, 1e-9);
  EXPECT_NEAR(model.values[1], .3, 1e-10);
  EXPECT_NEAR(model.values[3], .3, 1e-10);
  EXPECT_DOUBLE_EQ(model.values[2], 1);
  EXPECT_EQ(model.marker, 9007199254740993LL);
  EXPECT_TRUE(instance.modelEventTruthV1(0, 0, false));
}

TEST(IDAModelEvents, RootCallbackExceptionRestoresAllModelState) {
  Guard guard;
  Model model;
  model.stateRoot = true;
  IDAInstance instance;
  setup(instance, model, true);
  ASSERT_TRUE(instance.calcIC());
  model.throwCallback = true;
  EXPECT_FALSE(instance.step());
  EXPECT_NEAR(model.values[0], instance.getCurrentTime(), 1e-10);
  EXPECT_DOUBLE_EQ(model.values[1], 1);
  EXPECT_DOUBLE_EQ(model.values[2], 1);
  EXPECT_DOUBLE_EQ(model.values[3], model.time + 1);
  EXPECT_EQ(model.marker, 9007199254740993LL);
}

TEST(IDAModelEvents, FailedRestoreIsFailStop) {
  Guard guard;
  Model model;
  model.stateRoot = true;
  IDAInstance instance;
  setup(instance, model, true);
  ASSERT_TRUE(instance.calcIC());
  model.throwCallback = model.failRestore = true;
  EXPECT_FALSE(instance.step());
  EXPECT_FALSE(instance.step());
}

TEST(IDAModelEvents, DefensiveNonconvergentCallbackRollsBackWholeTransaction) {
  // This directly injected descriptor is a defensive callback-transaction
  // test, not evidence that a discontinuous root is produced by normal .mo.
  Guard guard;
  Model model;
  model.cycle = true;
  IDAInstance instance;
  setup(instance, model, false);
  ASSERT_TRUE(instance.calcIC());
  EXPECT_FALSE(instance.step());
  // Both outer-IDA and local-only paths now roll back to the physical event
  // entry, with the old configuration, rather than an earlier output point.
  EXPECT_DOUBLE_EQ(instance.getCurrentTime(), .3);
  EXPECT_DOUBLE_EQ(model.values[2], 1);
  EXPECT_DOUBLE_EQ(model.values[3], 1.3);
}

TEST(IDAModelEvents, UpdateExceptionRollsBackRelationsAndOpaqueState) {
  Guard guard;
  Model model;
  model.throwUpdate = true;
  IDAInstance instance;
  setup(instance, model, true);
  ASSERT_TRUE(instance.calcIC());
  EXPECT_FALSE(instance.step());
  // The accepted checkpoint is the continuous solution at the root, before
  // publishing its new relation configuration.
  EXPECT_DOUBLE_EQ(instance.getCurrentTime(), .3);
  EXPECT_NEAR(model.values[0], .3, 1e-10);
  EXPECT_DOUBLE_EQ(model.values[1], 1);
  EXPECT_DOUBLE_EQ(model.values[2], 1);
  EXPECT_DOUBLE_EQ(model.values[3], model.time + 1);
  EXPECT_EQ(model.marker, 9007199254740993LL);
  EXPECT_TRUE(instance.modelEventTruthV1(0, 0, false));
}

TEST(IDAModelEvents, DefensiveRestartFailureRestoresCheckpointThenFailStops) {
  // A hostile callback changes a public solver option to force the real
  // SUNDIALS reconfiguration to fail. This is a defensive ABI test, not a
  // claim that normal Modelica code mutates solver options.
  Guard guard;
  Model model;
  model.failRestart = true;
  IDAInstance instance;
  setup(instance, model, true);
  ASSERT_TRUE(instance.calcIC());
  EXPECT_FALSE(instance.step());
  EXPECT_DOUBLE_EQ(instance.getCurrentTime(), .3);
  EXPECT_NEAR(model.values[0], .3, 1e-10);
  EXPECT_DOUBLE_EQ(model.values[1], 1);
  EXPECT_DOUBLE_EQ(model.values[2], 1);
  EXPECT_EQ(model.marker, 9007199254740993LL);
  EXPECT_FALSE(instance.step());
}

TEST(IDAModelEvents, OutputAtAndImmediatelyAfterKnownRootPreservesOriginalGrid) {
  Guard guard;
  for (double end : {.3, 1.0})
    for (double grid : {.1, .11, .3, .37}) {
      Model model;
      IDAInstance instance;
      setup(instance, model, true);
      instance.setEndTime(end);
      instance.setTimeStep(grid);
      ASSERT_TRUE(instance.calcIC());
      for (uint64_t index = 1; instance.getCurrentTime() < end; ++index) {
        ASSERT_TRUE(instance.step());
        const double time = std::min(end, index * grid);
        EXPECT_DOUBLE_EQ(instance.getCurrentTime(), time);
        EXPECT_NEAR(model.values[0], time + std::max(time-.3, 0.0), 1e-9);
        EXPECT_DOUBLE_EQ(model.values[2], time < .3 ? 1 : 2);
      }
    }
}

TEST(IDAModelEvents, ContinuousEntryAtNonzeroTimeUsesTheDeclaredZeroSide) {
  Guard guard;
  for (bool outer : {false, true})
    for (auto kind : {ModelRelationV1::Less, ModelRelationV1::LessEqual}) {
      Model model;
      model.threshold = 7.25;
      model.relation = kind;
      IDAInstance instance;
      setup(instance, model, outer);
      instance.setStartTime(model.threshold);
      instance.setEndTime(7.65);
      instance.setTimeStep(.1);
      ASSERT_TRUE(instance.calcIC());
      EXPECT_DOUBLE_EQ(model.values[2], kind == ModelRelationV1::Less ? 2 : 1);
      ASSERT_TRUE(instance.step());
      EXPECT_DOUBLE_EQ(model.values[2], 2);
      if (outer)
        EXPECT_NEAR(model.values[0], .2, 1e-9);
    }
}

TEST(IDAModelEvents, AdjacentPhysicalEventsDoNotConsumeOrReuseOutputSamples) {
  Guard guard;
  for (double grid : {.1, .11, .37}) {
    Model model;
    model.adjacent = true;
    IDAInstance instance;
    setup(instance, model, true);
    instance.setTimeStep(grid);
    ASSERT_TRUE(instance.calcIC());
    for (uint64_t index = 1; instance.getCurrentTime() < 1; ++index) {
      ASSERT_TRUE(instance.step());
      const double time = std::min(1., index * grid);
      EXPECT_DOUBLE_EQ(instance.getCurrentTime(), time);
      EXPECT_NEAR(model.values[0], std::max(0., time-.3) +
                  2*std::max(0., time-std::nextafter(.3, INFINITY)), 1e-9);
      EXPECT_EQ(model.values[2], (time >= .3) +
                  2*(time >= std::nextafter(.3, INFINITY)));
    }
  }
}

TEST(IDAModelEvents, InitialZeroStateDepartureIsObservedBeforeOutput) {
  Guard guard;
  for (double grid : {.1, .11, .37})
    for (auto kind : {ModelRelationV1::Less, ModelRelationV1::LessEqual,
                      ModelRelationV1::Greater, ModelRelationV1::GreaterEqual}) {
      Model model;
      model.stateRoot = true;
      model.threshold = 0;
      model.relation = kind;
      IDAInstance instance;
      setup(instance, model, true);
      instance.setTimeStep(grid);
      ASSERT_TRUE(instance.calcIC());
      ASSERT_TRUE(instance.step());
      const double rate = kind == ModelRelationV1::Greater ||
                          kind == ModelRelationV1::GreaterEqual ? 1 : 2;
      EXPECT_DOUBLE_EQ(model.values[2], rate);
      EXPECT_NEAR(model.values[0], rate * grid, 1e-9);
    }
}
