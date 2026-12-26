#include "marco/Runtime/Solvers/IDA/ModelEventsV1.h"
#include "gtest/gtest.h"
#include <cstring>
#include <cmath>
#include <limits>
#include <stdexcept>

using namespace marco::runtime::sundials::ida;
namespace {
struct Model {
  double state{4};
  int64_t integer{9007199254740993LL};
  bool throwRelation{false}, failRestore{false};
};
int32_t relation(void *context, double time, const int64_t *indices,
                 double *gap, uint8_t *active) {
  auto &model = *static_cast<Model *>(context);
  if (model.throwRelation)
    throw std::runtime_error("test relation failure");
  *gap = time - 30;
  *active = 1;
  return 0;
}
int32_t grid(void *context, double time, const int64_t *indices,
             double *gap, uint8_t *active) {
  *gap = 10 * indices[0] + indices[1] - time;
  *active = 1;
  return 0;
}
int32_t stateRelation(void *context, double, const int64_t *, double *gap, uint8_t *active) {
  *gap = static_cast<Model *>(context)->state;
  *active = 1;
  return 0;
}
constexpr uint64_t stateBytes = sizeof(double) + sizeof(int64_t);
int32_t save(void *context, uint8_t *bytes, uint64_t count) {
  if (count != stateBytes)
    return -1;
  auto &model = *static_cast<Model *>(context);
  std::memcpy(bytes, &model.state, sizeof(double));
  std::memcpy(bytes + sizeof(double), &model.integer, sizeof(int64_t));
  return 0;
}
int32_t restore(void *context, const uint8_t *bytes, uint64_t count) {
  auto &model = *static_cast<Model *>(context);
  if (model.failRestore || count != stateBytes)
    return -1;
  std::memcpy(&model.state, bytes, sizeof(double));
  std::memcpy(&model.integer, bytes + sizeof(double), sizeof(int64_t));
  return 0;
}
ModelEventFamilyV1 scalar() {
  return {sizeof(ModelEventFamilyV1), ModelRelationV1::LessEqual,
          0, nullptr, 0, 1, 30, relation};
}
ModelEventsV1 description(Model &model, ModelEventFamilyV1 &family) {
  return {1, sizeof(ModelEventsV1), 1, &family, &model, stateBytes, save, restore,
          nullptr, nullptr};
}
} // namespace

TEST(ModelEventsV1, CopiesAndFreezesDescriptors) {
  Model model;
  auto family = scalar();
  auto descriptor = description(model, family);
  ModelEventsRegistryV1 registry;
  ASSERT_TRUE(registry.configure(descriptor));
  family.time = 99;
  family.relation = ModelRelationV1::Greater;
  ASSERT_TRUE(registry.initialize(29));
  bool value = false;
  ASSERT_TRUE(registry.truth(0, 0, value));
  EXPECT_TRUE(value);
  EXPECT_DOUBLE_EQ(registry.nextTime(29, 31), 30);
  ModelEventsRegistryV1::State proposed;
  ASSERT_TRUE(registry.propose(30, registry.timeDirections(30), proposed));
  EXPECT_EQ(proposed.truth, std::vector<uint8_t>{0});
  EXPECT_TRUE(registry.truth(0, 0, value));
  EXPECT_TRUE(value); // A proposal never partially publishes configuration.
  ASSERT_TRUE(registry.publish(proposed));
  EXPECT_TRUE(registry.truth(0, 0, value));
  EXPECT_FALSE(value);
  ASSERT_TRUE(registry.propose(30, {}, proposed));
  EXPECT_EQ(proposed.truth, std::vector<uint8_t>{0});
  EXPECT_FALSE(registry.configure(descriptor));
}

TEST(ModelEventsV1, MatrixCoordinatesAndEmptyDomains) {
  Model model;
  int64_t domain[]{0, 2, 0, 3};
  auto family = scalar();
  family.rank = 2;
  family.domain = domain;
  family.timeDirection = 0;
  family.evaluate = grid;
  auto descriptor = description(model, family);
  ModelEventsRegistryV1 registry;
  ASSERT_TRUE(registry.configure(descriptor));
  domain[1] = 0; // Copied domains remain the original 2x3 layout.
  ASSERT_TRUE(registry.initialize(1));
  std::vector<double> roots(6);
  ASSERT_TRUE(registry.roots(1, roots.data()));
  // Root-search indicators encode the exact-zero relation side. Physical
  // callback gaps and literal initialization remain unchanged.
  EXPECT_EQ(roots, (std::vector<double>{-1, -1, 1, 9, 10, 11}));
  EXPECT_EQ(registry.state().truth, (std::vector<uint8_t>{1, 1, 0, 0, 0, 0}));
  ModelEventsRegistryV1 empty;
  ASSERT_TRUE(empty.configure(descriptor));
  ASSERT_TRUE(empty.initialize(1));
  EXPECT_EQ(empty.size(), 0);
  EXPECT_TRUE(empty.roots(1, nullptr));
}

TEST(ModelEventsV1, CallbackFailureAndVerifiedCheckpoint) {
  Model model;
  auto family = scalar();
  auto descriptor = description(model, family);
  ModelEventsRegistryV1 registry;
  ASSERT_TRUE(registry.configure(descriptor));
  ASSERT_TRUE(registry.initialize(0));
  std::vector<uint8_t> checkpoint;
  ASSERT_TRUE(registry.save(checkpoint));
  auto before = registry.state();
  model.throwRelation = true;
  ModelEventsRegistryV1::State proposed;
  EXPECT_FALSE(registry.propose(31, {}, proposed));
  EXPECT_EQ(registry.state(), before);
  model.state = -100;
  model.integer = 7;
  ASSERT_TRUE(registry.restore(checkpoint));
  EXPECT_DOUBLE_EQ(model.state, 4);
  EXPECT_EQ(model.integer, 9007199254740993LL);
  model.failRestore = true;
  EXPECT_FALSE(registry.restore(checkpoint));
}

TEST(ModelEventsV1, RejectsMalformedABIAndInvalidDomainsBeforeAllocation) {
  Model model;
  auto family = scalar();
  auto descriptor = description(model, family);
  descriptor.version = 2;
  ModelEventsRegistryV1 version;
  EXPECT_FALSE(version.configure(descriptor));
  descriptor.version = 1;
  int64_t domain[]{3, 2};
  family.rank = 1;
  family.domain = domain;
  ModelEventsRegistryV1 reversed;
  EXPECT_FALSE(reversed.configure(descriptor));
  domain[0] = 0;
  domain[1] = 2147483648LL;
  ModelEventsRegistryV1 tooMany;
  EXPECT_FALSE(tooMany.configure(descriptor));
  domain[1] = 1;
  descriptor.restore = nullptr;
  ModelEventsRegistryV1 incomplete;
  EXPECT_FALSE(incomplete.configure(descriptor));
}

TEST(ModelEventsV1, ExactZeroSidesAndPostEventDirectionAreDistinctFacts) {
  for (auto kind : {ModelRelationV1::Less, ModelRelationV1::LessEqual,
                    ModelRelationV1::Greater, ModelRelationV1::GreaterEqual}) {
    Model model;
    model.state = 0;
    auto family = scalar();
    family.relation = kind;
    family.timeDirection = 0;
    family.evaluate = stateRelation;
    auto descriptor = description(model, family);
    ModelEventsRegistryV1 registry;
    ASSERT_TRUE(registry.configure(descriptor));
    ASSERT_TRUE(registry.initialize(7.25));
    bool truth;
    ASSERT_TRUE(registry.truth(0, 0, truth));
    EXPECT_EQ(truth, kind == ModelRelationV1::LessEqual || kind == ModelRelationV1::GreaterEqual);
    double physicalGap, indicator;
    uint8_t active;
    ASSERT_EQ(stateRelation(&model, 7.25, nullptr, &physicalGap, &active), 0);
    EXPECT_DOUBLE_EQ(physicalGap, 0);
    ASSERT_TRUE(registry.roots(7.25, &indicator));
    EXPECT_NE(indicator, 0);
    ModelEventsRegistryV1::State proposed;
    ASSERT_TRUE(registry.propose(7.25, {1}, proposed));
    ASSERT_TRUE(registry.publish(proposed));
    ASSERT_TRUE(registry.roots(7.25, &indicator));
    EXPECT_GT(indicator, 0);
    model.state = -std::numeric_limits<double>::min();
    ASSERT_TRUE(registry.roots(7.25, &indicator));
    EXPECT_DOUBLE_EQ(indicator, model.state); // No numeric band around zero.
  }
}

TEST(ModelEventsV1, CumulativeRegistrationBudgetFailsBeforeLargeAllocation) {
  Model model;
  auto family = scalar();
  int64_t domain[]{0, std::numeric_limits<int>::max()};
  family.rank = 1;
  family.domain = domain;
  auto descriptor = description(model, family);
  ModelEventsRegistryV1 registry;
  EXPECT_FALSE(registry.configure(descriptor));
  EXPECT_NE(registry.error().find("resource_limit"), std::string::npos);
  EXPECT_FALSE(registry.isConfigured());
  EXPECT_EQ(registry.size(), 0);
  domain[1] = 14;
  EXPECT_TRUE(registry.configure(descriptor)); // No partial directory published.

  descriptor.modelStateBytes = std::numeric_limits<uint64_t>::max();
  ModelEventsRegistryV1 opaque;
  EXPECT_FALSE(opaque.configure(descriptor));
  EXPECT_NE(opaque.error().find("resource_limit"), std::string::npos);
  EXPECT_FALSE(opaque.isConfigured());
}

TEST(ModelEventsV1, AdjacentFloatingPointTimeEventsAreNotCoalesced) {
  Model model;
  ModelEventFamilyV1 families[]{scalar(), scalar()};
  const double first = .3;
  const double second = std::nextafter(first, std::numeric_limits<double>::infinity());
  families[0].time = first;
  families[1].time = second;
  families[1].timeDirection = -1;
  auto descriptor = description(model, families[0]);
  descriptor.familyCount = 2;
  ModelEventsRegistryV1 registry;
  ASSERT_TRUE(registry.configure(descriptor));
  ASSERT_TRUE(registry.initialize(0));
  EXPECT_DOUBLE_EQ(registry.nextTime(0, second), first);
  EXPECT_DOUBLE_EQ(registry.nextTime(first, second), second);
  EXPECT_EQ(registry.timeDirections(first), (std::vector<int>{1, 0}));
  EXPECT_EQ(registry.timeDirections(second), (std::vector<int>{0, -1}));
}

namespace {
struct NestedGuards {
  ModelEventsRegistryV1 *registry;
  uint64_t parent;
  bool cycle{false}, failChild{false};
  unsigned childCalls{0}, parentCalls{0};
};
int32_t parentGuard(void *opaque, double time, const int64_t *,
                    double *gap, uint8_t *active) {
  auto &model = *static_cast<NestedGuards *>(opaque);
  ++model.parentCalls;
  *active = 1;
  *gap = time - .03;
  return 0;
}
int32_t childGuard(void *opaque, double time, const int64_t *,
                   double *gap, uint8_t *active) {
  auto &model = *static_cast<NestedGuards *>(opaque);
  ++model.childCalls;
  bool parent;
  if (!model.registry->truth(model.cycle ? 1-model.parent : model.parent, 0, parent))
    return -1;
  *active = !parent;
  if (!*active) return 0;
  if (model.failChild) throw std::runtime_error("nested callback failure");
  *gap = time - .07;
  return 0;
}
} // namespace

TEST(ModelEventsV1, NewlyActiveGuardReadsSameProposalInEitherDirectoryOrder) {
  for (uint64_t parent : {0, 1}) {
    ModelEventsRegistryV1 registry;
    NestedGuards model{&registry, parent};
    ModelEventFamilyV1 families[]{scalar(), scalar()};
    families[parent].evaluate = parentGuard;
    families[parent].time = .03;
    families[parent].relation = ModelRelationV1::LessEqual;
    families[1-parent].evaluate = childGuard;
    families[1-parent].time = .07;
    families[1-parent].relation = ModelRelationV1::Less;
    ModelEventsV1 description{1, sizeof(ModelEventsV1), 2, families, &model,
                             0, nullptr, nullptr, nullptr, nullptr};
    ASSERT_TRUE(registry.configure(description));
    ASSERT_TRUE(registry.initialize(0));
    const auto before = registry.state();
    EXPECT_TRUE(before.truth[parent]);
    EXPECT_FALSE(before.active[1-parent]);
    model.childCalls = model.parentCalls = 0;
    ModelEventsRegistryV1::State proposed;
    ASSERT_TRUE(registry.propose(.03, registry.timeDirections(.03), proposed));
    EXPECT_FALSE(proposed.truth[parent]); // <= uses the post-event direction.
    EXPECT_TRUE(proposed.active[1-parent]);
    EXPECT_TRUE(proposed.truth[1-parent]);
    EXPECT_EQ(model.childCalls, 1);
    EXPECT_EQ(model.parentCalls, 1);
    EXPECT_EQ(registry.state(), before);
    model.failChild = true;
    EXPECT_FALSE(registry.propose(.03, registry.timeDirections(.03), proposed));
    EXPECT_EQ(registry.state(), before);
    model.failChild = false;
    ASSERT_TRUE(registry.propose(.03, registry.timeDirections(.03), proposed));
    ASSERT_TRUE(registry.publish(proposed));
    bool value;
    ASSERT_TRUE(registry.truth(1-parent, 0, value));
    EXPECT_TRUE(value);
  }
}

TEST(ModelEventsV1, ActivationDependencyCycleFailsWithoutPublication) {
  ModelEventsRegistryV1 registry;
  NestedGuards model{&registry, 0};
  ModelEventFamilyV1 families[]{scalar(), scalar()};
  families[0].evaluate = parentGuard;
  families[1].evaluate = childGuard;
  ModelEventsV1 description{1, sizeof(ModelEventsV1), 2, families, &model,
                           0, nullptr, nullptr, nullptr, nullptr};
  ASSERT_TRUE(registry.configure(description));
  ASSERT_TRUE(registry.initialize(0));
  const auto before = registry.state();
  model.cycle = true;
  ModelEventsRegistryV1::State proposed;
  EXPECT_FALSE(registry.propose(.03, {}, proposed));
  EXPECT_NE(registry.error().find("cyclic relation activation"), std::string::npos);
  EXPECT_EQ(registry.state(), before);
  model.cycle = false;
  ASSERT_TRUE(registry.propose(.03, {}, proposed)); // No stale TLS proposal.
}
