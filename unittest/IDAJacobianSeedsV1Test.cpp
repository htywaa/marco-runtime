#include "marco/Runtime/Solvers/IDA/Instance.h"
#include "gtest/gtest.h"
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

using namespace marco::runtime::sundials::ida;
using marco::runtime::sundials::Equation;
using marco::runtime::sundials::Variable;
namespace {
std::array<double, 2> values{1, 2}, rates{3, 4};
unsigned calls = 0;
int callbackFailure = 0;
double get(const uint64_t *i) { return values[i[0]]; }
void set(double x, const uint64_t *i) { values[i[0]] = x; }
double getRate(const uint64_t *i) { return rates[i[0]]; }
void setRate(double x, const uint64_t *i) { rates[i[0]] = x; }
void access(const int64_t *row, uint64_t *column) { column[0] = row[0] - 2; }
double residual(double, const int64_t *row) {
  auto i = row[0] - 2;
  return values[i] * values[i] - 3 * rates[i];
}
double dual(double, const int64_t *row, const uint64_t *column,
            double valueWeight, double rateWeight, uint64_t, const uint64_t *) {
  return row[0] - 2 == int64_t(column[0])
      ? 2 * values[column[0]] * valueWeight - 3 * rateWeight : 0;
}
double legacy(double time, const int64_t *row, const uint64_t *column,
              double alpha, uint64_t pool, const uint64_t *seeds) {
  return dual(time, row, column, 1, alpha, pool, seeds);
}
int32_t indexed(double time, uint64_t count, const int64_t *rows,
                uint64_t rowStride, const uint64_t *columns, uint64_t columnStride,
                const double *v, const double *d,
                uint64_t pool, const uint64_t *seeds, double *out) {
  ++calls;
  if (callbackFailure == -2) throw std::runtime_error("callback");
  if (callbackFailure) return callbackFailure;
  for (uint64_t i = 0; i < count; ++i)
    out[i] = dual(time, rows + i * rowStride, columns + i * columnStride,
                  v[i], d[i], pool, seeds);
  return 0;
}
struct Model {
  IDAInstance instance;
  Variable variable;
  Equation equation;
  MarcoIDAJacobianSeedsV1 descriptor;
  Model() {
    values = {1, 2}; rates = {3, 4}; callbackFailure = 0; calls = 0;
    instance.setStartTime(0); instance.setEndTime(1); instance.setTimeStep(.1);
    uint64_t dimensions[]{2}; int64_t range[]{2, 4};
    variable = instance.addStateVariable(1, dimensions, get, set, getRate, setRate, "x");
    equation = instance.addEquation(range, 1, "x^2 - 3*der(x)");
    instance.addVariableAccess(equation, variable, access);
    instance.setResidualFunction(equation, residual);
    instance.addJacobianFunction(equation, variable, legacy, 0, nullptr);
    descriptor = {1, sizeof(MarcoIDAJacobianSeedsV1), 1, 1, 0,
                  reinterpret_cast<const void *>(legacy), dual, indexed};
  }
  int32_t install() {
    return _MidaRegisterJacobianSeedsV1(&instance, equation, variable, &descriptor);
  }
};
} // namespace

// ABI/registration mechanisms only; generated .mo F/J tests separately prove
// producer reachability and common AD semantics.
TEST(IDAJacobianSeedsV1, IndependentWeightsAndNonzeroEquationCoordinates) {
  Model model;
  ASSERT_EQ(model.install(), 0);
  ASSERT_TRUE(model.instance.initialize());
  int64_t rows[]{2, 3, 2, 3, 3};
  uint64_t columns[]{0, 1, 1, 1, 1};
  double v[]{1, 0, 1, 0, -2}, d[]{0, 1, 17, 0, 3}, out[5]{};
  ASSERT_EQ(model.instance.evaluateJacobianSeedsV1(model.equation, model.variable,
      0, 5, rows, 5, columns, 5, v, d, 5, 0, nullptr, 0, out, 5), 0);
  EXPECT_EQ(calls, 1u);
  for (unsigned i = 0; i < 5; ++i)
    EXPECT_EQ(out[i], dual(0, rows+i, columns+i, v[i], d[i], 0, nullptr));
  EXPECT_EQ(out[1], -3);
  EXPECT_EQ(out[2], 0);
  EXPECT_EQ(out[3], 0);
  EXPECT_EQ(out[4], -17);
}

TEST(IDAJacobianSeedsV1, InvalidAndStaleBindingsAreStickyAndFrozen) {
  for (unsigned bad = 0; bad < 7; ++bad) {
    Model model;
    if (bad == 0) model.descriptor.version = 2;
    if (bad == 1) --model.descriptor.descriptorBytes;
    if (bad == 2) model.descriptor.equationRank = 2;
    if (bad == 3) model.descriptor.variableRank = 2;
    if (bad == 4) model.descriptor.seedCount = 1;
    if (bad == 5) model.descriptor.legacyJacobian = nullptr;
    if (bad == 6) model.descriptor.evaluateIndexed = nullptr;
    EXPECT_LT(model.install(), 0);
    EXPECT_FALSE(model.instance.initialize());
  }
  {
    Model model;
    ASSERT_EQ(model.install(), 0);
    model.instance.addJacobianFunction(model.equation, model.variable, legacy, 0, nullptr);
    EXPECT_FALSE(model.instance.initialize());
  }
  {
    Model model;
    ASSERT_EQ(model.install(), 0);
    ASSERT_TRUE(model.instance.initialize());
    EXPECT_LT(model.install(), 0);
    EXPECT_FALSE(model.instance.step());
  }
}

TEST(IDAJacobianSeedsV1, CompactBindingUsesTheActualDirectoryAndRejectsStaleTargets) {
  {
    Model model;
    ASSERT_EQ(_MidaBindJacobianSeedsV1(&model.instance, model.equation, model.variable,
        reinterpret_cast<const void *>(legacy), dual, indexed), 0);
    ASSERT_TRUE(model.instance.initialize());
    int64_t row=3; uint64_t column=1; double valueWeight=-2, rateWeight=3, result=0;
    ASSERT_EQ(model.instance.evaluateJacobianSeedsV1(model.equation,model.variable,
        0,1,&row,1,&column,1,&valueWeight,&rateWeight,1,0,nullptr,0,&result,1),0);
    EXPECT_EQ(result,-17);
    EXPECT_LT(model.install(),0);
    EXPECT_FALSE(model.instance.step());
  }
  for (unsigned bad=0;bad<5;++bad) {
    Model model;
    auto status=_MidaBindJacobianSeedsV1(&model.instance,
        bad==0?model.equation+1:model.equation,bad==1?model.variable+1:model.variable,
        bad==2?nullptr:reinterpret_cast<const void *>(legacy),
        bad==3?nullptr:dual,bad==4?nullptr:indexed);
    EXPECT_LT(status,0);
    EXPECT_FALSE(model.instance.initialize());
  }
}

TEST(IDAJacobianSeedsV1, InvalidShapesCoordinatesAndCallbacksDoNotPublish) {
  Model model;
  ASSERT_EQ(model.install(), 0);
  ASSERT_TRUE(model.instance.initialize());
  int64_t row = 2; uint64_t column = 0;
  double v = 0, d = 1, output = 123;
  auto invoke = [&](uint64_t rowCount = 1) {
    return model.instance.evaluateJacobianSeedsV1(model.equation, model.variable,
        0, 1, &row, rowCount, &column, 1, &v, &d, 1, 0, nullptr, 0, &output, 1);
  };
  EXPECT_LT(invoke(0), 0);
  row = 1; EXPECT_LT(invoke(), 0);
  row = 2; column = 2; EXPECT_LT(invoke(), 0);
  column = 0; d = std::numeric_limits<double>::infinity(); EXPECT_LT(invoke(), 0);
  EXPECT_EQ(calls, 0u);
  EXPECT_EQ(output, 123);
  EXPECT_LT(model.instance.evaluateJacobianSeedsV1(model.equation, model.variable,
      0, UINT64_MAX, &row, UINT64_MAX, &column, UINT64_MAX, &v, &d,
      UINT64_MAX, 0, nullptr, 0, &output, UINT64_MAX), 0);
  d = 1; callbackFailure = 1; EXPECT_EQ(invoke(), 1);
  callbackFailure = -2; EXPECT_LT(invoke(), 0);
  EXPECT_EQ(output, 123);
  EXPECT_EQ(values, (std::array<double, 2>{1, 2}));
}
