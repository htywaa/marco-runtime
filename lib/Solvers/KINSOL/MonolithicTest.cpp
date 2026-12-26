#include "MonolithicClosure.h"
#include "marco/Runtime/Solvers/IDA/LinearOptions.h"
#include "gtest/gtest.h"
#include <algorithm>
#include <cmath>
#include <sstream>

namespace marco::runtime::sundials::kinsol {
namespace {
using Model = ReconstructedNonlinearSystem;
using Vec = std::vector<double>;
using E = Model::Evaluation;

TEST(Monolithic, ClosedSelection) {
  using namespace marco::runtime::sundials::ida;
  EXPECT_EQ(parseC2Local("auto"), C2Local::Automatic);
  EXPECT_EQ(parseC2Local("hierarchical"), C2Local::Hierarchical);
  EXPECT_EQ(parseC2Local("monolithic"), C2Local::Monolithic);
  EXPECT_FALSE(parseC2Local("mono"));
  EXPECT_FALSE(parseC2Local(""));
  EXPECT_FALSE(parseC2Local("auto,monolithic"));
}

// x = 2w, d = x + w, 5w + d + 0.5*w(next) = b. Even and odd columns
// must be separated, including across the periodic seam. The source order
// and the protected block order differ.
// 中文：在一个环上压缩互不相交的方向，保留跨界相邻项和层间定义。
struct Ring {
  Model::HierarchicalLayout layout;
  Model::Configuration cfg{
      {0, 0, 1e-12, 1e-12, 1e8, true, true}, Vec(12, 1), Vec(12, 1)};
  Vec entries;
  bool invalid = false, deny = false;
  unsigned calls = 0;
  Ring() {
    auto &l = layout.original;
    l.epoch = 2;
    l.size = 12;
    l.rowPointers.push_back(0);
    for (uint64_t i = 0; i < 4; ++i) {
      l.columnIndices.insert(l.columnIndices.end(), {i, 4 + i});
      entries.insert(entries.end(), {1, -2});
      l.rowPointers.push_back(entries.size());
      l.protectedRows.push_back(i);
      l.protectedColumns.push_back(i);
    }
    layout.blocks = {{{2, 3, 0, 1}, {2, 3, 0, 1}}};
    for (uint64_t i = 0; i < 4; ++i) {
      l.columnIndices.insert(l.columnIndices.end(),
                             {4 + i, 4 + (i + 1) % 4, 8 + i});
      entries.insert(entries.end(), {5, .5, 1});
      if (i == 3) {
        std::swap(l.columnIndices[17], l.columnIndices[18]);
        std::swap(entries[17], entries[18]);
      }
      l.rowPointers.push_back(entries.size());
      l.feedbackRows.push_back(4 + i);
      l.feedbackColumns.push_back(4 + i);
    }
    for (uint64_t i = 0; i < 4; ++i) {
      l.columnIndices.insert(l.columnIndices.end(), {i, 4 + i, 8 + i});
      entries.insert(entries.end(), {-1, -1, 1});
      l.rowPointers.push_back(entries.size());
      l.definitions.push_back({8 + i, 8 + i, 1});
    }
  }
  double dot(uint64_t i, const double *x) const {
    double v = 0;
    auto &l = layout.original;
    for (auto p = l.rowPointers[i]; p < l.rowPointers[i + 1]; ++p)
      v += entries[p] * x[l.columnIndices[p]];
    return v;
  }
  std::unique_ptr<Model> make() {
    Model::HierarchicalCallbacks h;
    h.definitions = [](double, double *x, const auto &ds) {
      for (auto i : ds)
        x[8 + i] = x[i] + x[4 + i];
      return E::Success;
    };
    h.residualRows = [this](double, const double *x, const auto &rows,
                            double *f) {
      for (auto i : rows)
        f[i] = dot(i, x);
      return E::Success;
    };
    h.jacobianRows = [this](double, const double *, const auto &rows,
                            double *j) {
      if (invalid)
        return E::CallbackFailure;
      const auto &p = layout.original.rowPointers;
      for (auto i : rows)
        std::copy(entries.data() + p[i], entries.data() + p[i + 1], j + p[i]);
      return E::Success;
    };
    h.original.reconstruct = [](double, double *x) {
      for (size_t i = 0; i < 4; ++i)
        x[8 + i] = x[i] + x[4 + i];
      return E::Success;
    };
    h.original.residual = [this](double, const double *x, double *f) {
      for (size_t i = 0; i < 12; ++i)
        f[i] = dot(i, x);
      return E::Success;
    };
    h.original.jacobian = [this](double, const double *, double *j) {
      std::copy(entries.begin(), entries.end(), j);
      return E::Success;
    };
    h.condition = [this](uint64_t, const auto &s) {
      ++calls;
      return !deny && s.rank == 4;
    };
    Model::Failure failure;
    return Model::createHierarchical(
        layout, cfg, h, [](auto, auto) { return true; }, failure);
  }
};
bool paid(uint64_t, uint64_t) { return true; }
const Model::Trial t{2, 1, 0, .5};

TEST(Monolithic, ConflictColoursAndAllOriginalRightHandSides) {
  Ring input;
  auto c = input.make();
  ASSERT_TRUE(c);
  EXPECT_FALSE(
      MonolithicClosure::attach(*c, false, false, paid)); // too small for auto
  EXPECT_FALSE(MonolithicClosure::attach(*c, true, false,
                                         [](auto, auto) { return false; }));
  ASSERT_TRUE(MonolithicClosure::attach(*c, true, true, paid));
  MonolithicClosure::select(*c, true, t);
  ASSERT_TRUE(c->beginRecovered(t, Vec(12)));
  ASSERT_TRUE(c->inspect(t));
  ASSERT_TRUE(c->qualifyRecovered(t));
  Vec rhs(12), y(12);
  for (size_t r = 0; r < 12; ++r) {
    rhs[r] = 1.;
    ASSERT_TRUE(c->applyInspectedLinear(t, rhs, y));
    for (size_t i = 0; i < 12; ++i)
      EXPECT_NEAR(input.dot(i, y.data()), rhs[i], 2e-15);
    ASSERT_TRUE(c->solveLinear(t, rhs, y));
    for (size_t i = 0; i < 12; ++i)
      EXPECT_NEAR(input.dot(i, y.data()), rhs[i], 2e-15);
    rhs[r] = 0.;
  }
  EXPECT_TRUE(c->inspect(t));
  EXPECT_GE(input.calls, 2);
  testing::internal::CaptureStderr();
  c.reset();
  auto msg = testing::internal::GetCapturedStderr();
  EXPECT_NE(msg.find("colors=2 "), std::string::npos) << msg;
  EXPECT_NE(msg.find("solves=24 refused=0"), std::string::npos) << msg;
  EXPECT_NE(msg.find("reuses=23 "), std::string::npos) << msg;
  EXPECT_EQ(msg.find("block_reuse=0 "), std::string::npos) << msg;
  EXPECT_NE(msg.find("composed_reuse=1 "), std::string::npos) << msg;
  EXPECT_NE(msg.find("feedback_reuse=1 "), std::string::npos) << msg;
}
TEST(Monolithic, OriginalAcceptanceAndStaleBindingCannotPublish) {
  Ring input;
  auto c = input.make();
  ASSERT_TRUE(c);
  ASSERT_TRUE(MonolithicClosure::attach(*c, true, false, paid));
  MonolithicClosure::select(*c, true, t);
  ASSERT_TRUE(c->beginRecovered(t, Vec(12)));
  ASSERT_TRUE(c->inspect(t));
  Vec rhs(12, 1), y(12, -9);
  EXPECT_FALSE(
      c->applyInspectedLinear(t, rhs, y, [](const Vec &) { return false; }));
  EXPECT_EQ(y, Vec(12, -9));
  EXPECT_FALSE(c->applyInspectedLinear({2, 2, 0, .5}, rhs, y));
  EXPECT_EQ(c->getFailure(), Model::Failure::StaleTrial);
  EXPECT_EQ(y, Vec(12, -9));
}
TEST(Monolithic, ChangedMatrixAndFailedHealthAreNotReused) {
  Ring input;
  auto c = input.make();
  ASSERT_TRUE(c);
  ASSERT_TRUE(MonolithicClosure::attach(*c, true, false, paid));
  MonolithicClosure::select(*c, true, t);
  ASSERT_TRUE(c->beginRecovered(t, Vec(12)));
  Vec rhs(12, 1), y(12);
  for (double v : {1., 3., .5}) {
    input.entries[0] = v;
    ASSERT_TRUE(c->inspect(t));
    ASSERT_TRUE(c->applyInspectedLinear(t, rhs, y));
    EXPECT_NEAR(input.dot(0, y.data()), 1., 1e-14);
  }
  input.deny = true;
  EXPECT_FALSE(c->inspect(t));
  EXPECT_FALSE(c->applyInspectedLinear(t, rhs, y));
  input.deny = false;
  input.invalid = true;
  EXPECT_FALSE(c->inspect(t));
  EXPECT_EQ(c->getFailure(), Model::Failure::CallbackFailure);
}
} // namespace
} // namespace marco::runtime::sundials::kinsol
