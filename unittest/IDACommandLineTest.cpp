#include "marco/Runtime/Drivers/IDA/CLI.h"
#include "marco/Runtime/Solvers/IDA/Options.h"
#include "marco/Runtime/Solvers/KINSOL/Options.h"
#include "gtest/gtest.h"
#include "../lib/Solvers/DimensionlessScaling.h"
#include <cstdlib>
#include <sstream>

namespace {
namespace ida = marco::runtime::sundials::ida;
namespace kinsol = marco::runtime::sundials::kinsol;

class IDACommandLineTest : public ::testing::Test {
protected:
  ida::Options saved = ida::getOptions();
  void SetUp() override { ida::getOptions() = ida::Options{}; }
  bool savedNominal = ida::nominalScaling();
  bool savedLimit = ida::explicitAbsoluteLimit();
  ida::OutputMode savedMode = ida::outputMode();
  void TearDown() override {
    ida::getOptions() = saved;
    ida::outputMode() = savedMode;
    ida::nominalScaling() = savedNominal;
    ida::explicitAbsoluteLimit() = savedLimit;
  }
  void parse(std::initializer_list<const char *> arguments) {
    argh::parser parser(static_cast<int>(arguments.size()), arguments.begin());
    ida::CommandLineOptions{}.parseCommandLineOptions(parser);
  }
};

TEST_F(IDACommandLineTest, RowUnitsAndNominalScale) {
  namespace scale = marco::runtime::sundials::scaling;
  for (double c : {1e-9, 1e-6, 1., 1e6, 1e9})
    EXPECT_NEAR(c * scale::inverseRowNorm(4*c), .25, 1e-15);
  EXPECT_EQ(scale::inverseRowNorm(0), 1.);
  double result;
  parse({"simulation", "--ida-nominal-scaling=off"});
  EXPECT_FALSE(ida::nominalScaling());
  ASSERT_TRUE(scale::tolerance(1e-7, 8, ida::nominalScaling(), result));
  EXPECT_DOUBLE_EQ(result, 1e-7);
  parse({"simulation"});
  EXPECT_TRUE(ida::nominalScaling());
  ASSERT_TRUE(scale::tolerance(1e-7, 8, ida::nominalScaling(), result));
  EXPECT_DOUBLE_EQ(result, 8e-7);
  EXPECT_FALSE(ida::explicitAbsoluteLimit());
  parse({"simulation", "--ida-absolute-tolerance=5e-7"});
  EXPECT_TRUE(ida::explicitAbsoluteLimit());
  EXPECT_TRUE(ida::nominalScaling());
  double cap = ida::getOptions().absoluteTolerance;
  ASSERT_TRUE(scale::tolerance(cap, 500, true, result, cap));
  EXPECT_DOUBLE_EQ(result, 5e-7);
  ASSERT_TRUE(scale::tolerance(cap, .25, true, result, cap));
  EXPECT_DOUBLE_EQ(result, 1.25e-7);
  EXPECT_FALSE(scale::tolerance(1e-7, -1, false, result));
  EXPECT_FALSE(scale::tolerance(1e-7, 0, true, result));
  EXPECT_FALSE(scale::tolerance(1e-7, std::numeric_limits<double>::infinity(), true, result));
}

TEST_F(IDACommandLineTest, OutputModeDefaultsAndExplicitOverride) {
  std::ostringstream help;
  ida::CommandLineOptions{}.printCommandLineOptions(help);
  EXPECT_NE(help.str().find("--ida-output-mode=strict|interpolated"), std::string::npos);
  if (!ida::forceFullPublication()) {
    parse({"model", "--ida-output-mode=interpolated"});
    EXPECT_EQ(ida::outputMode(), ida::OutputMode::Interpolated);
  }
  parse({"model"});
  EXPECT_EQ(ida::outputMode(), ida::OutputMode::Strict);
  parse({"model", "--ida-output-mode=strict"});
  EXPECT_EQ(ida::outputMode(), ida::OutputMode::Strict);
}

TEST_F(IDACommandLineTest, OutputModeRejectsMalformedAndConflictingRequests) {
  for (auto *flag : {"--ida-output-mode", "--ida-output-mode=",
                     "--ida-output-mode=fast", "--ida-output-mode=Strict"})
    EXPECT_EXIT(parse({"model", flag}), ::testing::ExitedWithCode(1),
                "strict or interpolated");
  EXPECT_EXIT(parse({"model", "--ida-output-mode=strict",
                     "--ida-output-mode=interpolated"}),
              ::testing::ExitedWithCode(1), "strict or interpolated");
#ifndef _WIN32
  EXPECT_EXIT({
    setenv("MARCO_IDA_FULL_PUBLICATION", "1", 1);
    parse({"model", "--ida-output-mode=interpolated"});
  }, ::testing::ExitedWithCode(1), "MARCO_IDA_FULL_PUBLICATION");
#endif
}

TEST_F(IDACommandLineTest, C2DefaultsAndOverridesAreIndependent) {
  auto ordinary = kinsol::getOptions();
  parse({"model"});
  EXPECT_DOUBLE_EQ(ida::getOptions().c2FunctionNormTolerance, 1e-12);
  EXPECT_DOUBLE_EQ(ida::getOptions().c2ScaledStepTolerance, 1e-14);
  parse({"model", "--ida-relative-tolerance=1e-9",
         "--ida-c2-function-norm-tolerance=1e-8",
         "--ida-c2-scaled-step-tolerance=1e-10"});
  EXPECT_DOUBLE_EQ(ida::getOptions().relativeTolerance, 1e-9);
  EXPECT_DOUBLE_EQ(ida::getOptions().c2FunctionNormTolerance, 1e-8);
  EXPECT_DOUBLE_EQ(ida::getOptions().c2ScaledStepTolerance, 1e-10);
  EXPECT_DOUBLE_EQ(kinsol::getOptions().fnormtol, ordinary.fnormtol);
  EXPECT_DOUBLE_EQ(kinsol::getOptions().scsteptol, ordinary.scsteptol);
}

TEST_F(IDACommandLineTest, InvalidC2TolerancesAreRejected) {
  for (const char *argument : {
           "--ida-c2-function-norm-tolerance=0",
           "--ida-c2-function-norm-tolerance=-1",
           "--ida-c2-function-norm-tolerance=nan",
           "--ida-c2-function-norm-tolerance=inf",
           "--ida-c2-function-norm-tolerance=1e999",
           "--ida-c2-function-norm-tolerance=1e-999",
           "--ida-c2-function-norm-tolerance=1e-8junk",
           "--ida-c2-function-norm-tolerance=",
           "--ida-c2-function-norm-tolerance",
           "--ida-c2-scaled-step-tolerance=0",
           "--ida-c2-scaled-step-tolerance=nan",
           "--ida-c2-scaled-step-tolerance="}) {
    EXPECT_EXIT(parse({"model", argument}), ::testing::ExitedWithCode(1),
                "expected one finite positive value");
  }
  EXPECT_EXIT(parse({"model", "--ida-c2-scaled-step-tolerance=1e-14",
                     "--ida-c2-scaled-step-tolerance=1e-8"}),
              ::testing::ExitedWithCode(1), "expected one finite positive value");
}

TEST_F(IDACommandLineTest, PositiveFiniteSubnormalIsAccepted) {
  parse({"model", "--ida-c2-function-norm-tolerance=1e-310"});
  EXPECT_GT(ida::getOptions().c2FunctionNormTolerance, 0);
  EXPECT_LT(ida::getOptions().c2FunctionNormTolerance, 1e-308);
}

TEST_F(IDACommandLineTest, PublicationLimitIsOptionalAndIndependent) {
  parse({"model", "--ida-publication-function-norm-tolerance=1e-10"});
  ASSERT_TRUE(ida::getOptions().publicationFunctionNormTolerance);
  EXPECT_DOUBLE_EQ(*ida::getOptions().publicationFunctionNormTolerance, 1e-10);
  EXPECT_DOUBLE_EQ(ida::getOptions().nonlinConvCoefIC, 0.0033);
  EXPECT_DOUBLE_EQ(ida::getOptions().c2FunctionNormTolerance, 1e-12);
  parse({"model"});
  EXPECT_FALSE(ida::getOptions().publicationFunctionNormTolerance);
  for (const char *argument : {"--ida-publication-function-norm-tolerance",
           "--ida-publication-function-norm-tolerance=",
           "--ida-publication-function-norm-tolerance=-1",
           "--ida-publication-function-norm-tolerance=0",
           "--ida-publication-function-norm-tolerance=nan",
           "--ida-publication-function-norm-tolerance=inf",
           "--ida-publication-function-norm-tolerance=1e-10x"}) {
    EXPECT_EXIT(parse({"model", argument}), ::testing::ExitedWithCode(1),
                "expected one finite positive value");
  }
  EXPECT_EXIT(parse({"model", "--ida-publication-function-norm-tolerance=1e-10",
                     "--ida-publication-function-norm-tolerance=1e-12"}),
              ::testing::ExitedWithCode(1), "expected one finite positive value");
}
} // namespace
