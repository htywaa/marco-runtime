#include "marco/Runtime/CLI/CLI.h"
#include "marco/Runtime/Drivers/Driver.h"
#include "marco/Runtime/Printers/CSV/Options.h"
#include "marco/Runtime/Simulation/CLI.h"
#include "marco/Runtime/Simulation/Options.h"
#include "marco/Runtime/Simulation/Runtime.h"
#include "gtest/gtest.h"
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace marco::runtime;

namespace {
double outputTestTime = 0;
double outputTestState = 0;
double outputTestAlgebraic = 0;
unsigned outputTestGetterCalls = 0;
int outputTestDriverStatus = 0;
std::vector<std::string> outputTestEvents;

class OutputContractDriver : public Driver {
public:
  using Driver::Driver;
  std::unique_ptr<cli::Category> getCLIOptions() override {
    return simulation::getCLIOptions();
  }
  int run() override {
    outputTestEvents.emplace_back("driver");
    // 中文：驱动负责其准备完成后的初始发布；本夹具不需要额外一致化。
    // Drivers own initial publication after preparation; this fixture needs
    // no additional consistency solve.
    getSimulation()->getPrinter()->printValues();
    // Both state advancement and non-solver algebraics precede printing,
    // exactly as in the production drivers.
    for (int i = 1; i <= 2; ++i) {
      setTime(i);
      outputTestState += 3;
      outputTestAlgebraic = outputTestState * outputTestState;
      getSimulation()->getPrinter()->printValues();
    }
    return outputTestDriverStatus;
  }
};

class SimulationOutputTest : public ::testing::Test {
protected:
  printing::PrintOptions savedPrint = printing::printOptions();
  simulation::Options savedSimulation = simulation::getOptions();
  CLI savedCLI = std::move(getCLI());
  std::filesystem::path previousDirectory = std::filesystem::current_path();
  std::filesystem::path directory;

  void SetUp() override {
    directory = std::filesystem::temp_directory_path() /
                ("marco-output-" + std::to_string(
                    std::chrono::steady_clock::now().time_since_epoch().count()));
    ASSERT_TRUE(std::filesystem::create_directory(directory));
    std::filesystem::current_path(directory);
    printing::printOptions() = {};
    simulation::getOptions() = {};
    getCLI() = CLI{};
    outputTestTime = outputTestState = outputTestAlgebraic = 0;
    outputTestGetterCalls = 0;
    outputTestDriverStatus = 0;
    outputTestEvents.clear();
  }
  void TearDown() override {
    std::filesystem::current_path(previousDirectory);
    std::filesystem::remove_all(directory);
    printing::printOptions() = savedPrint;
    simulation::getOptions() = savedSimulation;
    getCLI() = std::move(savedCLI);
  }
  int run(std::initializer_list<std::string> extra, std::string &output) {
    std::vector<std::string> arguments{"output-contract", "--end-time=2"};
    arguments.insert(arguments.end(), extra);
    std::vector<char *> argv;
    for (std::string &argument : arguments) {
      argv.push_back(argument.data());
    }
    testing::internal::CaptureStdout();
    int status = runSimulation(static_cast<int>(argv.size()), argv.data());
    output = testing::internal::GetCapturedStdout();
    return status;
  }
  void expectCompletedComputation() {
    EXPECT_DOUBLE_EQ(outputTestTime, 2);
    EXPECT_DOUBLE_EQ(outputTestState, 7);
    EXPECT_DOUBLE_EQ(outputTestAlgebraic, 49);
    EXPECT_EQ(outputTestEvents,
              (std::vector<std::string>{"init", "ic-begin", "ic-solve",
                                        "ic-end", "dynamic-begin", "driver",
                                        "dynamic-end", "deinit"}));
  }
};
} // namespace

// A model ABI fixture, not a replacement solver. It exercises the real
// runSimulation lifecycle, CLI and CSV printer together.
namespace marco::runtime {
std::unique_ptr<Driver> getDriver(Simulation *simulation) {
  return std::make_unique<OutputContractDriver>(simulation);
}
} // namespace marco::runtime

extern "C" {
bool hasExperimentStartTime() { return false; }
bool hasExperimentEndTime() { return false; }
double getExperimentStartTime() { return 0; }
double getExperimentEndTime() { return 2; }
double getTime() { return outputTestTime; }
void setTime(double time) { outputTestTime = time; }
char *getModelName() { static char name[] = "OutputContract"; return name; }
int64_t getNumOfVariables() { return 2; }
char *getVariableName(int64_t var) {
  static char state[] = "x";
  static char algebraic[] = "y";
  return var == 0 ? state : algebraic;
}
int64_t getVariableRank(int64_t) { return 0; }
bool isPrintable(int64_t) { return true; }
int64_t getVariableNumOfPrintableRanges(int64_t) { return 0; }
int64_t getVariablePrintableRangeBegin(int64_t, int64_t, int64_t) { return 0; }
int64_t getVariablePrintableRangeEnd(int64_t, int64_t, int64_t) { return 0; }
double getVariableValue(int64_t var, const int64_t *) {
  ++outputTestGetterCalls;
  return var == 0 ? outputTestState : outputTestAlgebraic;
}
int64_t getDerivative(int64_t) { return -1; }
void init() { outputTestEvents.emplace_back("init"); }
void deinit() { outputTestEvents.emplace_back("deinit"); }
void icModelBegin() { outputTestEvents.emplace_back("ic-begin"); }
void icModelEnd() { outputTestEvents.emplace_back("ic-end"); }
void solveICModel() {
  outputTestEvents.emplace_back("ic-solve");
  outputTestState = outputTestAlgebraic = 1;
}
void dynamicModelBegin() { outputTestEvents.emplace_back("dynamic-begin"); }
void dynamicModelEnd() { outputTestEvents.emplace_back("dynamic-end"); }
}

TEST_F(SimulationOutputTest, NoOutputPreservesWholeLifecycleAndValues) {
  std::string output;
  EXPECT_EQ(run({"--no-output", "--csv-output=missing/path/result.csv"}, output), 0);
  expectCompletedComputation();
  EXPECT_TRUE(output.empty());
  EXPECT_EQ(outputTestGetterCalls, 0u);
  EXPECT_TRUE(std::filesystem::is_empty(directory));
}

TEST_F(SimulationOutputTest, DefaultOutputPreservesFileAndStdout) {
  std::string output;
  EXPECT_EQ(run({}, output), 0);
  expectCompletedComputation();
  EXPECT_EQ(outputTestGetterCalls, 6u);
  std::ifstream file(directory / "OutputContract_res.csv");
  ASSERT_TRUE(file);
  std::ostringstream contents;
  contents << file.rdbuf();
  EXPECT_EQ(contents.str(), output);
  EXPECT_NE(output.find("2.000000000,7.000000000,49.000000000"), std::string::npos);
}

TEST_F(SimulationOutputTest, ExplicitFileIsSingleSink) {
  std::string text;
  ASSERT_EQ(run({"--output-file=alone.csv"}, text), 0);
  expectCompletedComputation();
  EXPECT_TRUE(text.empty());
  EXPECT_GT(std::filesystem::file_size(directory / "alone.csv"), 0u);
}

TEST_F(SimulationOutputTest, ExplicitMirrorReproducesBytes) {
  std::string text;
  ASSERT_EQ(run({"--output-file=both.csv","--mirror-stdout"}, text), 0);
  expectCompletedComputation();
  std::ifstream file(directory / "both.csv");
  std::ostringstream contents;
  contents << file.rdbuf();
  EXPECT_FALSE(text.empty());
  EXPECT_EQ(text, contents.str());
}

TEST_F(SimulationOutputTest, OneRowWritesBothScientificStreams) {
  std::string text;
  ASSERT_EQ(run({"--precision=17","--scientific-notation","--buffer-size=1"}, text), 0);
  std::ifstream file(directory / "OutputContract_res.csv");
  ASSERT_TRUE(file);
  std::ostringstream contents;
  contents << file.rdbuf();
  EXPECT_EQ(text, contents.str());
  EXPECT_NE(text.find("2.00000000000000000e+00,7.00000000000000000e+00,4.90000000000000000e+01"), std::string::npos);
  EXPECT_EQ(outputTestGetterCalls, 6u);
}

TEST_F(SimulationOutputTest, LargeBatchWritesBothSinksOnFailure) {
  std::string text;
  outputTestDriverStatus=42;
  ASSERT_EQ(run({"--precision=17","--scientific-notation","--buffer-size=1048576"}, text), 42);
  std::ifstream file(directory / "OutputContract_res.csv");
  ASSERT_TRUE(file);
  std::ostringstream contents;
  contents << file.rdbuf();
  EXPECT_EQ(text, contents.str());
  EXPECT_NE(text.find("2.00000000000000000e+00,7.00000000000000000e+00,4.90000000000000000e+01"), std::string::npos);
  EXPECT_EQ(outputTestGetterCalls, 6u);
}

TEST_F(SimulationOutputTest, NoOutputPreservesDriverFailureStatus) {
  outputTestDriverStatus = 42;
  std::string output;
  EXPECT_EQ(run({"--no-output"}, output), 42);
  expectCompletedComputation();
  EXPECT_TRUE(output.empty());
  EXPECT_TRUE(std::filesystem::is_empty(directory));
}

TEST_F(SimulationOutputTest, BinaryMetadataAndRowsShareTheOriginalSampling) {
  std::string text;
  ASSERT_EQ(run({"--output-format=bin", "--precision=1"}, text), 0);
  expectCompletedComputation();
  EXPECT_TRUE(text.empty());
  EXPECT_EQ(outputTestGetterCalls, 6u);
  std::ifstream file(directory / "OutputContract_res.bin", std::ios::binary);
  ASSERT_TRUE(file);
  std::ostringstream bytes;
  bytes << file.rdbuf();
  const std::string data = bytes.str();
  ASSERT_EQ(data.size(), 32u + 2 * 17u + 9 * 8u);
  EXPECT_EQ(data.substr(0, 8), "MRCOB001");
  auto le = [&](size_t off, unsigned count) {
    uint64_t n = 0;
    for (unsigned i = 0; i < count; ++i)
      n |= uint64_t(static_cast<unsigned char>(data[off+i])) << (8*i);
    return n;
  };
  EXPECT_EQ(le(8, 4), 1u);
  EXPECT_EQ(le(12, 4), 0x01020304u);
  EXPECT_EQ(le(16, 8), 2u);
  EXPECT_EQ(le(24, 8), 3u);
  for (size_t i = 0; i < 2; ++i) {
    size_t pos = 32 + 17*i;
    EXPECT_EQ(le(pos, 8), 1u);
    EXPECT_EQ(le(pos+8, 8), 0u);
    EXPECT_EQ(data[pos+16], i ? 'y' : 'x');
  }
  const double values[] = {0,1,1, 1,4,16, 2,7,49};
  for (size_t i = 0; i < 9; ++i) {
    uint64_t expected;
    std::memcpy(&expected, &values[i], 8);
    EXPECT_EQ(le(66+8*i, 8), expected);
  }
}

TEST_F(SimulationOutputTest, BinaryDisablesFormattingOnlyAndClosesOnFailure) {
  outputTestDriverStatus = 42;
  std::string text;
  ASSERT_EQ(run({"--output-format=bin", "--output-file=two words.bin"}, text), 42);
  EXPECT_TRUE(text.empty());
  EXPECT_EQ(std::filesystem::file_size(directory / "two words.bin"), 138u);
  expectCompletedComputation();
}

TEST_F(SimulationOutputTest, NoOutputDominatesBinary) {
  std::string text;
  ASSERT_EQ(run({"--output-format=bin", "--no-output"}, text), 0);
  expectCompletedComputation();
  EXPECT_EQ(outputTestGetterCalls, 0u);
  EXPECT_TRUE(std::filesystem::is_empty(directory));
}

TEST_F(SimulationOutputTest, RejectAmbiguousOrUnknownOutput) {
  std::string text;
  EXPECT_EXIT(run({"--output-format=typo"}, text),
              testing::ExitedWithCode(EXIT_FAILURE), "output-format");
  EXPECT_EXIT(run({"--output-format=csv", "--output-format=bin"}, text),
              testing::ExitedWithCode(EXIT_FAILURE), "output-format");
  EXPECT_EXIT(run({"--output-format=bin", "--output-file=missing/result"}, text),
              testing::ExitedWithCode(EXIT_FAILURE), "binary output");
}
