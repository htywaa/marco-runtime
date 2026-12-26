// 中文：两种格式从同一可打印域取值，格式化和落盘不改变模型的采样次序。
// English: Both formats sample the same printable domains. Encoding and flushing preserve model order.

#include "marco/Runtime/Printers/CSV/Printer.h"
#include "BinaryOutputWriter.h"
#include "marco/Runtime/Printers/CSV/CLI.h"
#include "marco/Runtime/Printers/CSV/Options.h"
#include "marco/Runtime/Printers/CSV/Profiler.h"
#include "marco/Runtime/Simulation/Profiler.h"
#include "marco/Runtime/Simulation/Runtime.h"
#include <algorithm>
#include <cassert>
#include <cfenv>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <ostream>

using namespace ::marco::runtime;
using namespace ::marco::runtime::printing;

static void configureCSVStream(std::ostream &os) {
  auto &options = printOptions();
  os.precision(options.precision);

  if (options.scientificNotation) {
    os << std::scientific;
  } else {
    os << std::fixed;
  }
}

static void printDerWrapOpening(std::ostream &os, int64_t order) {
  for (int64_t i = 0; i < order; ++i) {
    PRINT_PROFILER_STRING_START
    os << "der(";
    PRINT_PROFILER_STRING_STOP
  }
}

static void printDerWrapClosing(std::ostream &os, int64_t order) {
  for (int64_t i = 0; i < order; ++i) {
    PRINT_PROFILER_STRING_START
    os << ')';
    PRINT_PROFILER_STRING_STOP
  }
}

static void printName(std::ostream &os, char *name, int64_t rank,
                      const int64_t *indices) {
  PRINT_PROFILER_STRING_START
  os << name;
  PRINT_PROFILER_STRING_STOP

  if (rank != 0) {
    assert(indices != nullptr);
    os << '[';

    for (int64_t dim = 0; dim < rank; ++dim) {
      if (dim != 0) {
        PRINT_PROFILER_STRING_START
        os << ',';
        PRINT_PROFILER_STRING_STOP
      }

      // 中文：数组下标只在输出名称时转为 Modelica 的一基编号。
      // Modelica arrays are 1-based, so increment the printed index by one.
      int64_t index = indices[dim] + 1;

      PRINT_PROFILER_INT_START
      os << index;
      PRINT_PROFILER_INT_STOP
    }

    os << ']';
  }
}

// 中文：表头和样本按相同行主序访问半开盒，每趟共用一个游标。
// The header and samples must visit the identical half-open boxes in
// row-major order. One cursor per pass, not three owning iterators per box.
template <class Emit>
static void visitRange(const MultidimensionalRange &range,
                       std::vector<int64_t> &indices, Emit emit) {
  if (range.empty()) return;
  indices.resize(range.size());
  for (size_t i = 0; i < range.size(); ++i) {
    if (range[i].begin >= range[i].end) return;
    indices[i] = range[i].begin;
  }
  for (;;) {
    emit(indices.data());
    for (size_t i = range.size(); i-- != 0;) {
      if (++indices[i] < range[i].end) break;
      if (i == 0) return;
      indices[i] = range[i].begin;
    }
  }
}

static void printHeader(std::ostream &os, const Simulation &simulation) {
  std::vector<int64_t> indices;
  PRINT_PROFILER_STRING_START
  os << '"' << "time" << '"';
  PRINT_PROFILER_STRING_STOP

  for (int64_t var : simulation.variablesPrintOrder) {
    if (!simulation.printableVariables[var]) {
      // The variable must not be printed.
      continue;
    }

    int64_t rank = simulation.variablesRanks[var];

    if (rank != 0 && simulation.variablesPrintableIndices[var].empty()) {
      // 中文：空的可打印域不产生输出列。
      // The array variable has no printable indices.
      continue;
    }

    int64_t derOrder = simulation.derOrders[var];
    int64_t baseVar = var;

    for (int64_t i = 0; i < derOrder; ++i) {
      baseVar = simulation.derivativesMap[baseVar];
    }

    assert(baseVar != -1);
    char *name = simulation.variablesNames[baseVar];

    if (rank == 0) {
      // Print only the variable name.
      PRINT_PROFILER_STRING_START
      os << ',' << '"';
      PRINT_PROFILER_STRING_STOP

      printDerWrapOpening(os, derOrder);
      printName(os, name, 0, nullptr);
      printDerWrapClosing(os, derOrder);

      PRINT_PROFILER_STRING_START
      os << '"';
      PRINT_PROFILER_STRING_STOP
    } else {
      // Print the name of the array and the indices, for each possible
      // combination of printable indices.

      for (const auto &range : simulation.variablesPrintableIndices[var]) {
        visitRange(range, indices, [&](int64_t *index) {
          PRINT_PROFILER_STRING_START
          os << ',' << '"';
          PRINT_PROFILER_STRING_STOP

          printDerWrapOpening(os, derOrder);
          printName(os, name, rank, index);
          printDerWrapClosing(os, derOrder);

          PRINT_PROFILER_STRING_START
          os << '"';
          PRINT_PROFILER_STRING_STOP
        });
      }
    }
  }

  PRINT_PROFILER_STRING_START
  os << std::endl;
  PRINT_PROFILER_STRING_STOP
}

static void printValueLine(std::ostream &os, const double *values,
                           uint64_t count) {
  configureCSVStream(os);

  for (uint64_t i = 0; i < count; ++i) {
    PRINT_PROFILER_FLOAT_START
    os << values[i];
    PRINT_PROFILER_FLOAT_STOP

    if (i + 1 != count) {
      PRINT_PROFILER_STRING_START
      os << ',';
      PRINT_PROFILER_STRING_STOP
    }
  }

  PRINT_PROFILER_STRING_START
  os << std::endl;
  PRINT_PROFILER_STRING_STOP
}

namespace marco::runtime::printing {
CSVPrinter::CSVPrinter(Simulation *simulation) : Printer(simulation) {}
CSVPrinter::~CSVPrinter() = default;

#ifdef CLI_ENABLE
std::unique_ptr<cli::Category> CSVPrinter::getCLIOptions() {
  return std::make_unique<CommandLineOptions>(binarySelected);
}
#endif // CLI_ENABLE

void CSVPrinter::simulationBegin() {
  if (printOptions().noOutput) {
    return;
  }
  if (binarySelected) {
    SIMULATION_PROFILER_PRINTING_START
    const auto &file = printOptions().resultFile;
    const Simulation &s = *getSimulation();
    for (int64_t rank : s.variablesRanks)
      if (rank > 0)
        cursor.reserve(static_cast<size_t>(rank));
    binary = std::make_unique<BinaryOutputWriter>(
        file.empty() ? std::string(getModelName()) + "_res.bin" : file, s);
    SIMULATION_PROFILER_PRINTING_STOP
    return;
  }
  openResultFile();

  SIMULATION_PROFILER_PRINTING_START
  if (mirrorCSVToStdout()) ::printHeader(std::cout, *getSimulation());

  if (resultFile.is_open()) {
    ::printHeader(resultFile, *getSimulation());
  }

  SIMULATION_PROFILER_PRINTING_STOP
}

void CSVPrinter::printValues() {
  if (printOptions().noOutput) {
    return;
  }
  // One getter walk for either representation. No intermediate text for bin.
  // 中文：两种输出共用一次采样，原先的列序和状态读取不变。
  auto *dest = binary ? binary->beginRow() : getBuffer().getActiveBuffer();
  *dest++ = getTime();
  const auto &simulation = *getSimulation();
  for (int64_t var : simulation.variablesPrintOrder) {
    if (!simulation.printableVariables[var]) continue;
    if (!simulation.variablesRanks[var]) {
      *dest++ = getVariableValue(var, nullptr);
      continue;
    }
    for (const auto &range : simulation.variablesPrintableIndices[var]) {
      visitRange(range, cursor, [&](int64_t *index) {
        *dest++ = getVariableValue(var, index);
      });
    }
  }

  if (binary) {
    SIMULATION_PROFILER_PRINTING_START
    binary->endRow(dest);
    SIMULATION_PROFILER_PRINTING_STOP
    return;
  }
  getBuffer().endLine();
  drainRows();
}

void CSVPrinter::simulationEnd() {
  if (printOptions().noOutput) {
    return;
  }
  if (binary) {
    SIMULATION_PROFILER_PRINTING_START
    binary->finish();
    SIMULATION_PROFILER_PRINTING_STOP
    return;
  }
  // 中文：先排空数值缓冲再提交已格式化的行，避免丢失不足整块的尾部。
  // English: Flush pending values before draining formatted rows so the final partial block is included.
  getBuffer().flush();
  drainRows();

  if (resultFile.is_open()) {
    resultFile.flush();
  }
}

void CSVPrinter::openResultFile() {
  if (resultFile.is_open()) {
    return;
  }

  std::string path = printOptions().resultFile;

  if (path.empty()) {
    // 中文：默认写入 OMC 风格的结果文件，同时保持现有 stdout 输出不变。
    // English: By default, write an OMC-style result file while preserving the
    // existing stdout stream unchanged.
    path = std::string(getModelName()) + "_res.csv";
  }

  resultFile.open(path, std::ios::out | std::ios::trunc);

  if (!resultFile.is_open()) {
    if (!mirrorCSVToStdout()) {
      std::cerr << "unable to open explicit CSV output file '" << path << "'\n";
      std::exit(EXIT_FAILURE);
    }
    std::cerr << "warning: unable to open CSV result file '" << path << "'"
              << std::endl;
  }
}

void CSVPrinter::initialize() {
  buffer = DoubleBuffer(1 + getSimulation()->getNumOfPrintableScalarVariables(),
                        printOptions().bufferSize,
                        [&](const double *values, uint64_t count) {
                          printBufferedValues(values, count);
                        });
}

DoubleBuffer &CSVPrinter::getBuffer() {
  if (!buffer) {
    initialize();
  }

  return *buffer;
}

// 中文：按双缓冲的刷新边界合并格式化写入，单行缓冲也遵循此约定。两个输出端都可接收前，不向回退路径暴露半行数据。
// Honor DoubleBuffer's flush boundaries, including a one-row buffer.
// All rows in one numeric batch may share the same formatted write.
// Fallback sees no bytes of the current row until both sinks can use it.
void CSVPrinter::drainRows() {
  if (!bytesUsed) return;
  if (mirrorCSVToStdout()) std::cout.write(bytes.get(), bytesUsed).flush();
  resultFile.write(bytes.get(), bytesUsed).flush();
  bytesUsed = 0;
}

bool CSVPrinter::appendSharedRow(const double *values, uint64_t count) {
#ifdef MARCO_PROFILING
  if (simulation::getOptions().profiling) return false;
#endif
  const auto compatible = [](const std::ostream &s) {
    constexpr auto special = std::ios::uppercase | std::ios::showpoint |
                             std::ios::showpos | std::ios::unitbuf;
    return s.good() && s.exceptions() == std::ios::goodbit && !s.tie() &&
           s.width() == 0 && !(s.flags() & special) &&
           s.getloc() == std::locale::classic();
  };
  const auto mode = resultFile.flags() & std::ios::floatfield;
  const auto digits = resultFile.precision();
  if (!compatible(resultFile) ||
      (mirrorCSVToStdout() && (!compatible(std::cout) ||
          (std::cout.flags() & std::ios::floatfield) != mode ||
          std::cout.precision() != digits)) ||
      (mode != std::ios::scientific && mode != std::ios::fixed) ||
      digits < 0 || digits > 32 || std::fegetround() != FE_TONEAREST)
    return false;
  const bool scientific = mode == std::ios::scientific;
  const auto format = scientific ? std::chars_format::scientific : std::chars_format::fixed;
  const size_t fieldLimit = (scientific ? 12 : 314) + size_t(digits);
  const int key = int(digits) + (scientific ? 64 : 0);
  constexpr size_t budget = 1024 * 1024;
  if (!count || count > (budget - 1 - 512 * sizeof(Field)) / fieldLimit)
    return false;
  const size_t row = count * fieldLimit + 1;
  if (encoding != key || row > capacity) {
    drainRows();
    // Bounded per printer. Each entry owns its bytes. A bit comparison
    // preserves signed zero and makes collisions ordinary misses.
    unsigned bits = 9;
    while (bits > 4 && ((size_t(1) << bits) * sizeof(Field) + row > budget ||
                        (size_t(1) << bits) > 2 * count))
      --bits;
    const size_t slots = size_t(1) << bits;
    const size_t cap = std::min(budget - slots * sizeof(Field),
        std::max<size_t>(row, std::min<size_t>(printOptions().bufferSize, 256 * 1024)));
    try {
      auto data = std::unique_ptr<char[]>(new char[cap]);
      auto entries = std::make_unique<Field[]>(slots);
      bytes = std::move(data);
      fields = std::move(entries);
    } catch (const std::bad_alloc &) {
      return false;
    }
    shift = 64 - bits;
    capacity = cap;
    encoding = key;
  }
  if (row > capacity - bytesUsed) drainRows();
  if ((mirrorCSVToStdout() && !std::cout.good()) || !resultFile.good()) return false;
  char *dest = bytes.get() + bytesUsed;
  const auto limit = bytes.get() + capacity;
  for (uint64_t i = 0; i < count; ++i) {
    if (!std::isfinite(values[i])) return false;
    if (i) *dest++ = ',';
    uint64_t bits;
    static_assert(sizeof(bits) == sizeof(double));
    std::memcpy(&bits, values + i, sizeof(bits));
    auto &entry = fields[(bits * UINT64_C(0x9e3779b97f4a7c15)) >> shift];
    if (entry.length && entry.bits == bits) {
      std::memcpy(dest, entry.text, entry.length);
      dest += entry.length;
      continue;
    }
    auto end = std::to_chars(dest, limit, values[i], format, int(digits));
    if (end.ec != std::errc{}) return false;
    const auto length = size_t(end.ptr - dest);
    if (length <= sizeof(entry.text)) {
      entry.bits = bits;
      entry.length = static_cast<uint8_t>(length);
      std::memcpy(entry.text, dest, length);
    }
    dest = end.ptr;
  }
  *dest++ = '\n';
  bytesUsed = size_t(dest - bytes.get());
  return true;
}

void CSVPrinter::printBufferedValues(const double *values, uint64_t count) {
  SIMULATION_PROFILER_PRINTING_START

  bool printed = false;
  if (resultFile.is_open()) {
    if (mirrorCSVToStdout()) configureCSVStream(std::cout);
    configureCSVStream(resultFile);
    printed = appendSharedRow(values, count);
  }
  if (!printed) {
    drainRows();
    if (mirrorCSVToStdout()) ::printValueLine(std::cout, values, count);
    if (resultFile.is_open()) ::printValueLine(resultFile, values, count);
  }

  SIMULATION_PROFILER_PRINTING_STOP
}
} // namespace marco::runtime::printing

namespace marco::runtime {
std::unique_ptr<Printer> getPrinter(Simulation *simulation) {
  return std::make_unique<printing::CSVPrinter>(simulation);
}
} // namespace marco::runtime
