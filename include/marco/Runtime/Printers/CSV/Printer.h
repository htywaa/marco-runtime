// 中文：同一打印器管理文本缓冲或二进制写出器，两个后端共用列序。
// English: The printer manages either text buffers or a binary writer with the same column ordering.

#ifndef MARCO_RUNTIME_PRINTING_PRINTERS_CSV_H
#define MARCO_RUNTIME_PRINTING_PRINTERS_CSV_H

#include "marco/Runtime/Printers/DoubleBuffer.h"
#include "marco/Runtime/Printers/Printer.h"
#include <fstream>
#include <memory>
#include <optional>

namespace marco::runtime::printing {
class BinaryOutputWriter;
class CSVPrinter : public Printer {
public:
  CSVPrinter(Simulation *simulation);
  ~CSVPrinter() override;

#ifdef CLI_ENABLE
  std::unique_ptr<cli::Category> getCLIOptions() override;
#endif // CLI_ENABLE

  void simulationBegin() override;

  void printValues() override;

  void simulationEnd() override;

private:
  void initialize();

  void openResultFile();

  DoubleBuffer &getBuffer();

  void printBufferedValues(const double *values, uint64_t count);

private:
  // 中文：结果输出按需创建缓冲；关闭输出不分配它，但仿真、代数量更新和失败传播照常执行。
  // English: Result output creates its buffer on demand; disabling output skips allocation
  // while preserving simulation, algebraic updates and failure propagation.
  std::optional<DoubleBuffer> buffer{std::nullopt};
  std::vector<int64_t> cursor;
  std::ofstream resultFile;
  bool binarySelected = false;
  std::unique_ptr<BinaryOutputWriter> binary;

  // Only the shared formatting path uses this storage. Neither the
  // model ABI nor the simulation's numeric output buffer changes.
  struct Field {
    uint64_t bits;
    uint8_t length;
    char text[31];
  };
  std::unique_ptr<Field[]> fields;
  std::unique_ptr<char[]> bytes;
  size_t capacity = 0, bytesUsed = 0;
  unsigned shift = 0;
  int encoding = -1;
  bool appendSharedRow(const double *values, uint64_t count);
  void drainRows();
};
} // namespace marco::runtime::printing

#endif // MARCO_RUNTIME_PRINTING_PRINTERS_CSV_H
