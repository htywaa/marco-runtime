// 中文：写出器持有可复用的帧缓冲，调用方仅在当前行构造期间借用写指针。
// English: The writer owns reusable frame storage. Callers borrow a cursor only while assembling the current row.

#ifndef MARCO_RUNTIME_PRINTING_BINARYOUTPUTWRITER_H
#define MARCO_RUNTIME_PRINTING_BINARYOUTPUTWRITER_H

#include <cstdint>
#include <fstream>
#include <vector>

namespace marco::runtime {
class Simulation;
namespace printing {
/// Owned by the active printer. The solver never sees this buffer.
/// 只接收既有采样顺序的时间和值，不参与步进或事件处置。
class BinaryOutputWriter {
public:
  BinaryOutputWriter(const std::string &path, const Simulation &simulation);
  double *beginRow() { return frames.data() + used; }
  void endRow(const double *end);
  void finish();

private:
  void header(const Simulation &simulation);
  void writeLE(uint64_t value, unsigned bytes);
  void drain();

  std::ofstream stream;
  std::vector<double> frames;
  size_t width = 0;
  size_t used = 0;
};
} // namespace printing
} // namespace marco::runtime

#endif
