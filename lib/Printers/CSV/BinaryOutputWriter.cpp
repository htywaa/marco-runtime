// 中文：二进制表头描述打印域，数据帧按同一顺序写出时间和双精度值。
// English: The binary header describes printable domains. Each frame follows that order for time and binary64 values.

#include "BinaryOutputWriter.h"
#include "marco/Runtime/Simulation/Runtime.h"
#include <algorithm>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>

namespace marco::runtime::printing {
namespace {
static_assert(CHAR_BIT == 8 && sizeof(double) == 8 &&
              std::numeric_limits<double>::is_iec559);

[[noreturn]] void fail(const char *reason) {
  std::cerr << "binary output: " << reason << '\n';
  std::exit(EXIT_FAILURE);
}

// As in the CSV header, array rank with no printable boxes emits no columns.
// 中文：描述变量及半开盒，避免逐坐标重复写名字。标量没有盒。
bool visible(const Simulation &s, int64_t var) {
  return s.printableVariables[var] &&
         (!s.variablesRanks[var] || !s.variablesPrintableIndices[var].empty());
}
} // namespace

BinaryOutputWriter::BinaryOutputWriter(const std::string &path,
                                       const Simulation &simulation)
    : stream(path, std::ios::out | std::ios::binary | std::ios::trunc) {
  if (!stream)
    fail("cannot open result file");
  header(simulation);
  if (!stream)
    fail("cannot write metadata");
  constexpr size_t capacity = 4 * 1024 * 1024 / sizeof(double);
  frames.resize(width * std::max<size_t>(1, capacity / width));
}

void BinaryOutputWriter::writeLE(uint64_t value, unsigned bytes) {
  char data[8];
  for (unsigned i = 0; i < bytes; ++i) {
    data[i] = static_cast<char>(value & 255);
    value >>= 8;
  }
  stream.write(data, bytes);
}

void BinaryOutputWriter::header(const Simulation &s) {
  // First count from the same immutable boxes. Reject overflow *before*
  // allocating the gather buffer. Width includes time.
  constexpr size_t limit = std::numeric_limits<std::streamsize>::max() / 8;
  uint64_t variables = 0;
  width = 1;
  for (int64_t v : s.variablesPrintOrder) {
    if (!visible(s, v))
      continue;
    ++variables;
    const auto &boxes = s.variablesPrintableIndices[v];
    const auto rank = s.variablesRanks[v];
    if (rank < 0 || rank > UINT32_MAX || boxes.size() > UINT32_MAX)
      fail("unrepresentable rank or range count");
    if (!rank) {
      if (width == limit)
        fail("frame too large");
      ++width;
      continue;
    }
    for (const auto &box : boxes) {
      if (box.size() != static_cast<size_t>(rank))
        fail("inconsistent rank");
      size_t count = 1;
      for (const auto &axis : box) {
        if (axis.begin < 0 || axis.end < axis.begin)
          fail("invalid printable box");
        size_t extent = axis.end - axis.begin;
        if (extent && count > (limit - width) / extent)
          fail("frame too large");
        count *= extent;
      }
      width += count;
    }
  }
  stream.write("MRCOB001", 8);
  writeLE(1, 4);
  writeLE(0x01020304, 4);
  writeLE(variables, 8);
  writeLE(width, 8);
  for (int64_t v : s.variablesPrintOrder) {
    if (!visible(s, v))
      continue;
    // 中文：导数列以原变量名与阶数编码，追溯时逐级核对来源索引。
    // English: Encode a derivative by base name and order, checking each source index along the chain.
    const int64_t order = s.derOrders[v];
    if (order < 0 || static_cast<uint64_t>(order) > UINT32_MAX ||
        static_cast<uint64_t>(order) > s.derivativesMap.size())
      fail("invalid derivative order");
    int64_t base = v;
    for (int64_t i = 0; i < order; ++i) {
      base = s.derivativesMap[base];
      if (base < 0 || static_cast<size_t>(base) >= s.variablesNames.size())
        fail("invalid derivative source");
    }
    const char *name = s.variablesNames[base];
    size_t length = std::strlen(name);
    if (length > UINT32_MAX)
      fail("variable name too long");
    const auto rank = s.variablesRanks[v];
    const auto &boxes = s.variablesPrintableIndices[v];
    writeLE(length, 4);
    writeLE(rank, 4);
    writeLE(order, 4);
    writeLE(rank ? boxes.size() : 0, 4);
    stream.write(name, length);
    if (rank)
      for (const auto &box : boxes)
        for (const auto &axis : box) {
          writeLE(axis.begin, 8);
          writeLE(axis.end, 8);
        }
  }
}

void BinaryOutputWriter::endRow(const double *end) {
  if (end != beginRow() + width)
    fail("unexpected number of values");
  used += width;
  if (used == frames.size())
    drain();
}

void BinaryOutputWriter::drain() {
  if (!used)
    return;
  auto *bytes = reinterpret_cast<char *>(frames.data());
  const uint16_t marker = 1;
  if (*reinterpret_cast<const unsigned char *>(&marker) == 0)
    for (size_t i = 0; i < used * 8; i += 8)
      std::reverse(bytes + i, bytes + i + 8);
  stream.write(bytes, static_cast<std::streamsize>(used * 8));
  if (!stream)
    fail("short write");
  used = 0;
}

void BinaryOutputWriter::finish() {
  drain();
  stream.close();
  if (!stream)
    fail("flush or close failed");
}
} // namespace marco::runtime::printing
