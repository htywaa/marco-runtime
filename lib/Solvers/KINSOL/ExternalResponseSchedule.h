#ifndef MARCO_RUNTIME_KINSOL_EXTERNALRESPONSESCHEDULE_H
#define MARCO_RUNTIME_KINSOL_EXTERNALRESPONSESCHEDULE_H

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

namespace marco::runtime::sundials::kinsol {

// A structural view of one already ordered elimination. A bit represents one
// exterior coordinate, independent of its current numerical value or seed.
// 数值不参与调度。两次回代分别从原右端、原右端加反馈解传播。
struct ExternalResponseSchedule {
  using Indices = std::vector<uint64_t>;
  struct Programs {
    Indices offsets, operations;
  };
  Programs forward, backward;
  // 中文：借用调用方的列目录和行号，只有所属代次和布局不变时才可重用。
  // English: Borrow the caller's column directory and row indices. Reuse requires the same epoch and layout.
  const Indices *sourceOffsets = nullptr;
  const Indices *sourceRows = nullptr;
  uint64_t epoch = 0;

  template<class Layout, class Blocks, class Reserve>
  static std::unique_ptr<ExternalResponseSchedule> build(
      const Layout &layout, const Blocks &blocks, const Indices &offsets,
      const Indices &rows, const Reserve &reserve) {
    if (offsets.size() < 2 || offsets.front() != 0 || offsets.back() != rows.size() ||
        !std::is_sorted(offsets.begin(), offsets.end())) return {};
    const size_t count = offsets.size() - 1, n = layout.size;
    using Wide = __uint128_t;
    Wide reads = layout.columnIndices.size(), ops = layout.definitions.size();
    for (const auto &block : blocks) {
      ops += 1 + block.affectedDefinitions.size();
      for (auto row : block.layout.rows)
        reads += layout.rowPointers[row + 1] - layout.rowPointers[row];
      for (auto def : block.affectedDefinitions) {
        const auto row = layout.definitions[def].row;
        reads += layout.rowPointers[row + 1] - layout.rowPointers[row];
      }
    }
    auto pay = [&](Wide work, Wide bytes) {
      return work <= UINT64_MAX && bytes <= UINT64_MAX &&
             reserve(static_cast<uint64_t>(work), static_cast<uint64_t>(bytes));
    };
    const Wide words = 1 + (count - 1) / 64;
    const Wide visits = words * (reads + ops + 3 * Wide(n)) + rows.size() + count;
    if (!pay(4 * visits, sizeof(ExternalResponseSchedule) +
             sizeof(uint64_t) * (2 * Wide(n) + 6 * Wide(offsets.size())))) return {};
    if (std::any_of(rows.begin(), rows.end(), [n](auto r) { return r >= n; })) return {};
    auto plan = std::make_unique<ExternalResponseSchedule>();
    plan->sourceOffsets = &offsets;
    plan->sourceRows = &rows;
    plan->epoch = layout.epoch;
    Indices input(n), state(n);
    plan->forward.offsets.resize(count + 1);
    plan->backward.offsets.resize(count + 1);
    auto visit = [&](auto emit) {
      for (size_t first = 0; first < count; first += 64) {
        std::fill(input.begin(), input.end(), 0);
        for (size_t j = first; j < std::min(count, first + 64); ++j)
          for (auto k = offsets[j]; k < offsets[j + 1]; ++k)
            input[rows[k]] |= uint64_t{1} << (j - first);
        uint64_t feedbackInputs = 0;
        for (unsigned back = 0; back < 2; ++back) {
          std::fill(state.begin(), state.end(), 0);
          if (back)
            for (auto col : layout.feedbackColumns) state[col] = feedbackInputs;
          auto rowMask = [&](size_t row) {
            auto mask = input[row];
            for (auto p = layout.rowPointers[row]; p < layout.rowPointers[row + 1]; ++p)
              mask |= state[layout.columnIndices[p]];
            return mask;
          };
          auto definition = [&](uint64_t id) {
            const auto &d = layout.definitions[id];
            // 中文：重算时保留旧主元位至多增加候选工作量。
            // Including the old pivot bit is conservative on a recomputation.
            auto mask = rowMask(d.row);
            state[d.column] = mask;
            emit(back, first, mask, id);
          };
          for (size_t i = 0; i < layout.definitions.size(); ++i) definition(i);
          for (size_t i = 0; i < blocks.size(); ++i) {
            const auto &b = blocks[i];
            uint64_t mask = 0;
            for (auto row : b.layout.rows) mask |= rowMask(row);
            for (auto col : b.layout.columns) state[col] = mask;
            emit(back, first, mask, layout.definitions.size() + i);
            for (auto def : b.affectedDefinitions) definition(def);
          }
          if (!back)
            for (auto row : layout.feedbackRows) feedbackInputs |= rowMask(row);
        }
      }
    };
    // 中文：遍历各组置位项或分配对应槽位之前先计费。
    // Pay for each group of set bits before traversing it or allocating its slots.
    Wide entries = 0;
    visit([&](unsigned, size_t, uint64_t bits, uint64_t) {
      entries += __builtin_popcountll(bits);
    });
    if (!pay(2 * entries + 2 * visits, entries * sizeof(uint64_t))) return {};
    auto each = [](size_t first, uint64_t bits, auto action) {
      while (bits) {
        action(first + __builtin_ctzll(bits));
        bits &= bits - 1;
      }
    };
    visit([&](unsigned back, size_t first, uint64_t bits, uint64_t) {
      auto &dir = back ? plan->backward : plan->forward;
      each(first, bits, [&](size_t j) { ++dir.offsets[j + 1]; });
    });
    auto finish = [](Programs &dir) {
      for (size_t j = 1; j < dir.offsets.size(); ++j) dir.offsets[j] += dir.offsets[j - 1];
      dir.operations.resize(dir.offsets.back());
      return dir.offsets;
    };
    auto f = finish(plan->forward), b = finish(plan->backward);
    visit([&](unsigned back, size_t first, uint64_t bits, uint64_t op) {
      auto &dir = back ? plan->backward : plan->forward;
      auto &cursor = back ? b : f;
      each(first, bits, [&](size_t j) { dir.operations[cursor[j]++] = op; });
    });
    return plan;
  }
};
} // namespace marco::runtime::sundials::kinsol
#endif
