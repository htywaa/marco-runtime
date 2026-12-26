// 中文：按原始稀疏模式整体求解私有闭包，并为原有分层健康检查保留独立的反馈装配。
// English: Solve the private closure on its original sparse pattern while retaining feedback assembly for the existing hierarchical health checks.
#include "MonolithicClosure.h"
#ifdef SUNDIALS_ENABLE
#include "ReconstructedNonlinearBlocks.h"
#include <cfenv>
#include <cstring>
#include <iostream>
#include <numeric>

namespace marco::runtime::sundials::kinsol {
MonolithicClosure::~MonolithicClosure() {
  if (observing)
    std::cerr << "[ida-c2-local] n=" << order() << " nnz=" << slots.size()
              << " feedback=" << group.size() << " colors=" << width
              << " composes=" << compositions << " columns=" << columns
              << " block_solves=" << backsolves << " fallback=" << declined
              << " factors=" << factors << " reuses=" << reuses
              << " solves=" << solves << " refused=" << failures
              << " block_reuse=" << sameBlock
              << " composed_reuse=" << sameComposition
              << " feedback_reuse=" << sameFeedback << " refined=" << refine
              << " fill="
              << (numeric ? numeric->lnz + numeric->unz + numeric->nzoff : 0)
              << '\n';
}

bool MonolithicClosure::attach(Core &s, bool force, bool observe,
                               const Core::Charge &charge) {
  if (!s.implicit || !s.feedback || !charge)
    return false;
  auto &h = *s.implicit;
  if (h.local)
    return true;
  const uint64_t n = s.layout.size, m = s.layout.feedbackColumns.size(),
                 nz = s.layout.columnIndices.size(),
                 f = s.feedbackPatternColumns.size();
  // Proven diagonal layers permit simultaneous right hand sides. Do not
  // estimate sparsity from numeric values, or incur dense fill on wide layouts.
  // 中文：限于已证对角子层。按原稀疏模式筛选，不能用当前矩阵的数值零。
  if (!m || (!force && m < 128) || n > 131072 || nz > 16 * n || f > 32 * m ||
      h.blocks.empty() || h.blocks.size() > 8 ||
      std::any_of(h.blocks.begin(), h.blocks.end(),
                  [](auto &b) { return !b.independent; }))
    return false;
  // 中文：预扣格式转换、临时向量、转置关联及每个消费者的染色掩码，KLU 自行管理内部填充。
  // CSR->CSC, scratch vectors, incidence transpose and a 32-bit colour mask
  // per consumer. Bounds follow the caps above; KLU owns its internal fill.
  if (!charge(32 * n + 12 * nz + 12 * f + 16 * m, sizeof(MonolithicClosure) +
                                                      (n + 1) * 128 + nz * 48 +
                                                      (m + 1) * 32 + f * 24))
    return false;
  auto l = std::unique_ptr<MonolithicClosure>(new MonolithicClosure(s));
  if (!l->defaults() || !l->prepare())
    return false;
  l->observing = observe;
  h.local = std::move(l);
  return true;
}

// 中文：新试探必须重新验证代次和舍入模式，并撤销上次装配和分解的有效状态。
// English: Check the epoch and rounding mode for each new trial and revoke prior assembly and factorization validity.
void MonolithicClosure::select(Core &s, bool use, const Core::Trial &trial) {
  if (!s.implicit || !s.implicit->local)
    return;
  auto &l = *s.implicit->local;
  l.active =
      use && trial.epoch == s.layout.epoch && std::fegetround() == FE_TONEAREST;
  l.request = trial;
  l.factored = false;
  l.refreshed = 0;
  l.composed = l.prepared = false;
}

bool MonolithicClosure::prepare() {
  const auto &l = owner.layout;
  const auto n = l.size, nz = l.columnIndices.size();
  if (!color())
    return false;
  starts.resize(n + 1);
  for (auto c : l.columnIndices)
    ++starts[c + 1];
  std::partial_sum(starts.begin(), starts.end(), starts.begin());
  auto cursor = starts;
  row.resize(nz);
  slots.resize(nz);
  for (size_t r = 0; r < n; ++r)
    for (auto k = l.rowPointers[r]; k < l.rowPointers[r + 1]; ++k) {
      auto z = cursor[l.columnIndices[k]]++;
      row[z] = r;
      slots[k] = z;
    }
  matrix.resize(nz);
  scaled.resize(nz);
  rowscale.resize(n);
  colscale.resize(n);
  solution.resize(n);
  update.resize(n);
  residual.resize(n);
  scale.resize(n);
  size_t peak = 0;
  for (auto &b : owner.implicit->blocks)
    peak = std::max(peak, b.matrix.size());
  previous.resize(peak);
  lastScaled.resize(owner.feedbackPatternColumns.size());
  lastJacobian.resize(nz);
  lastFeedback.resize(owner.feedbackPatternColumns.size());
  return true;
}

// The existing support producer already tracked every direct and indirect
// path. Columns co-seeded here must not reach a common feedback row. No
// speculative cancellation and no second reachability graph.
// 中文：只依赖已证可达上界。在同一反馈行可能相遇的两列禁止同色。
bool MonolithicClosure::color() {
  const size_t m = owner.layout.feedbackColumns.size();
  const auto &p = owner.feedbackPatternRows, &j = owner.feedbackPatternColumns;
  std::vector<uint32_t> start(m + 1), seen(m), rows(j.size());
  for (auto c : j)
    ++start[c + 1];
  std::partial_sum(start.begin(), start.end(), start.begin());
  auto cursor = start;
  for (uint32_t r = 0; r < m; ++r)
    for (auto k = p[r]; k < p[r + 1]; ++k)
      rows[cursor[j[k]]++] = r;
  group.resize(m);
  for (size_t c = 0; c < m; ++c) {
    uint32_t mask = 0;
    for (auto k = start[c]; k < start[c + 1]; ++k)
      mask |= seen[rows[k]];
    if (mask == UINT32_MAX)
      return false;
    auto slot = static_cast<uint8_t>(__builtin_ctz(~mask));
    group[c] = slot;
    width = std::max(width, size_t(slot) + 1);
    for (auto k = start[c]; k < start[c + 1]; ++k)
      seen[rows[k]] |= uint32_t(1) << slot;
  }
  for (uint32_t r = 0; r < m; ++r) {
    uint32_t check = 0;
    for (auto k = p[r]; k < p[r + 1]; ++k) {
      auto bit = uint32_t(1) << group[j[k]];
      if (check & bit)
        return false;
      check |= bit;
    }
  }
  return true;
}

bool MonolithicClosure::sweep() {
  const auto &l = owner.layout;
  const auto &p = owner.feedbackPatternRows, &j = owner.feedbackPatternColumns;
  auto &x = owner.reconstructionJacobian;
  auto &h = *owner.implicit;
  for (size_t batch = 0; batch < width; ++batch) {
    std::fill(x.begin(), x.end(), 0.);
    for (size_t c = 0; c < group.size(); ++c)
      if (group[c] == batch)
        x[l.feedbackColumns[c]] = 1.;
    if (!h.propagate(x.data(), h.allDefinitions))
      return false;
    for (auto &b : h.blocks) {
      ++backsolves;
      if (!h.solveBlockDirection(b) ||
          !h.propagate(x.data(), b.affectedDefinitions))
        return false;
    }
    for (size_t r = 0; r < group.size(); ++r)
      for (auto k = p[r]; k < p[r + 1]; ++k)
        if (group[j[k]] == batch && !owner.storeFeedbackRow(r, k))
          return false;
  }
  return true;
}

bool MonolithicClosure::composeForHealth() {
  // All block matrices and the full original J have already been refreshed.
  // Only carry the sparse map, never its condition estimate or acceptance.
  // 中文：已在同代次重新求出全部子层和完整 J，只运输数学矩阵，健康仍重验。
  if (composed && !std::memcmp(owner.jacobian.data(), lastJacobian.data(),
                               lastJacobian.size() * sizeof(double))) {
    std::copy(lastFeedback.begin(), lastFeedback.end(),
              owner.rawFeedbackJacobian.begin());
    ++sameComposition;
    return true;
  }
  composed = false;
  if (sweep()) {
    std::copy(owner.jacobian.begin(), owner.jacobian.end(),
              lastJacobian.begin());
    std::copy(owner.rawFeedbackJacobian.begin(),
              owner.rawFeedbackJacobian.end(), lastFeedback.begin());
    composed = true;
    ++compositions;
    columns += group.size();
    return true;
  }
  ++declined;
  active = false;
  return false;
}

// For a second inspection of the same bound input, re-evaluate the block's
// actual F/J. If its freshly produced diagonal has exactly the same bits, the
// solver still owns the factors of *that* matrix. Scaling and health are
// checked anew in the caller. A failed refresh never resurrects old factors.
// 中文：重复检查仍计算当前原算子。只有同一试探且对角逐位相同时省一次 setup。
MonolithicClosure::Status MonolithicClosure::factorBlock(size_t i) {
  auto &b = owner.implicit->blocks[i];
  auto &s = *b.solver;
  uint32_t bit = uint32_t(1) << i;
  bool compare = (refreshed & bit) && s.explicitFactorizationValid;
  refreshed &= ~bit;
  if (compare)
    std::copy(b.matrix.begin(), b.matrix.end(), previous.begin());
  auto result = s.evaluateJacobianImpl(owner.trial.time, nullptr);
  if (result != Status::Success)
    return result;
  if (compare && !std::memcmp(b.matrix.data(), previous.data(),
                              b.matrix.size() * sizeof(double))) {
    ++sameBlock;
    s.explicitFactorizationValid = true;
  } else {
    composed = false;
    result = s.setupEvaluated();
    if (result != Status::Success)
      return result;
  }
  refreshed |= bit;
  return result;
}

// The feedback solver publishes its scaled values in immutable layout order.
// Preserve the existing factor only after reevaluating *both* callbacks and
// comparing the exact scaled coefficients. Any observed failure revokes it.
// 中文：比较实际传给 KLU 的缩放值，结构来自同一个反馈布局，失败即作废。
bool MonolithicClosure::factorFeedback() {
  auto &s = *owner.feedback;
  const bool compare = prepared && s.explicitFactorizationValid;
  prepared = false;
  const size_t n = lastFeedback.size();
  if (compare)
    std::copy_n(SUNSparseMatrix_Data(s.sparseMatrix), n, lastScaled.begin());
  if (s.evaluateJacobianImpl(owner.trial.time, nullptr) != Status::Success)
    return false;
  if (compare &&
      !std::memcmp(lastScaled.data(), SUNSparseMatrix_Data(s.sparseMatrix),
                   n * sizeof(double))) {
    ++sameFeedback;
    s.explicitFactorizationValid = true;
  } else if (s.setupEvaluated() != Status::Success)
    return false;
  prepared = enabled();
  return true;
}

bool MonolithicClosure::assemble() {
  bool same = factored;
  for (size_t k = 0; k < slots.size(); ++k) {
    auto &dest = matrix[slots[k]];
    auto &value = owner.jacobian[k];
    same = same && !std::memcmp(&dest, &value, sizeof(double));
    dest = value;
  }
  if (same) {
    ++reuses;
    return true;
  }
  ++factors;
  return factored = factor();
}

bool MonolithicClosure::solve(const Vector &rhs, Vector &response,
                              const Core::LinearAcceptance &accept) {
  if (!enabled() || !owner.recoveredOnly || std::fegetround() != FE_TONEAREST)
    return false;
  const auto prior = refine;
  auto verified = [&](const Vector &candidate, unsigned pass) {
    bool accurate = false;
    return pass &&
           owner.evaluateLinearDefect(rhs, candidate, accurate,
                                      owner.responseDefect) &&
           accurate && (!accept || accept(candidate));
  };
  if (!assemble() || !correct(rhs.data(), order(), verified)) {
    ++failures;
    factored = false;
    active = false;
    return false;
  }
  owner.lastLinearCorrections = refine - prior;
  std::copy(solution.begin(), solution.end(), response.begin());
  ++solves;
  return true;
}
} // namespace marco::runtime::sundials::kinsol
#endif
