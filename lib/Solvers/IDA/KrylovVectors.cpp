// 中文：保留向量接口与缓冲区所有权，给并行内积和误差范数指定确定的归约次序。
// English: Preserve the vector interface and buffer ownership while imposing deterministic reductions for dot products and error norms.
#include "KrylovVectors.h"

#ifdef SUNDIALS_ENABLE
#include "../SolverTiles.h"
#include <cmath>
#include <cstdlib>
#include <nvector/nvector_serial.h>
#if defined(MARCO_KRYLOV_OPENMP) && SUNDIALS_VERSION_MAJOR >= 6
#include <nvector/nvector_openmp.h>
#endif

namespace marco::runtime::sundials::ida::vectors {
#if defined(MARCO_KRYLOV_OPENMP) && SUNDIALS_VERSION_MAJOR >= 6
namespace {
// SUNDIALS' native OpenMP reductions merge values in worker arrival order.
// Use the same eight contiguous ranges and ordered fold at T1, T4 and T8.
// 中文：分片只看向量长度，固定合并顺序。未改变误差权重或掩码分母。
enum class Op { Dot, Weighted, Masked, Abs };
template <Op mode>
realtype sum(N_Vector x, N_Vector y = nullptr, N_Vector mask = nullptr) {
  constexpr unsigned chunks = tiles::limit;
  const auto n = NV_LENGTH_OMP(x);
  const auto *a = NV_DATA_OMP(x);
  const auto *b = y ? NV_DATA_OMP(y) : nullptr;
  const auto *use = mask ? NV_DATA_OMP(mask) : nullptr;
  std::array<realtype, chunks> partial;
  const int workers = NV_NUM_THREADS_OMP(x);
#pragma omp parallel for num_threads(workers) schedule(static) if (workers > 1)
  for (int k = 0; k < int(chunks); ++k) {
    const sunindextype start = (uint64_t(n) * k) / chunks,
                       end = (uint64_t(n) * (k + 1)) / chunks;
    realtype t = 0;
    for (auto i = start; i < end; ++i) {
      if constexpr (mode == Op::Dot)
        t += a[i] * b[i];
      else if constexpr (mode == Op::Abs)
        t += std::abs(a[i]);
      else {
        if constexpr (mode == Op::Masked)
          if (!(use[i] > 0))
            continue;
        const realtype v = a[i] * b[i];
        t += v * v;
      }
    }
    partial[k] = t;
  }
  realtype total = 0;
  for (auto part : partial)
    total += part;
  return total;
}

void ordered(N_Vector v) {
  auto *o = v->ops;
  o->nvdotprod = o->nvdotprodlocal = [](N_Vector x, N_Vector y) {
    return sum<Op::Dot>(x, y);
  };
  o->nvl1norm = o->nvl1normlocal = [](N_Vector x) { return sum<Op::Abs>(x); };
  o->nvwsqrsumlocal = [](N_Vector x, N_Vector w) {
    return sum<Op::Weighted>(x, w);
  };
  o->nvwsqrsummasklocal = [](N_Vector x, N_Vector w, N_Vector m) {
    return sum<Op::Masked>(x, w, m);
  };
  o->nvwrmsnorm = [](N_Vector x, N_Vector w) {
    return std::sqrt(sum<Op::Weighted>(x, w) / NV_LENGTH_OMP(x));
  };
  o->nvwrmsnormmask = [](N_Vector x, N_Vector w, N_Vector m) {
    return std::sqrt(sum<Op::Masked>(x, w, m) / NV_LENGTH_OMP(x));
  };
  o->nvwl2norm = [](N_Vector x, N_Vector w) {
    return std::sqrt(sum<Op::Weighted>(x, w));
  };
}
} // namespace
bool available() { return true; }

bool bind(std::array<N_Vector *, 4> group, unsigned workers) {
  if (!workers || workers > tiles::limit)
    return false;
  for (unsigned i = 0; i < group.size(); ++i) {
    auto p = group[i];
    if (!p || !*p || N_VGetVectorID(*p) != SUNDIALS_NVEC_SERIAL ||
        !NV_DATA_S((*p)) || !NV_OWN_DATA_S((*p)) || NV_LENGTH_S((*p)) <= 0 ||
        NV_LENGTH_S((*p)) != NV_LENGTH_S((*group[0])))
      return false;
    for (unsigned j = 0; j < i; ++j)
      if (NV_DATA_S((*p)) == NV_DATA_S((*group[j])))
        return false;
  }
  std::array<N_Vector, 4> wrappers{};
  for (unsigned i = 0; i < group.size(); ++i) {
    auto v = *group[i];
    wrappers[i] =
        N_VMake_OpenMP(NV_LENGTH_S(v), NV_DATA_S(v), int(workers), v->sunctx);
    if (!wrappers[i]) {
      for (auto w : wrappers)
        if (w)
          N_VDestroy(w);
      return false;
    }
    ordered(wrappers[i]);
  }
  // Both native vector layouts own a malloc-backed contiguous buffer.
  // No borrowed field in the model changes its address. No partial transfer.
  // 中文：两个原生向量均通过 free 释放连续数据。准备完整后才转移所有权。
  for (unsigned i = 0; i < group.size(); ++i) {
    auto &v = *group[i];
    NV_OWN_DATA_S(v) = SUNFALSE;
    NV_OWN_DATA_OMP(wrappers[i]) = SUNTRUE;
    N_VDestroy(v);
    v = wrappers[i];
  }
  return true;
}
void schedule(unsigned team, unsigned count, void *context,
              void (*invoke)(void *, unsigned)) {
#pragma omp parallel for num_threads(team) schedule(static)
  for (int k = 0; k < int(count); ++k)
    invoke(context, k);
}
#else
bool available() { return false; }
bool bind(std::array<N_Vector *, 4>, unsigned) { return false; }
void schedule(unsigned, unsigned count, void *context,
              void (*invoke)(void *, unsigned)) {
  for (unsigned k = 0; k < count; ++k)
    invoke(context, k);
}
#endif
} // namespace marco::runtime::sundials::ida::vectors
#endif
