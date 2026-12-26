#pragma once
#include "marco/Runtime/Solvers/IDA/StructuredKernelABI.h"

// Private layout of one runtime template, never stored in a model. The
// descriptor carries a box plus device slices only, no host object address.
// 单个运行库模板的私有工作区。所有可变状态均归本次求解所有。
namespace marco::runtime::sundials::ida::resident {
constexpr int lanes=128;
constexpr int iterations=22;
// Keep cooperative work within two waves. The barrier count is local to
// one solve. Reserve the high bit exclusively for a failed synchronization.
// 中文：每次最多两轮驻留分片。最高位仅表示失败，计数不可越界。
constexpr unsigned expired=1u<<31;
constexpr int cooperativeGrid(int blocks,int active,int units) {
  const int64_t cap=int64_t(active)*units;
  if(blocks<=0 || active<=0 || units<=0 || blocks>2*cap ||
     uint64_t(blocks)*4*iterations>=expired) return 0;
  return int(blocks<cap?blocks:cap);
}
struct alignas(16) Quad { double s[4]; };
struct Reduction { double rf, ff, maximum; };
// 中文：同一求解的各核共享收敛和故障状态，归约完成之前不能消费偏和。
// English: Kernels in one solve share convergence and failure state. Partial sums cannot be consumed until the reduction completes.
struct Control {
  double time, h, alpha, defect, error;
  uint64_t solves, corrections, accepted;
  int failed, done, branch;
  unsigned arrivals, barrier;
};
struct Scratch {
  int n, width;
  double rtol, atol;
  const int *columns;
  // Stage-major planes keep successive spatial lanes adjacent.
  // 中文：每个阶段按实际空间坐标连续存放，数据仅在本次试探内有效。
  double *inverse, *increment, *residual, *direction, *values, *stages, *difference;
  double *delta, *coarse, *mid;
  Reduction *partials;
  Control *state;
};
struct Collocation {
  // Four shifted Legendre roots, integral of the Lagrange basis up to
  // each root (G) and to one (b). Moments are checked in DeviceFieldTest.
  // 四个移位勒让德根与基函数积分，列顺序与每个空间块中的试探一致。
  double c[4]={0.06943184420297371,0.33000947820757187,0.6699905217924281,0.9305681557970263};
  double b[4]={0.17392742256872692,0.32607257743127305,0.32607257743127305,0.17392742256872692};
  double G[4][4]={
      {0.08696371128436346,-0.026604180084998794,0.012627462689404725,-0.0035551496857956833},
      {0.18811811749986806,0.16303628871563652,-0.027880428602470895,0.006735500594538156},
      {0.16719192197418878,0.35395300603374397,0.16303628871563652,-0.014190694931141144},
      {0.1774825722545226,0.31344511474186837,0.35267675751627187,0.08696371128436346}};
};

// Interpolate a stage increment through the origin and the four coarse
// nodes. Only trial values are predicted. The acceptance norms are unchanged.
// 中文：增量在左端为零。四阶插值仅提供初猜，不继承粗步的收敛标志。
struct HalfStep {
  double w[2][4][4]{};
  constexpr HalfStep() {
    constexpr Collocation form{};
    for (int side=0;side<2;++side)
      for (int i=0;i<4;++i) {
        const double x=(side+form.c[i])*0.5;
        for (int j=0;j<4;++j) {
          double p=x/form.c[j];
          for (int k=0;k<4;++k)
            if(k!=j) p*=(x-form.c[k])/(form.c[j]-form.c[k]);
          w[side][i][j]=p;
        }
      }
  }
};

// Newton backward polynomial of the endpoint sequence, excluding its
// constant term. Order grows from zero after each restart of the grid.
// 中文：只计算相对当前端点的增量。重起输出区间时差分阶数从零开始。
struct Advance {
  double w[4][4]{};
  constexpr Advance() {
    constexpr Collocation form{};
    for (int i=0;i<4;++i) {
      double p=1.;
      for (int j=0;j<4;++j) {
        p*=(form.c[i]+j)/(j+1);
        w[i][j]=p;
      }
    }
  }
};
} // namespace marco::runtime::sundials::ida::resident
