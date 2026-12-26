// S4 optional template. Compile with Clang's device-only CUDA frontend.
// 仅在显式配置时编译。阶段向量、牛顿缺陷和 Krylov 方向均不离开设备。
// 中文：每次试探比较整步与两个半步。只有通过误差检验的终点才能推进历史。
// English: Compare a full step with two half steps on each trial. Only an endpoint that passes the error check can advance the history.
#include "DeviceKernelLayout.h"
using namespace marco::runtime::sundials::ida::resident;
using Box=MarcoRangeKernelDesc;
#define LOCAL __attribute__((device,always_inline)) inline
#define ENTRY extern "C" __attribute__((global))

LOCAL int thread() { return int(__nvvm_read_ptx_sreg_tid_x()); }
LOCAL int block() { return int(__nvvm_read_ptx_sreg_ctaid_x()); }
LOCAL int index() { return block()*lanes + thread(); }
LOCAL const Scratch &work(const Box &box) {
  return *static_cast<const Scratch*>(box.auxConstTable);
}
LOCAL double mag(double x) { return __builtin_fabs(x); }
LOCAL double greater(double a,double b) { return a>b?a:b; }
LOCAL double *base(const Box &box) {
  const auto &job=work(box);
  return job.state->branch==2?job.mid:box.outputs[0].data;
}
LOCAL Quad apply(const Quad &x) {
  constexpr Collocation form{};
  Quad y{};
  #pragma unroll
  for(int i=0;i<4;++i)
    #pragma unroll
    for(int j=0;j<4;++j) y.s[i]+=form.G[i][j]*x.s[j];
  return y;
}

// Stage preconditioner P_i=(I-h*A*df_i/dy_i)^-1. One small dense block per
// actual spatial point, fixed within a single Newton solve. Inversion failure
// propagates through the finite/defect gate. No diagonal lifetime across steps.
// 每个空间坐标只在本次隐式步内复用四阶块。非有限经归约失败门拒绝。
LOCAL void factor(const Scratch &w,int row,double z) {
  constexpr Collocation form{};
  double a[4][8];
  #pragma unroll
  for(int i=0;i<4;++i)
    #pragma unroll
    for(int j=0;j<4;++j) {
      a[i][j]=double(i==j)-z*form.G[i][j];
      a[i][j+4]=double(i==j);
    }
  #pragma unroll
  for(int k=0;k<4;++k) {
    const double pivot=a[k][k];
    #pragma unroll
    for(int j=k+1;j<8;++j) a[k][j]/=pivot;
    #pragma unroll
    for(int i=0;i<4;++i) if(i!=k) {
      const double s=a[i][k];
      #pragma unroll
      for(int j=k+1;j<8;++j) a[i][j]-=s*a[k][j];
    }
  }
  #pragma unroll
  for(int i=0;i<4;++i)
    #pragma unroll
    for(int j=0;j<4;++j) w.inverse[(4*i+j)*w.n+row]=a[i][4+j];
}

ENTRY void prepareStep(Box box,double t,double h,int branch,int depth) {
  int i=index();
  const auto &w=work(box);
  if(i>=w.n || w.state->failed) return;
  if(i==0) {
    w.state->h=h;
    w.state->time=t;
    w.state->branch=branch;
    w.state->done=0;
    w.state->barrier=0;
    w.state->solves++;
  }
  double value=branch==2?w.mid[i]:box.outputs[0].data[i];
  double diagonal=box.inputs[0].data[i]+2*box.inputs[1].data[i]*value;
  factor(w,i,h*diagonal);
  Quad guess{};
  if(branch==0) {
    constexpr Advance advance{};
    #pragma unroll
    for(int j=0;j<4;++j) {
      double d=0.;
      if(j<depth) d=w.difference[j*w.n+i];
      else w.difference[j*w.n+i]=0.;
      #pragma unroll
      for(int k=0;k<4;++k) guess.s[k]+=advance.w[k][j]*d;
    }
    #pragma unroll
    for(int k=0;k<4;++k)
      if(!__builtin_isfinite(value+guess.s[k])) guess.s[k]=0.;
  } else {
    constexpr HalfStep half{};
    // Save only after the full trial has converged. The second solve uses
    // the actual accepted midpoint, not its polynomial approximation.
    // 中文：第一个半步保存本宏步的粗解。第二个半步扣除真实中点增量。
    Quad full{};
    #pragma unroll
    for(int j=0;j<4;++j) {
      const int slot=j*w.n+i;
      if(branch==1) w.stages[slot]=w.increment[slot];
      full.s[j]=w.stages[slot];
    }
    const double shift=branch==2?value-box.outputs[0].data[i]:0.;
    #pragma unroll
    for(int k=0;k<4;++k) {
      #pragma unroll
      for(int j=0;j<4;++j) {
        double a=branch==1?half.w[0][k][j]:half.w[1][k][j];
        guess.s[k]+=a*full.s[j];
      }
      guess.s[k]-=shift;
      if(!__builtin_isfinite(value+guess.s[k])) guess.s[k]=0.;
    }
  }
  #pragma unroll
  for(int k=0;k<4;++k) {
    w.increment[k*w.n+i]=guess.s[k];
    w.values[k*w.n+i]=value+guess.s[k];
  }
}

// Residual and Jacobian action use the same structural columns but different
// state and seed arrays. Each thread owns its four stage components.
// F 与 Jv 共用稀疏位置，方向输入独立，固定槽序累加。
template<bool action>
LOCAL Quad gather(const Box &box,int row) {
  constexpr Collocation form{};
  const auto &w=work(box);
  const auto &s=*w.state;
  const auto *a=box.inputs[0].data, *q=box.inputs[1].data;
  Quad sum{};
  if constexpr(!action) {
    const double b=box.inputs[2].data[row],d=box.inputs[3].data[row];
    #pragma unroll
    for(int k=0;k<4;++k) sum.s[k]=b+d*(s.time+form.c[k]*s.h);
  }
  for(int p=row;p<w.width*w.n;p+=w.n) {
    const int j=w.columns[p];
    const double l=a[p],r=q[p];
    #pragma unroll
    for(int k=0;k<4;++k) {
      const double v=w.values[k*w.n+j];
      if constexpr(action) sum.s[k]+=(l+2*r*v)*w.direction[k*w.n+j];
      else sum.s[k]+=(l+r*v)*v;
    }
  }
  return sum;
}

LOCAL void formResidual(const Box &box,int i) {
  constexpr Collocation form{};
  const auto &w=work(box);
  const double h=w.state->h;
  Quad f=gather<false>(box,i), r=apply(f),p{};
  double weighted=0;
  #pragma unroll
  for(int k=0;k<4;++k) {
    weighted+=form.b[k]*f.s[k];
    r.s[k]=h*r.s[k]-w.increment[k*w.n+i];
  }
  #pragma unroll
  for(int k=0;k<4;++k) {
    #pragma unroll
    for(int j=0;j<4;++j) p.s[k]+=w.inverse[(4*k+j)*w.n+i]*r.s[j];
    w.residual[k*w.n+i]=r.s[k];
    w.direction[k*w.n+i]=p.s[k];
  }
  w.delta[i]=weighted*h;
}

ENTRY void residual(Box box) {
  const auto &w=work(box);
  const int i=index();
  if(i<w.n && !w.state->failed && !w.state->done) formResidual(box,i);
}

LOCAL Reduction combine(Reduction a,Reduction b) {
  return {a.rf+b.rf,a.ff+b.ff,greater(a.maximum,b.maximum)};
}
LOCAL Reduction sumBlock(Reduction r) {
  __attribute__((shared)) Reduction part[lanes];
  int t=thread();
  part[t]=r;
  __syncthreads();
  #pragma unroll
  for(int dist=lanes/2;dist;dist/=2) {
    if(t<dist) part[t]=combine(part[t],part[t+dist]);
    __syncthreads();
  }
  return part[0];
}

// The final block becomes the only consumer of the ordered partials.
// No polling or dependence on scheduling order. Every block either exits
// before submitting or contributes exactly once. The state belongs to one
// serial stream. The next launch always observes a reset counter.
// 中文：完成顺序只选出末块，点积仍按全局块号固定归约。没有自旋等待，
// 不要求所有块同时驻留，也不把单个浮点加和改成不定序的原子操作。
LOCAL bool finishing(const Scratch &w,Reduction r) {
  __attribute__((shared)) int last;
  if(!thread()){
    w.partials[block()]=r;
    const unsigned count=__nvvm_read_ptx_sreg_nctaid_x();
    // Clang 18's bare-metal PTX output can drop the C++ atomic ordering.
    // 中文：计数器必须先发布各块偏和，再在最后到达的线程中接收。
    unsigned prior;
#if __CUDA_ARCH__ >= 700
    asm volatile("atom.acq_rel.gpu.add.u32 %0, [%1], 1;"
                 : "=r"(prior) : "l"(&w.state->arrivals) : "memory");
#else
    asm volatile("membar.gl; atom.add.u32 %0, [%1], 1; membar.gl;"
                 : "=r"(prior) : "l"(&w.state->arrivals) : "memory");
#endif
    last=prior+1==count;
    if(last) w.state->arrivals=0;
  }
  __syncthreads();
  return last;
}
LOCAL void minimize(const Scratch &w,int last);
LOCAL Reduction project(const Box &box,int i) {
  const auto &w=work(box);
  Reduction r{};
  if(i<w.n) {
    const Quad f=apply(gather<true>(box,i));
    const double den=w.atol+w.rtol*mag(base(box)[i]);
    if(!__builtin_isfinite(den)) r.maximum=1.e300;
    #pragma unroll
    for(int k=0;k<4;++k) {
      double a=w.residual[k*w.n+i];
      double b=w.direction[k*w.n+i]-w.state->h*f.s[k];
      r.rf+=a*b;
      r.ff+=b*b;
      r.maximum=greater(mag(a)/den,r.maximum);
    }
  }
  return r;
}
ENTRY void krylov(Box box,int last) {
  const auto &w=work(box);
  if(w.state->failed || w.state->done) return;
  if(finishing(w,sumBlock(project(box,index())))) minimize(w,last);
}

// Restart-one minimal residual step. Minimize ||r-alpha*Jp||_2 along the
// right-preconditioned direction p. No scalar is polled by the host.
// 单方向最小残差步。终止用真实非线性缺陷，点积固定树序，主机不轮询标量。
LOCAL void minimize(const Scratch &w,int last) {
  auto &s=*w.state;
  Reduction r{};
  for(int k=thread();k<(w.n+lanes-1)/lanes;k+=lanes) r=combine(r,w.partials[k]);
  r=sumBlock(r);
  if(thread()) return;
  if(!__builtin_isfinite(r.rf) || !__builtin_isfinite(r.ff) || !__builtin_isfinite(r.maximum)) {
    s.failed=1;
  } else if(r.maximum<=1.e-4) {
    s.done=1;
    s.defect=greater(s.defect,r.maximum);
  } else if(last || r.ff<=0.) {
    s.defect=r.maximum;
    s.failed=2;
  } else {
    s.alpha=r.rf/r.ff;
    ++s.corrections;
  }
}
LOCAL void correct(const Box &box,int i) {
  const auto &w=work(box);
  // Materialize each corrected state once for all incident residual and
  // tangent reads. Retain the increment in full precision for the next trial.
  // 中文：保留独立的全精度增量，在同一更新中形成下一试探的状态值。
  const double u=base(box)[i];
  #pragma unroll
  for(int k=0;k<4;++k) {
    const int j=k*w.n+i;
    const double v=w.increment[j]+w.state->alpha*w.direction[j];
    w.increment[j]=v;
    w.values[j]=u+v;
  }
}

ENTRY void axpy(Box box) {
  const auto &w=work(box);
  const int i=index();
  if(i<w.n && !w.state->failed && !w.state->done) correct(box,i);
}

// A cooperative launch is bounded by the occupancy of this actual kernel.
// There is one monotonically increasing counter per solve. Every CTA
// releases its tile, then acquires all earlier writes before doing more
// work. The top bit permanently aborts this solve on a stalled barrier.
// 中文：仅在驱动允许的常驻网格中使用。每个块按阶段发布，读齐再继续。
// 等待超时将整次私有试探置为失败。普通网格不能调用此入口。
#if __CUDA_ARCH__ >= 700
LOCAL bool gridSync(const Scratch &w,unsigned &target) {
  __attribute__((shared)) int ready;
  __syncthreads();
  if(!thread()) {
    auto *word=&w.state->barrier;
    unsigned seen;
    target+=__nvvm_read_ptx_sreg_nctaid_x();
    asm volatile("atom.acq_rel.gpu.add.u32 %0, [%1], 1;"
                 : "=r"(seen) : "l"(word) : "memory");
    ++seen;
    if(seen<target) {
      const auto began=__nvvm_read_ptx_sreg_clock64();
      do {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                     : "=r"(seen) : "l"(word) : "memory");
        if(seen>=target) break;
        if(__nvvm_read_ptx_sreg_clock64()-began>(1ull<<26)) {
          asm volatile("atom.acq_rel.gpu.or.b32 %0, [%1], 0x80000000;"
                       : "=r"(seen) : "l"(word) : "memory");
          seen|=expired;
          break;
        }
      } while(true);
    }
    ready=seen<expired;
  }
  __syncthreads();
  return ready;
}

ENTRY void iterate(Box box) {
  const auto &w=work(box);
  if(w.state->failed) return;
  const int stride=int(__nvvm_read_ptx_sreg_nctaid_x())*lanes;
  unsigned target=0;
  for(int k=0;k<iterations;++k) {
    for(int i=index();i<w.n;i+=stride) formResidual(box,i);
    if(!gridSync(w,target)) return;
    // Same logical block tree even when the grid is smaller than the field.
    // 中文：物理块可少于逻辑块，偏和仍按逻辑块编号归约。
    for(int offset=block()*lanes;offset<w.n;offset+=stride) {
      Reduction r=sumBlock(project(box,offset+thread()));
      if(!thread()) w.partials[offset/lanes]=r;
    }
    if(!gridSync(w,target)) return;
    if(!block()) minimize(w,k+1==iterations);
    if(!gridSync(w,target)) return;
    if(w.state->failed || w.state->done) return;
    for(int i=index();i<w.n;i+=stride) correct(box,i);
    if(!gridSync(w,target)) return;
  }
}
#endif

// Check each macro step before starting the next, entirely on device.
// Candidate writes are private and invalidated on any rejection.
// 先比较粗步与两个细步，再允许下一步读取。失败时整份私有状态作废。
ENTRY void completeStep(Box box) {
  const auto &w=work(box);
  auto &s=*w.state;
  if(s.barrier & expired) {
    if(!index()) s.failed=4;
    return;
  }
  if(s.failed) return;
  int i=index();
  Reduction r{};
  if(i<w.n) {
    double y=base(box)[i]+w.delta[i];
    if(s.branch==0) w.coarse[i]=y;
    else if(s.branch==1) w.mid[i]=y;
    else {
      double scale=w.atol+w.rtol*greater(mag(y),mag(box.outputs[0].data[i]));
      double err=mag(y-w.coarse[i])/(255*scale);
      r.maximum=__builtin_isfinite(err) && __builtin_isfinite(255*scale) ? err : 1.e300;
      // History is private like y. A failed seal forbids any further read.
      // 中文：只在最后半步写入设备的候选差分，拒绝时整步作废。
      double d=y-box.outputs[0].data[i];
      #pragma unroll
      for(int j=0;j<4;++j) {
        const int p=j*w.n+i;
        const double before=w.difference[p];
        w.difference[p]=d;
        d-=before;
      }
      box.outputs[0].data[i]=y;
    }
  }
  if(s.branch==2) {
    r=sumBlock(r);
    if(thread()==0) w.partials[block()]=r;
  }
}
ENTRY void seal(Box box) {
  const auto &w=work(box);
  auto &s=*w.state;
  if(s.failed) return;
  Reduction r{};
  for(int k=thread();k<(w.n+lanes-1)/lanes;k+=lanes) r=combine(r,w.partials[k]);
  r=sumBlock(r);
  if(thread()==0) {
    s.error=greater(r.maximum,s.error);
    if(!s.done || r.maximum>1.) s.failed=3;
    else ++s.accepted;
  }
}
ENTRY void rate(Box box,double t) {
  const auto &w=work(box);
  int i=index();
  if(i>=w.n || w.state->failed) return;
  double f=box.inputs[2].data[i]+box.inputs[3].data[i]*t;
  for(int p=i;p<w.width*w.n;p+=w.n) {
    double u=box.outputs[0].data[w.columns[p]];
    f+=(box.inputs[0].data[p]+box.inputs[1].data[p]*u)*u;
  }
  box.outputs[1].data[i]=f;
}
