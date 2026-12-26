// 中文：核对末次写出的完整盒，再将已证系数整理成设备访问顺序。
// English: Check the full box of the terminal write before packing certified coefficients for device access.
#ifdef SUNDIALS_ENABLE
#include "DeviceField.h"
#include "StructuredInvocation.h"
#include <limits>

namespace marco::runtime::sundials::ida {
bool TerminalField::observe(const MarcoRangeKernelDesc &d) noexcept {
  int64_t n;
  if (++seen != 1 || d.roleFlags != (MARCO_RANGE_RESIDUAL | MARCO_RANGE_SEPARABLE_RHS) ||
      !structured::validFields(d, n) || d.numOutputs != 1 || d.outputs[0].extent != n)
    return false;
  box = {};
  box.roleFlags = d.roleFlags;
  box.rank = d.rank;
  for (unsigned k=0; k<box.rank; ++k) {
    if (d.step[k]!=1) return false;
    box.lower[k] = d.lower[k];
    box.upper[k] = d.upper[k];
    box.step[k] = d.step[k];
  }
  size = n;
  return true;
}

bool TerminalField::matches(const std::vector<uint64_t> &shape) const noexcept {
  int64_t n;
  std::array<int64_t,3> dims{};
  if (seen != 1 || box.rank != shape.size() ||
      box.roleFlags != (MARCO_RANGE_RESIDUAL | MARCO_RANGE_SEPARABLE_RHS) ||
      !structured::StructuredDomain{box}.extents(n, &dims) || n != size)
    return false;
  for (unsigned k=0; k<box.rank; ++k)
    if (box.step[k] != 1 || uint64_t(dims[k]) != shape[k]) return false;
  return true;
}

bool DeviceField::allocate(int count, int maxWidth) {
  if (n || count <= 0 || count > (1<<19) || maxWidth < 1 || maxWidth > 32 ||
      int64_t(maxWidth)*count > (1<<23) || count != proof.size)
    return false;
  n = count;
  width = maxWidth;
  const auto slots = size_t(n)*width;
  col.resize(slots);
  for (size_t j=0; j<slots; ++j) col[j]=int(j%n);
  a.assign(slots, 0);
  q.assign(slots, 0);
  c.resize(n);
  d.resize(n);
  return true;
}

bool DeviceField::complete() const {
  if (n<=0 || width<=0 || width>32 || col.size()!=size_t(n)*width ||
      a.size()!=col.size() || q.size()!=col.size() ||
      c.size()!=size_t(n) || d.size()!=size_t(n)) return false;
  for(int i=0;i<n;++i) {
    if (!std::isfinite(c[i]) || !std::isfinite(d[i]) || col[i]!=i) return false;
    for(int slot=0;slot<width;++slot) {
      auto k=i+slot*n;
      if (col[k]<0 || col[k]>=n || !std::isfinite(a[k]) || !std::isfinite(q[k]))
        return false;
      if (slot>0 && col[k]==i && (a[k]!=0 || q[k]!=0)) return false;
    }
  }
  return true;
}

// Compress only exact zeros of the certified field, after the three AD
// probes. Never modify the host sparse pattern or drop the diagonal.
// 只压缩设备平面，保留对角槽与原有非零项次序，不按绝对值阈值剪枝。
void DeviceField::pack() {
  int kept=1;
  for(int i=0;i<n;++i) {
    int next=1;
    for(int s=1;s<width;++s) {
      int p=i+n*s;
      if (a[p]==0 && q[p]==0) continue;
      int k=i+n*next++;
      col[k]=col[p];
      a[k]=a[p];
      q[k]=q[p];
    }
    kept=std::max(kept,next);
    for(int s=next;s<width;++s) {
      int k=i+n*s;
      col[k]=i;
      a[k]=q[k]=0;
    }
  }
  width=kept;
  col.resize(n*width);
  a.resize(n*width);
  q.resize(n*width);
}

// An algebraic admission check, separate from integration tolerances.
// Scale by actual terms and the number of floating operations. Reordering
// discovery probes may not grant a tolerance override to the original F.
// 这里只检验代数搬运。完整原 F 在每次接受输出前另做独立复核。
bool DeviceField::validate(double t, const double *y, const double *yp,
                           const double *observed, double &maxScaled) const {
  if (!std::isfinite(t) || !y || !yp || !observed) return false;
  for (int i=0; i<n; ++i) {
    double f=c[i]+t*d[i];
    double scale=1+std::abs(c[i])+std::abs(t*d[i])+std::abs(yp[i]);
    for (int j=0; j<width; ++j) {
      const auto k=i+j*n;
      const double v=y[col[k]], u=a[k]*v, w=q[k]*v*v;
      f += u+w;
      scale += std::abs(u)+std::abs(w);
    }
    const double defect=std::abs((f-yp[i])-observed[i])/scale;
    if (!std::isfinite(scale) || !std::isfinite(defect)) return false;
    maxScaled=std::max(maxScaled,defect);
  }
  return maxScaled <= (32*width+32)*std::numeric_limits<double>::epsilon();
}

double DeviceField::rateBound(double maxState) const {
  double bound=0;
  for(int i=0;i<n;++i) {
    double norm=0;
    for(int j=0;j<width;++j) {
      int k=i+j*n;
      norm+=std::abs(a[k])+2*maxState*std::abs(q[k]);
    }
    bound=std::max(bound,norm);
  }
  return bound;
}
} // namespace marco::runtime::sundials::ida
#endif
