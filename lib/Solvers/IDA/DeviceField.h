// 中文：将回调域证明与实际系数分开，使设备工作区无需持有模型对象。
// English: Separate evidence about the callback domain from its coefficients so device storage needs no model object.
#pragma once
#include "StructuredDomain.h"
#include <algorithm>
#include <cmath>
#include <vector>

namespace marco::runtime::sundials::ida {
// One proof for precisely one final, contiguous residual sweep. Retain the
// immutable box only: descriptors and borrowed data die at callback exit.
// 每次登记只复制已证域，绝不保存借用地址。失配与缺证分开处理。
struct TerminalField {
  MarcoRangeKernelDesc box{};
  int64_t size = 0;
  unsigned seen = 0;
  bool observe(const MarcoRangeKernelDesc &d) noexcept;
  bool matches(const std::vector<uint64_t> &shape) const noexcept;
};

// Slot-major sparse plane. Lowered from the already registered S3 rows.
// Algebra: F_i = c_i + d_i*t + sum_j (a_ij + q_ij*y_j)*y_j - yp_i.
// 输入关系来自真实行，补齐空槽只乘合法对角坐标的零。事件和换基不在适用域。
struct DeviceField {
  TerminalField proof;
  int n=0, width=0;
  std::vector<int> col;
  std::vector<double> a, q, c, d;
  bool allocate(int count, int maxWidth);
  bool complete() const;
  void pack();
  bool validate(double t, const double *y, const double *yp,
                const double *observed, double &maxScaled) const;
  // Exact nonzero rows of a sparse local Jacobian, including the diagonal.
  // 单点步长的保守上界只作建议，每个实际点仍需独立误差核验。
  double rateBound(double maxState) const;
};
} // namespace marco::runtime::sundials::ida
