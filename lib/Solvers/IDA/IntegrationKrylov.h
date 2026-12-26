// 中文：预条件器可以有自己的刷新周期，矩阵向量积始终绑定当前线性化点。
// English: The preconditioner may follow its own refresh schedule. Each matrix product is bound to the current linearization.
#pragma once
#ifdef SUNDIALS_ENABLE

#include "KrylovFactor.h"
#include "marco/Runtime/Solvers/IDA/Instance.h"

namespace marco::runtime::sundials::ida {
class IntegrationKrylov {
public:
  // No model ABI change. All callback ownership remains with the same IDA
  // instance and the same SUNDIALS user_data pointer.
  // 只改变积分线性解法，继续借用原实例及 user_data，不接管一致化或事件。
  static bool stageVectors(IDAInstance &owner);
  static bool configure(IDAInstance &owner);
  bool attach();
  ~IntegrationKrylov();
  explicit IntegrationKrylov(IDAInstance &x) : owner(x) {}

private:
  IDAInstance &owner;
  LinearMethod method = LinearMethod::Automatic;
  Conditioning conditioning = Conditioning::None;
  KrylovFactor preconditioner;
  uint64_t products = 0, builds = 0, setups = 0, solves = 0;
  uint64_t probes = 0;
  std::vector<uint8_t> groups;
  std::vector<double> pivots;
  int diagonal(double t, double cj, N_Vector y, N_Vector yp, N_Vector residual);
  bool tangent = false, observing = false;

  int multiply(double, double, N_Vector, N_Vector);
  int refresh(double, double, N_Vector, N_Vector, N_Vector);
  static IntegrationKrylov &state(void *data);
  static int prepare(realtype, N_Vector, N_Vector, N_Vector, realtype, void *);
  static int solve(realtype, N_Vector, N_Vector, N_Vector, N_Vector, N_Vector,
                   realtype, realtype, void *);
  static int bind(realtype, N_Vector, N_Vector, N_Vector, realtype, void *);
  static int apply(realtype, N_Vector, N_Vector, N_Vector, N_Vector, N_Vector,
                   realtype, void *, N_Vector, N_Vector);
};
} // namespace marco::runtime::sundials::ida
#endif
