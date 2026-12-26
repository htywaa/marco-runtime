// 中文：配置项提供求解请求，实例依据实际登记决定哪些可选路径可以启用。
// English: Options express solver requests. The instance uses actual registrations to decide which optional paths are admissible.
#ifndef MARCO_RUNTIME_SOLVERS_IDA_OPTIONS_H
#define MARCO_RUNTIME_SOLVERS_IDA_OPTIONS_H

#ifdef SUNDIALS_ENABLE

#include "ida/ida.h"
#include <optional>

#if SUNDIALS_VERSION_MAJOR >= 7
#include "sundials/sundials_types_deprecated.h"
#endif

namespace marco::runtime::sundials::ida {
struct Options {
  double timeStep = 0.1;
  bool equidistantTimeGrid = false;

  // 中文：相对容差控制随数值尺度变化的局部误差，设置时须考虑浮点舍入下限。
  // Relative tolerance is intended as the difference between the values
  // computed through the n-th and the (n+1)-th order BDF method, divided
  // by the absolute value given by the (n+1)-th order BDF method.
  //
  // It is mandatory to set the parameter higher than the minimum
  // precision of the floating point unit roundoff (10^-15 for doubles).
  //
  // It is also highly suggested setting the parameter lower than 10^-3 in
  // order to avoid inaccurate results. IDA defaults to 10^-6.
  realtype relativeTolerance = 1e-06;

  // 中文：接近零时相对误差失去判别力，由绝对容差提供非零误差尺度。
  // Absolute tolerance is intended as the maximum acceptable difference
  // between the values computed through the n-th and  the (n+1)-th order
  // BDF method.
  //
  // Absolute tolerance is used to substitute relative tolerance when the
  // value converges to zero. When this happens, in fact, the relative
  // error would tend to infinity, thus exceeding the set tolerance.
  //
  // It is mandatory to set the parameter higher than the minimum precision
  // of the floating point unit roundoff (10^-15 for doubles).
  //
  // It is also highly suggested setting the parameter lower than 10^-3 in
  // order to avoid inaccurate results. IDA defaults to 10^-6.
  realtype absoluteTolerance = 1e-06;

  // Arbitrary initial guess made in the 20/12/2021 Modelica Call
  realtype maxAlgebraicAbsoluteTolerance = 1e-06;

  // Arbitrary initial guess made in the 20/12/2021 Modelica Call
  realtype timeScalingFactorInit = 1e5;

  // Whether to print the Jacobian matrices while debugging
  bool printJacobian = false;

  // 中文：到达下一输出时刻的步数上限。
  // Maximum number of steps to reach the next output time
  long maxSteps = 1e4;

  // Initial step size
  realtype initialStepSize = 0;

  // Minimum absolute value of the step size
  realtype minStepSize = 0;

  // Maximum absolute value of the step size
  realtype maxStepSize = 0;

  // 中文：同一步允许的误差检验失败次数。
  // Maximum number of error test failures in attempting one step
  int maxErrTestFails = 10;

  // 中文：显式 CLI 覆盖 algebraic local-error-test 策略；未设置时采用模型默认值。
  // English: Explicit CLI override for whether algebraic variables participate
  // in the local error test. If unset, the model-level default wins.
  std::optional<booleantype> suppressAlgOverride;

  // 中文：一次非线性求解尝试的迭代上限。
  // Maximum number of nonlinear solver iterations in one solve attempt
  int maxNonlinIters = 4;

  // 中文：同一步允许的非线性收敛失败次数。
  // Maximum number of nonlinear solver convergence failures in one step
  int maxConvFails = 10;

  // 中文：非线性收敛检验的安全系数。
  // Safety factor in the nonlinear convergence test
  realtype nonlinConvCoef = 0.33;

  // 中文：一致初值计算中牛顿收敛检验使用的正系数。
  // Positive constant in the Newton iteration convergence test within
  // the initial condition calculation.
  realtype nonlinConvCoefIC = 0.0033;

  // Maximum number of steps allowed for IC
  long maxStepsIC = 5;

  // 中文：一致初值求解允许的近似雅可比或预条件器求值上限。
  // Maximum number of the approximate Jacobian or preconditioner
  // evaluations allowed when the Newton iteration appears to be slowly
  // converging.
  int maxNumJacsIC = 4;

  // 中文：每次求一致初值时允许的牛顿迭代次数。
  // Maximum number of Newton iterations allowed in any one attempt
  // to solve the initial conditions calculation problem.
  int maxNumItersIC = 10;

  // Whether to turn on or off the linesearch algorithm
  booleantype lineSearchOff = SUNFALSE;

  // 中文：方程分块数按线程数乘以此系数确定。
  // The factor multiplying the threads count when computing the total number
  // of equations chunks.
  // In other words, it is the amount of chunks each thread would process in
  // a perfectly balanced scenario.
  int64_t equationsChunksFactor = 10;

  // 中文：新增字段追加在末尾，保持已有生成 driver 使用的 offset；它们仅配置认证 C2 局部闭包，不影响普通 KINSOL。
  // Appended to preserve the offsets used by previously generated drivers.
  // These configure only certified C2 local closures, not ordinary KINSOL.
  realtype c2FunctionNormTolerance = 1e-12;
  realtype c2ScaledStepTolerance = 1e-14;

  // An optional upper bound for the scaled residual at stable-side output.
  // 中文：仅收紧稳定侧发表时的原函数范数，未指定时使用原联动尺度。
  std::optional<realtype> publicationFunctionNormTolerance;
};

Options &getOptions();

// 中文：输出策略按进程配置，保持公开选项布局不变。
// Process configuration, as for the other IDA CLI options. Keep the public
// Options layout and all generated model signatures unchanged.
enum class OutputMode { Strict, Interpolated };
OutputMode &outputMode();
bool &nominalScaling();
bool &explicitAbsoluteLimit();
bool forceFullPublication();
bool tracePublicationGate();
} // namespace marco::runtime::sundials::ida

#endif // SUNDIALS_ENABLE

#endif // MARCO_RUNTIME_SOLVERS_IDA_OPTIONS_H
