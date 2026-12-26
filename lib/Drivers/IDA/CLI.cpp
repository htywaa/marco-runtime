// 中文：将求解器、预条件与输出模式解析为一次运行的策略，冲突请求在启动前拒绝。
// English: Resolve solver, preconditioner and publication policy for one run, rejecting conflicts before startup.

#ifdef CLI_ENABLE
#ifdef SUNDIALS_ENABLE

#include "marco/Runtime/Drivers/IDA/CLI.h"
#include "marco/Runtime/Solvers/IDA/Options.h"
#include "marco/Runtime/Solvers/IDA/LinearOptions.h"
#include "marco/Runtime/Solvers/IDA/DeviceOptions.h"
#include <cmath>
#include <cstdlib>
#include <iostream>

namespace marco::runtime::sundials::ida {
std::string CommandLineOptions::getTitle() const { return "IDA"; }

void CommandLineOptions::printCommandLineOptions(std::ostream &os) const {
  // clang-format off
  os << "  --time-step=<value>                    Set the time step (in seconds)." << std::endl;
  os << "  --backend=cpu|gpu|auto                Default auto. GPU requires a certified single-field ODE,\n"
        "                                         strict fixed output grid and a device-enabled Runtime.\n"
        "                                         CPU IDA initializes. GPU advances by implicit collocation.\n"
        "                                         Auto uses large certified sweeps only (>=32768 states,\n"
        "                                         >=6 structural slots/state). CPU stays available without CUDA.\n";
  os << "  --ida-c2-local=auto|hierarchical|monolithic  Local sparse closure. Unsupported or singular systems use hierarchical.\n";
  os << "  --ida-c2-linear=auto|schur|augmented  Direct C2 integration. Auto avoids expansive Schur fill.\n"
        "                                         Uncertified systems and consistent points retain Schur.\n";
  os << "  --ida-linsol=auto|klu|spgmr|spbcgs     Default auto. Keep KLU for narrow, constrained or switching systems.\n"
        "  --ida-precond=none|jacobi|block-jacobi|ilu0  Preconditioner for iterative IDA solves only.\n";
  os << "  --ida-nominal-scaling=auto|off         Scale by positive nominals, respecting explicit absolute limits.\n";
  os << "  --ida-output-mode=strict|interpolated  Default strict: solve and check the original equations.\n"
        "                                         Interpolated: observe smooth step interiors using IDA dense\n"
        "                                         output and certified local endpoints. Interior algebraic\n"
        "                                         balance is not guaranteed. Initial, event and boundary\n"
        "                                         points remain strict. Incompatible with MARCO_IDA_FULL_PUBLICATION." << std::endl;

  os << "  --ida-equations-chunks-factor=<value>  Set the factor which, once multiplied by the threads count, determines the number of equation chunks. Defaults to " << getOptions().equationsChunksFactor << "." << std::endl;

  os << "  --ida-relative-tolerance=<value>       Set the relative tolerance. Defaults to " << getOptions().relativeTolerance << "." << std::endl;
  os << "  --ida-absolute-tolerance=<value>       Set the absolute tolerance. Defaults to " << getOptions().absoluteTolerance << "." << std::endl;
  os << "  --ida-publication-function-norm-tolerance=<value>  Tighten the scaled residual bound for stable-side fixed-state output. Defaults to the IC convergence coefficient times min(relative, absolute tolerance)." << std::endl;
  os << "  --ida-c2-function-norm-tolerance=<value> Set the C2 local scaled residual stopping tolerance. Defaults to " << getOptions().c2FunctionNormTolerance << "." << std::endl;
  os << "  --ida-c2-scaled-step-tolerance=<value>   Set the C2 local scaled step stopping tolerance. Defaults to " << getOptions().c2ScaledStepTolerance << "." << std::endl;
  os << "  --ida-max-algebraic-abs-tol=<value>    Set the maximum absolute tolerance allowed for algebraic variables. Defaults to " << getOptions().maxAlgebraicAbsoluteTolerance << "." << std::endl;
  os << "  --ida-time-scaling-factor-ic=<value>   Set the dividing factor for the initial step size guess (the higher the value, the smaller the step). Defaults to " << getOptions().timeScalingFactorInit << "." << std::endl;

  os << "  --ida-max-steps=<value>                Set the maximum number of steps to be taken by the solver in its attempt to reach the next output time. Defaults to " << getOptions().maxSteps << "." << std::endl;
  os << "  --ida-initial-step-size=<value>        Set the initial step size. Defaults to " << getOptions().initialStepSize << "." << std::endl;
  os << "  --ida-min-step-size=<value>            Set the minimum absolute value of the step size. Defaults to " << getOptions().minStepSize << "." << std::endl;
  os << "  --ida-max-step-size=<value>            Set the maximum absolute value of the step size. Defaults to " << getOptions().maxStepSize << "." << std::endl;
  os << "  --ida-max-err-test-fails=<value>       Set the maximum number of error test failures in attempting one step. Defaults to " << getOptions().maxErrTestFails << "." << std::endl;
  // 中文：成对展示正反 override，明确用户可覆盖 dummy-state 模型默认策略。
  // English: Show both override directions so users can explicitly replace a
  // dummy-state model's default policy.
  os << "  --ida-suppress-alg-vars                Suppress algebraic variables in the local error test." << std::endl;
  os << "  --ida-include-alg-vars                 Include algebraic variables in the local error test, overriding a model default." << std::endl;
  os << "  --ida-max-nonlin-iters=<value>         Maximum number of nonlinear solver iterations in one solve attempt. Defaults to " << getOptions().maxNonlinIters << "." << std::endl;
  os << "  --ida-max-conv-fails=<value>           Maximum number of nonlinear solver convergence failures in one step. Defaults to " << getOptions().maxConvFails << "." << std::endl;
  os << "  --ida-nonlin-conv-coef=<value>         Safety factor in the nonlinear convergence test. Defaults to " << getOptions().nonlinConvCoef << "." << std::endl;
  os << "  --ida-nonlin-conv-coef-ic=<value>      Positive constant in the Newton iteration convergence test within the initial condition calculation. Defaults to " << getOptions().nonlinConvCoefIC << "." << std::endl;
  os << "  --ida-max-steps-ic=<value>             Maximum number of steps allowed for IC. Defaults to " << getOptions().maxStepsIC << "." << std::endl;
  os << "  --ida-max-jacs-ic=<value>              Maximum number of the approximate Jacobian or preconditioner evaluations allowed when the Newton iteration appears to be slowly converging. Defaults to " << getOptions().maxNumJacsIC << "." << std::endl;
  os << "  --ida-max-iters-ic=<value>             Maximum number of Newton iterations allowed in any one attempt to solve the initial conditions calculation problem. Defaults to " << getOptions().maxNumItersIC << "." << std::endl;
  os << "  --ida-line-search-off                  Disable the linesearch algorithm." << std::endl;

  os << "  --ida-print-jacobian                   Whether to print the Jacobian matrices while debugging." << std::endl;
  // clang-format on
}

void CommandLineOptions::parseCommandLineOptions(
    const argh::parser &options) const {
  constexpr auto name = "ida-output-mode";
  const auto &params = options.params();
  const auto scale = params.find("ida-nominal-scaling");
  if (options["ida-nominal-scaling"] || params.count("ida-nominal-scaling") > 1 ||
      (scale != params.end() && scale->second != "auto" && scale->second != "off")) {
    std::cerr << "Invalid --ida-nominal-scaling: use auto or off.\n";
    std::exit(EXIT_FAILURE);
  }
  nominalScaling() = scale == params.end() || scale->second == "auto";
  // 中文：区分用户明确给出的绝对误差限与默认值，防止尺度换算覆盖显式上限。
  // English: Distinguish an explicit absolute tolerance from a default so scaling respects the user's ceiling.
  explicitAbsoluteLimit() = params.count("ida-absolute-tolerance") != 0;
  const auto entry = params.find("backend");
  auto request = parseBackend(entry == params.end() ? "auto" : entry->second);
  if (options["backend"] || params.count("backend") > 1 || !request) {
    std::cerr << "Invalid --backend option. Use cpu, gpu or auto.\n";
    std::exit(EXIT_FAILURE);
  }
  backend() = *request;
  // 中文：线性求解器和预条件器必须一起判定，直接法不能接收迭代预条件选项。
  // English: Validate the solver and preconditioner together. A direct method cannot use iterative preconditioning.
  const auto ls = params.find("ida-linsol");
  const auto pc = params.find("ida-precond");
  auto selection = LinearOptions::parse(ls == params.end() ? "auto" : ls->second,
                                        pc == params.end() ? "" : pc->second);
  if (!selection || options["ida-linsol"] || options["ida-precond"] ||
      params.count("ida-linsol") > 1 || params.count("ida-precond") > 1 ||
      (pc != params.end() && pc->second.empty())) {
    std::cerr << "Invalid --ida-linsol or --ida-precond selection. Use "
                 "auto|klu|spgmr|spbcgs and none|jacobi|block-jacobi|ilu0 "
                 "(KLU does not accept an iterative preconditioner).\n";
    std::exit(EXIT_FAILURE);
  }
  const auto c2 = params.find("ida-c2-linear");
  auto modeC2 = parseC2Linear(c2 == params.end() ? "auto" : c2->second);
  if (!modeC2 || options["ida-c2-linear"] || params.count("ida-c2-linear") > 1 ||
      (*modeC2 == C2Linear::Augmented && selection->method != LinearMethod::Automatic &&
       selection->method != LinearMethod::KLU)) {
    std::cerr << "Invalid --ida-c2-linear: use auto, schur or augmented "
                 "(augmented requires a direct solver).\n";
    std::exit(EXIT_FAILURE);
  }
  const auto local = params.find("ida-c2-local");
  auto modeLocal = parseC2Local(local == params.end() ? "auto" : local->second);
  if (!modeLocal || options["ida-c2-local"] || params.count("ida-c2-local") > 1) {
    std::cerr << "Invalid --ida-c2-local: use auto, hierarchical or monolithic.\n";
    std::exit(EXIT_FAILURE);
  }
  c2Local() = *modeLocal;
  c2Linear() = *modeC2;
  linearOptions() = *selection;
  auto mode = params.find(name);
  if (options[name] || params.count(name) > 1 ||
      (mode != params.end() && mode->second != "strict" &&
       mode->second != "interpolated")) {
    std::cerr << "Invalid IDA option --ida-output-mode: expected one of "
                 "strict or interpolated." << std::endl;
    std::exit(EXIT_FAILURE);
  }
  outputMode() = mode != params.end() && mode->second == "interpolated"
                     ? OutputMode::Interpolated : OutputMode::Strict;
  if (outputMode() == OutputMode::Interpolated && forceFullPublication()) {
    std::cerr << "Conflicting IDA options: --ida-output-mode=interpolated "
                 "cannot be used with MARCO_IDA_FULL_PUBLICATION." << std::endl;
    std::exit(EXIT_FAILURE);
  }

  // clang-format off
  getOptions().equidistantTimeGrid = static_cast<bool>(options("time-step") >> getOptions().timeStep);
  options("ida-relative-tolerance", getOptions().relativeTolerance) >> getOptions().relativeTolerance;
  options("ida-absolute-tolerance", getOptions().absoluteTolerance) >> getOptions().absoluteTolerance;
  options("ida-max-algebraic-abs-tol", getOptions().maxAlgebraicAbsoluteTolerance) >> getOptions().maxAlgebraicAbsoluteTolerance;
  options("ida-time-scaling-factor-ic", getOptions().timeScalingFactorInit) >> getOptions().timeScalingFactorInit;
  options("ida-equations-chunks-factor", getOptions().equationsChunksFactor) >> getOptions().equationsChunksFactor;
  options("ida-max-steps", getOptions().maxSteps) >> getOptions().maxSteps;
  options("ida-initial-step-size", getOptions().initialStepSize) >> getOptions().initialStepSize;
  options("ida-min-step-size", getOptions().minStepSize) >> getOptions().minStepSize;
  options("ida-max-step-size", getOptions().maxStepSize) >> getOptions().maxStepSize;
  options("ida-max-err-test-fails", getOptions().maxErrTestFails) >> getOptions().maxErrTestFails;
  // 中文：CLI 显式值优先于模型默认；正反开关互斥，避免无法追踪的顺序覆盖。
  // English: An explicit CLI choice overrides the model default. The positive
  // and negative switches are mutually exclusive to avoid order-dependent
  // behavior.
  bool suppressAlgebraic = options["ida-suppress-alg-vars"];
  bool includeAlgebraic = options["ida-include-alg-vars"];
  if (suppressAlgebraic && includeAlgebraic) {
    std::cerr << "Conflicting IDA options: --ida-suppress-alg-vars and "
                 "--ida-include-alg-vars cannot be used together."
              << std::endl;
    std::exit(EXIT_FAILURE);
  }
  if (suppressAlgebraic) {
    getOptions().suppressAlgOverride = SUNTRUE;
  } else if (includeAlgebraic) {
    getOptions().suppressAlgOverride = SUNFALSE;
  } else {
    getOptions().suppressAlgOverride.reset();
  }
  options("ida-max-nonlin-iters", getOptions().maxNonlinIters) >> getOptions().maxNonlinIters;
  options("ida-max-conv-fails", getOptions().maxConvFails) >> getOptions().maxConvFails;
  options("ida-nonlin-conv-coef", getOptions().nonlinConvCoef) >> getOptions().nonlinConvCoef;
  options("ida-nonlin-conv-coef-ic", getOptions().nonlinConvCoefIC) >> getOptions().nonlinConvCoefIC;
  options("ida-max-steps-ic", getOptions().maxStepsIC) >> getOptions().maxStepsIC;
  options("ida-max-jacs-ic", getOptions().maxNumJacsIC) >> getOptions().maxNumJacsIC;
  options("ida-max-iters-ic", getOptions().maxNumItersIC) >> getOptions().maxNumItersIC;
  getOptions().lineSearchOff = options["ida-line-search-off"] ? SUNTRUE : SUNFALSE;
  getOptions().printJacobian = options["ida-print-jacobian"];
  // clang-format on

  auto readPositiveTolerance = [&](const char *name, auto &destination) {
    const auto &parameters = options.params();
    auto parameter = parameters.find(name);
    if (parameter == parameters.end() && !options[name])
      return;
    if (parameter != parameters.end() && !options[name] && parameters.count(name) == 1 &&
        !parameter->second.empty()) {
      const char *begin = parameter->second.c_str();
      char *end = nullptr;
      double value = std::strtod(begin, &end);
      if (end != begin && *end == '\0' &&
          std::isfinite(value) && value > 0) {
        destination = value;
        return;
      }
    }
    std::cerr << "Invalid IDA option --" << name
              << ": expected one finite positive value." << std::endl;
    std::exit(EXIT_FAILURE);
  };
  readPositiveTolerance("ida-c2-function-norm-tolerance",
                        getOptions().c2FunctionNormTolerance);
  readPositiveTolerance("ida-c2-scaled-step-tolerance",
                        getOptions().c2ScaledStepTolerance);
  getOptions().publicationFunctionNormTolerance.reset();
  readPositiveTolerance("ida-publication-function-norm-tolerance",
                        getOptions().publicationFunctionNormTolerance);
}
} // namespace marco::runtime::sundials::ida

#endif // SUNDIALS_ENABLE
#endif // CLI_ENABLE
