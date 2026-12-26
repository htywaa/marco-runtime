// 中文：集中解析进程级求解策略，避免为内部路由更改模型可见的选项布局。
// English: Resolve process-wide solver policies without changing the options layout visible to models.
#include "marco/Runtime/Solvers/IDA/Options.h"
#include "marco/Runtime/Solvers/IDA/LinearOptions.h"
#include "marco/Runtime/Solvers/IDA/DeviceOptions.h"
#include <cstdlib>

#ifdef SUNDIALS_ENABLE

namespace marco::runtime::sundials::ida {
// 中文：首次发表前即可要求完整校验；无法识别的环境变量值也不能使检查失效。
// A diagnostic process opts out before the first publication. No public
// Options layout change. Even an unrecognised request must not skip a check.
bool forceFullPublication() {
  return std::getenv("MARCO_IDA_FULL_PUBLICATION") != nullptr;
}
bool tracePublicationGate() {
  return std::getenv("MARCO_IDA_TRACE_PUBLICATION") != nullptr;
}

bool &explicitAbsoluteLimit() {
  static bool requested = false;
  return requested;
}
bool &nominalScaling() {
  static bool enabled = true;
  return enabled;
}
OutputMode &outputMode() {
  static OutputMode mode = OutputMode::Strict;
  return mode;
}

std::optional<LinearOptions> LinearOptions::parse(std::string_view solver,
                                                  std::string_view prep) {
  LinearOptions value;
  if (solver == "klu") value.method = LinearMethod::KLU;
  else if (solver == "spgmr") value.method = LinearMethod::GMRES;
  else if (solver == "spbcgs") value.method = LinearMethod::BiCGStab;
  else if (solver != "auto") return std::nullopt;
  if (prep == "none") value.preconditioner = Conditioning::None;
  else if (prep == "jacobi") value.preconditioner = Conditioning::Diagonal;
  else if (prep == "block-jacobi") value.preconditioner = Conditioning::Block;
  else if (prep == "ilu0") value.preconditioner = Conditioning::Incomplete;
  else if (!prep.empty()) return std::nullopt;
  if (value.method == LinearMethod::KLU && value.preconditioner &&
      value.preconditioner != Conditioning::None) return std::nullopt;
  return value;
}
LinearOptions &linearOptions() {
  static LinearOptions configured;
  return configured;
}

std::optional<C2Linear> parseC2Linear(std::string_view name) {
  if (name == "auto") return C2Linear::Automatic;
  if (name == "schur") return C2Linear::Schur;
  if (name == "augmented") return C2Linear::Augmented;
  return std::nullopt;
}

C2Linear &c2Linear() {
  static C2Linear configured = C2Linear::Automatic;
  return configured;
}

std::optional<C2Local> parseC2Local(std::string_view name) {
  if (name == "auto") return C2Local::Automatic;
  if (name == "hierarchical") return C2Local::Hierarchical;
  if (name == "monolithic") return C2Local::Monolithic;
  return std::nullopt;
}

C2Local &c2Local() {
  static C2Local configured = C2Local::Automatic;
  return configured;
}

Backend &backend() {
  static Backend selection = Backend::Automatic;
  return selection;
}

Options &getOptions() {
  static Options options;
  return options;
}
} // namespace marco::runtime::sundials::ida

#endif // SUNDIALS_ENABLE
