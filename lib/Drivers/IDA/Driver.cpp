// 中文：驱动只发布已经一致化的采样点，非积分变量读取该点的状态和时间。
// English: Publish consistent samples only. Derived variables must see the state and time of that same point.

#ifdef SUNDIALS_ENABLE

#include "marco/Runtime/Drivers/IDA/Driver.h"
#include "marco/Runtime/Drivers/IDA/CLI.h"
#include "marco/Runtime/Simulation/Options.h"
#include "marco/Runtime/Simulation/Profiler.h"
#include "marco/Runtime/Simulation/Runtime.h"
#include "marco/Runtime/Solvers/IDA/Options.h"
#include "marco/Runtime/Solvers/IDA/Profiler.h"

//===---------------------------------------------------------------------===//
// Functions defined inside the module of the compiled model
//===---------------------------------------------------------------------===//

extern "C" {
/// @name Simulation functions.
/// {

/// Compute the initial values of the variables.
void calcIC();

/// Compute the values of the variables managed by IDA.
void updateIDAVariables();

// 中文：求解器外的变量也可能依赖当前解。先写回 IDA 变量并更新时间，再计算这些派生量。
/// Compute the values of the variables not managed by IDA.
/// Notice that, from an algebraic point of view, these variables may depend
/// on the variables within IDA. For this reason, this function should be
/// called only after 'updateIDAVariables' and after having updated the time.
void updateNonIDAVariables();

/// Get the time reached by IDA during the simulation.
double getIDATime();

/// }
}

namespace marco::runtime {
IDA::IDA(Simulation *simulation) : Driver(simulation) {}

#ifdef CLI_ENABLE
std::unique_ptr<cli::Category> IDA::getCLIOptions() {
  return std::make_unique<sundials::ida::CommandLineOptions>();
}
#endif // CLI_ENABLE

int IDA::run() {
  // Run the dynamic model.
  calcIC();

  // 中文：一致化可能修改代数量；完整输出闭包必须消费已接受的新值。
  // Consistency may change algebraic values. Refresh the output closure from
  // those accepted values before publishing even the first row.
  setTime(getIDATime());
  updateNonIDAVariables();

  // 中文：一致化及事件初始侧完成后才发布原始起点；网格与C ABI不变。
  // Publish the requested initial point only after consistency and event-side
  // preparation. The output grid and generated-model C ABI are unchanged.
  getSimulation()->getPrinter()->printValues();

  while (getTime() < simulation::getOptions().endTime) {
    // Compute the next values of the variables belonging to IDA.
    updateIDAVariables();

    IDA_PROFILER_ALGEBRAIC_VARS_START;
    // Update the time.
    setTime(getIDATime());

    // 中文：此时再更新依赖 IDA 状态的其余变量，避免混用两个时刻的值。
    // Compute the next values of the variables not belonging to IDA (which
    // may depend on the IDA variables).
    updateNonIDAVariables();
    IDA_PROFILER_ALGEBRAIC_VARS_STOP;

    // Print the values.
    getSimulation()->getPrinter()->printValues();
  }

  return EXIT_SUCCESS;
}
} // namespace marco::runtime

namespace marco::runtime {
std::unique_ptr<Driver> getDriver(Simulation *simulation) {
  return std::make_unique<IDA>(simulation);
}
} // namespace marco::runtime

#endif // SUNDIALS_ENABLE
