// 中文：在创建输出流前解析格式和目的地，保留旧文件参数的输出行为。
// English: Resolve format and destination before opening streams, preserving legacy file option behavior.

#ifdef CLI_ENABLE

#include "marco/Runtime/Printers/CSV/CLI.h"
#include "marco/Runtime/Printers/CSV/Options.h"
#include <cstdlib>
#include <iostream>

namespace marco::runtime::printing {
std::string CommandLineOptions::getTitle() const { return "Formatting"; }

void CommandLineOptions::printCommandLineOptions(std::ostream &os) const {
  // clang-format off
  os << "  --no-output             Disable result formatting and output; keep all simulation work." << std::endl;
  os << "  --scientific-notation    Print the values using the scientific notation." << std::endl;
  os << "  --precision=<value>      Set the number of decimals to be printed. Defaults to " << printOptions().precision << "." << std::endl;
  os << "  --buffer-size=<value>    Set the size (in bytes) of the output buffer. Defaults to " << (printOptions().bufferSize / 1024 / 1024) << " MB." << std::endl;
  os << "  --output-format=csv|bin  CSV (default) or little-endian binary64 file only." << std::endl;
  os << "  --output-file=<path>     Explicit path selects a single output file." << std::endl;
  os << "  --mirror-stdout          Also stream explicit CSV output to stdout." << std::endl;
  os << "  --csv-output=<path>      Set the result CSV file path. Defaults to <model>_res.csv." << std::endl;
  // clang-format on
}

void CommandLineOptions::parseCommandLineOptions(
    const argh::parser &options) const {
  // clang-format off
  // 中文：该开关只控制格式化与结果写出，不改变 Driver 的初始化、采样更新或求解次数。
  // English: This switch controls formatting and result emission without changing Driver
  // initialization, sampling updates or solve calls.
  printOptions().noOutput = options["no-output"];
  printOptions().scientificNotation = options["scientific-notation"];
  options("precision") >> printOptions().precision;
  options("buffer-size") >> printOptions().bufferSize;
  const auto &params = options.params();
  const auto fmt = params.find("output-format");
  if (options["output-format"] || params.count("output-format") > 1 ||
      (fmt != params.end() && fmt->second != "csv" && fmt->second != "bin")) {
    std::cerr << "expected a single --output-format=csv|bin\n";
    std::exit(EXIT_FAILURE);
  }
  binary = fmt != params.end() && fmt->second == "bin";
  const auto file = params.find("output-file");
  if (options["output-file"] || params.count("output-file") > 1 ||
      (file != params.end() && (file->second.empty() || params.count("csv-output")))) {
    std::cerr << "expected one nonempty --output-file=<path> without --csv-output\n";
    std::exit(EXIT_FAILURE);
  }
  if (params.count("mirror-stdout")) {
    std::cerr << "--mirror-stdout takes no value\n";
    std::exit(EXIT_FAILURE);
  }
  // 中文：显式指定新文件选项时默认单写，旧参数和缺省路径仍沿用镜像行为。
  // English: An explicit output file opts out of mirroring by default. Legacy and implicit paths retain it.
  mirrorCSVToStdout() = file == params.end() || options["mirror-stdout"];
  if (file != params.end())
    printOptions().resultFile = file->second;
  else
    options("csv-output") >> printOptions().resultFile;
  // clang-format on
}
} // namespace marco::runtime::printing

#endif // CLI_ENABLE
