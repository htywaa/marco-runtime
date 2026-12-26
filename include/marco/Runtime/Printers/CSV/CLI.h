// 中文：命令行分类借用打印器的格式选择，文件路径和镜像策略另由输出选项持有。
// English: The command category borrows the printer's format flag. Output options retain the path and mirror policy.

#ifndef MARCO_RUNTIME_PRINTERS_CSV_CLI_H
#define MARCO_RUNTIME_PRINTERS_CSV_CLI_H

#ifdef CLI_ENABLE

#include "marco/Runtime/CLI/CLI.h"

namespace marco::runtime::printing {
class CommandLineOptions : public cli::Category {
public:
  explicit CommandLineOptions(bool &selected) : binary(selected) {}

private:
  bool &binary;
  std::string getTitle() const override;

  void printCommandLineOptions(std::ostream &os) const override;

  void parseCommandLineOptions(const argh::parser &options) const override;
};
} // namespace marco::runtime::printing

#endif // CLI_ENABLE

#endif // MARCO_RUNTIME_PRINTERS_CSV_CLI_H
