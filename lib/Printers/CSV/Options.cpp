// 中文：进程内共享输出选项，镜像开关单独保存以维持现有选项布局。
// English: Share output settings within the process and store mirroring separately to preserve the options layout.

#include "marco/Runtime/Printers/CSV/Options.h"

namespace marco::runtime::printing {
bool &mirrorCSVToStdout() {
  static bool mirror = true;
  return mirror;
}

PrintOptions &printOptions() {
  static PrintOptions obj;
  return obj;
}
} // namespace marco::runtime::printing
