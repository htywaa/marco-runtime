// One capture per process, like the previous three function-local statics.
// 三个原有进程选项统一冻结。非法探针模式仍由初始化路径明确拒绝。
enum class Stage6GRuntimeProbeMode { Off, Summary, Trace, Invalid };
struct RuntimeDiagnosticsConfig {
  static bool flag(const char *key) {
    const char *v=std::getenv(key);
    return v && *v && *v!='0';
  }
  // 中文：空值关闭探针，未知非空模式须保留到初始化时报告。
  // English: An empty setting disables probing. Preserve unrecognized nonempty modes so initialization can report them.
  static Stage6GRuntimeProbeMode parse(const char *value) {
    if (!value || !*value) return Stage6GRuntimeProbeMode::Off;
    if (std::string(value)=="summary") return Stage6GRuntimeProbeMode::Summary;
    if (std::string(value)=="trace") return Stage6GRuntimeProbeMode::Trace;
    return Stage6GRuntimeProbeMode::Invalid;
  }
  const bool ida = flag("MARCO_RUNTIME_IDA_PROBE");
  const bool disableSwitch = flag("MARCO_STAGE6G_DISABLE_BASIS_SWITCH");
  const Stage6GRuntimeProbeMode stage6 = parse(std::getenv("MARCO_STAGE6G_RUNTIME_PROBE"));
  static const RuntimeDiagnosticsConfig &get() {
    static const RuntimeDiagnosticsConfig config;
    return config;
  }
};
static bool isRuntimeIDAProbeEnabled() { return RuntimeDiagnosticsConfig::get().ida; }
static bool isConstraintBasisSwitchDisabled() { return RuntimeDiagnosticsConfig::get().disableSwitch; }
static Stage6GRuntimeProbeMode getStage6GRuntimeProbeMode() {
  return RuntimeDiagnosticsConfig::get().stage6;
}
static bool isStage6GRuntimeProbeEnabled() {
  auto mode = getStage6GRuntimeProbeMode();
  return mode==Stage6GRuntimeProbeMode::Summary || mode==Stage6GRuntimeProbeMode::Trace;
}
