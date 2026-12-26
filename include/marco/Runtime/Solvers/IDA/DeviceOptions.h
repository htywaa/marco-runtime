// 中文：将设备请求与可用性检查分开，解析失败不能解释为自动选择。
// English: Keep backend parsing separate from availability checks. Invalid input must not select automatic routing.
#pragma once
#include <optional>
#include <string_view>

namespace marco::runtime::sundials::ida {
// CPU is always available. A forced device request must never run secretly on CPU.
// 显式设备请求缺少条件时清晰失败，不在 Options 中增加字段。
enum class Backend { CPU, Automatic, GPU };
inline std::optional<Backend> parseBackend(std::string_view s) {
  if (s == "cpu") return Backend::CPU;
  if (s == "gpu") return Backend::GPU;
  if (s == "auto") return Backend::Automatic;
  return std::nullopt;
}
Backend &backend();
} // namespace marco::runtime::sundials::ida
