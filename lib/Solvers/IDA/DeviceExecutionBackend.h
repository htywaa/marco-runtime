#pragma once
#include "DeviceField.h"
#include <memory>
#include <string>
#include <vector>

namespace marco::runtime::sundials::ida {
class IDAInstance;

// One owner per solver, no device objects in the model or the public ABI.
// The only downloads are candidate outputs. A rejected point is never committed.
// 实例独占设备数据，只在输出门下载临时值。失败不提交，也不偷切主机求解。
class DeviceExecutionBackend {
public:
  virtual ~DeviceExecutionBackend() = default;
  // 中文：区分配置准入、数值准备和时间推进，不能以设备存在代替模型准入。
  // English: Separate policy admission, numerical setup and time advancement. Device availability alone cannot qualify a model.
  static bool admit(IDAInstance &x);
  static bool prepare(IDAInstance &x);
  static bool advance(IDAInstance &x, double time);
  static bool compiled() noexcept;
  static bool eligible(uint64_t n, bool requested) noexcept;

protected:
  virtual void acquire() = 0;
  virtual bool start(const DeviceField &, const double *, double, double,
                     double, std::string &) = 0;
  virtual bool output(double, double, double *, double *, std::string &) = 0;
  static std::shared_ptr<DeviceExecutionBackend> create();

private:
  bool ready = true;
  static const char *unsupported(IDAInstance &x);
  static bool extract(IDAInstance &x, DeviceField &field);
};
} // namespace marco::runtime::sundials::ida
