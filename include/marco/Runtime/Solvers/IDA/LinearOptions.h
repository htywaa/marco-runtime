// 中文：线性算法与局部消元是不同决策，单独选择预条件器不能改变闭包范围。
// English: Linear solver selection is independent of local elimination. A preconditioner cannot change the scope of the closure.
#pragma once

#include <optional>
#include <string_view>

namespace marco::runtime::sundials::ida {
// Process-level selection only. The solver captures the selected policy at
// initialization. No change to Options or generated model signatures.
// 进程只存用户请求值，实例初始化时冻结实际选择，不改变公开 Options 布局。
enum class LinearMethod { Automatic, KLU, GMRES, BiCGStab };
// 中文：直接积分可以独立选择消元方式，模型接口不随之变化。
// A separate policy for direct C2 integration, not an ABI extension.
enum class C2Linear { Automatic, Schur, Augmented };
std::optional<C2Linear> parseC2Linear(std::string_view);
C2Linear &c2Linear();
enum class C2Local { Automatic, Hierarchical, Monolithic };
std::optional<C2Local> parseC2Local(std::string_view);
C2Local &c2Local();
enum class Conditioning { None, Diagonal, Block, Incomplete };

struct LinearOptions {
  LinearMethod method = LinearMethod::Automatic;
  std::optional<Conditioning> preconditioner;
  static std::optional<LinearOptions> parse(std::string_view solver,
                                            std::string_view prep);
};
LinearOptions &linearOptions();
} // namespace marco::runtime::sundials::ida
