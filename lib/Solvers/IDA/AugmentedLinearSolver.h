// 中文：将局部线性化纳入 IDA 线性求解器，保留原 Schur 通路处理不适用的布局。
// English: Expose the local linearization through IDA's linear solver and retain the Schur path for ineligible layouts.
#pragma once
#ifdef SUNDIALS_ENABLE
#include "../BalancedKLU.h"
#include "AugmentedResponse.h"
#include "CallbackFrames.h"
#include "marco/Runtime/Solvers/IDA/Instance.h"
#include "marco/Runtime/Solvers/IDA/LinearOptions.h"

namespace marco::runtime::sundials::ida {

// Instance-owned direct linear solver. Only the outer Newton update crosses
// the SUNDIALS boundary. No setter, event or publication authority.
// 中文：只交付外层牛顿步，不把内层线性增量写回模型。
class AugmentedLinearSolver : private detail::BalancedKLU {
public:
  enum class Result { Schur, Ready, Invalid };
  static bool attach(IDAInstance &);
  static int initial(IDAInstance &, double, bool);
  static Result assemble(IDAInstance &, SUNMatrix, double time, double alpha);
  static Result verifyInitial(PublicationAffineExecution &, double,
                              const std::vector<double> &,
                              const std::function<int(bool)> &, const double *,
                              std::vector<double> &, std::vector<double> &);
  int pointMatrix(double, const std::function<bool()> &);
  static bool
  atLeastAsStrict(const std::vector<std::pair<sunindextype, double>> &,
                  const std::vector<double> &, const std::vector<uint8_t> &,
                  bool, double &);
  using detail::BalancedKLU::checkCorrection;
  ~AugmentedLinearSolver();

private:
  using Index = sunindextype;
  using Group = IDAInstance::ConstraintComponentExecutionRuntime;
  using Frame = IDAInstance::C2ReconstructionExecution;
  using Vector = std::vector<double>;
  using Bound = AugmentedResponse::Bound;
  explicit AugmentedLinearSolver(IDAInstance &owner);
  static SUNLinearSolver_ID identifier(SUNLinearSolver);
  static AugmentedLinearSolver &get(SUNLinearSolver);
  static int initialize(SUNLinearSolver);
  static int setup(SUNLinearSolver, SUNMatrix);
  static int solve(SUNLinearSolver, SUNMatrix, N_Vector, N_Vector, realtype);
  IDAInstance &x;
  SUNLinearSolver original = nullptr;
  C2Linear policy;
  sunindextype last = 0;
  bool prepared = false, active = false, disabled = false;
  uint64_t epoch = 0;
  const Frame *layout = nullptr;
  Index n = 0, m = 0;
  struct Direct {
    Index r, slot, out;
  };
  struct Local {
    Equation eq;
    std::vector<int64_t> at;
    uint64_t local;
    Index out;
  };
  struct External {
    uint64_t column, r;
    Index out;
  };
  std::vector<Direct> direct;
  std::vector<Local> local;
  CallbackFrames::Terms localJobs, exteriorJobs;
  std::vector<External> external;
  std::vector<Index> outerIndex, privateSlots;
  Bound bounds, response;
  AugmentedResponse comparison;
  N_Vector weights = nullptr;
  uint64_t jacobians = 0, solved = 0, rejected = 0, ordinary = 0;
  double worstBound = 0;
  const char *reason = "none";
  bool observing = false;
  const Vector *atPoint = nullptr;
  Vector provenScales;
  Result pattern(Group &, Frame &);
  Result prepare(double, double);
  Result decline(const char *, bool permanent = false);
  bool healthy(Group &, Frame &, const Vector &);
};
} // namespace marco::runtime::sundials::ida
#endif
