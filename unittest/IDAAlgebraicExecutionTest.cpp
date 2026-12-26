#include "marco/Runtime/Solvers/IDA/Instance.h"
#include "marco/Runtime/Solvers/IDA/Options.h"
#include "marco/Runtime/Solvers/IDA/AlgebraicExecution.h"
#include "marco/Runtime/Multithreading/Options.h"
#include "gtest/gtest.h"
#include <cmath>
#include <cstring>
#include <stdexcept>

using namespace marco::runtime::sundials;
using namespace marco::runtime::sundials::ida;
namespace {
struct Model {
  double m{0}, heat{0}, scratch{9}, time{0};
  bool throwResidual{false}, failRestore{false}, singular{false}, timed{false};
  bool nonzeroAlpha{false};
  IDAInstance *instance{nullptr};
};
Model *current;
struct Guard {
  Options options = getOptions();
#ifdef THREADS_ENABLE
  decltype(marco::runtime::multithreading::multithreadingOptions()) threads =
      marco::runtime::multithreading::multithreadingOptions();
  unsigned savedThreads = threads.numOfThreads;
#endif
  Guard() {
    getOptions().relativeTolerance = getOptions().absoluteTolerance = 1e-11;
    getOptions().initialStepSize = 0;
    getOptions().equidistantTimeGrid = true;
#ifdef THREADS_ENABLE
    threads.numOfThreads = 1;
#endif
  }
  ~Guard() {
    getOptions() = options;
#ifdef THREADS_ENABLE
    threads.numOfThreads = savedThreads;
#endif
  }
};
struct AlgebraicVectors {
#if SUNDIALS_VERSION_MAJOR >= 6
  SUNContext context{nullptr};
#endif
  N_Vector values{nullptr};
  bool initialize(sunindextype size) {
#if SUNDIALS_VERSION_MAJOR >= 6
    if (SUNContext_Create(nullptr, &context) != 0) return false;
    values = N_VNew_Serial(size, context);
#else
    values = N_VNew_Serial(size);
#endif
    return values != nullptr;
  }
  ~AlgebraicVectors() {
    if (values) N_VDestroy(values);
#if SUNDIALS_VERSION_MAJOR >= 6
    if (context) SUNContext_Free(&context);
#endif
  }
};
double getM(const uint64_t *) { return current->m; }
double getH(const uint64_t *) { return current->heat; }
void setM(double value, const uint64_t *) { current->m=value; }
void setH(double value, const uint64_t *) { current->heat=value; }
void access(const int64_t *, uint64_t *out) { out[0]=0; }
double slope() {
  return current->timed ? current->scratch : (current->m >= 0 ? 2 : 3);
}
double residualM(double time, const int64_t *) {
  if (current->throwResidual && time >= .2) {
    current->scratch = 777;
    throw std::runtime_error("injected algebraic callback");
  }
  return (current->timed ? 1+time : time-15)-slope()*current->m;
}
double residualH(double, const int64_t *) {
  return current->heat - (current->m>=0 ? 5 : 7)*current->m;
}
double jMM(double, const int64_t *, const uint64_t *, double alpha,
           uint64_t, const uint64_t *) {
  current->nonzeroAlpha |= alpha != 0;
  return current->singular ? 0 : -slope();
}
double jHM(double, const int64_t *, const uint64_t *, double alpha,
           uint64_t, const uint64_t *) {
  current->nonzeroAlpha |= alpha != 0;
  return -(current->m>=0 ? 5 : 7);
}
double jHH(double, const int64_t *, const uint64_t *, double,
           uint64_t, const uint64_t *) { return current->singular ? 0 : 1; }
int32_t save(void *context, uint8_t *out, uint64_t bytes) {
  auto &model=*static_cast<Model *>(context);
  if (bytes!=3*sizeof(double)) return -1;
  double values[]{model.m,model.heat,model.scratch};
  std::memcpy(out,values,bytes);
  return 0;
}
int32_t restore(void *context, const uint8_t *in, uint64_t bytes) {
  auto &model=*static_cast<Model *>(context);
  if (bytes!=3*sizeof(double) || model.failRestore) return -1;
  double values[3];
  std::memcpy(values,in,bytes);
  model.m=values[0]; model.heat=values[1]; model.scratch=values[2];
  return 0;
}
int32_t setTime(void *context, double time) {
  static_cast<Model *>(context)->time=time;
  return 0;
}
int32_t update(void *context, double time) {
  auto &model=*static_cast<Model *>(context);
  model.time=time;
  if (model.timed)
    model.scratch=model.instance->modelEventTruthV1(0,0,time<=.5) ? 1 : 2;
  return 0;
}
int32_t root(void *, double time, const int64_t *, double *gap, uint8_t *active) {
  *gap=time-.5; *active=1; return 0;
}
void setup(IDAInstance &instance, Model &model, double end, double step) {
  current=&model; model.instance=&instance;
  instance.setStartTime(0); instance.setEndTime(end); instance.setTimeStep(step);
  uint64_t dims[]{1}; int64_t domain[]{0,1};
  auto m=instance.addAlgebraicVariable(1,dims,getM,setM,"flow");
  auto h=instance.addAlgebraicVariable(1,dims,getH,setH,"enthalpy flow");
  auto e=instance.addEquation(domain,1,"implicit flow");
  auto f=instance.addEquation(domain,1,"enthalpy");
  instance.addVariableAccess(e,m,access);
  instance.addVariableAccess(f,m,access); instance.addVariableAccess(f,h,access);
  instance.setResidualFunction(e,residualM); instance.setResidualFunction(f,residualH);
  uint64_t seed=1;
  instance.addJacobianFunction(e,m,jMM,0,&seed);
  instance.addJacobianFunction(f,m,jHM,0,&seed);
  instance.addJacobianFunction(f,h,jHH,0,&seed);
  ModelEventFamilyV1 family{sizeof(ModelEventFamilyV1),ModelRelationV1::LessEqual,
      0,nullptr,0,1,.5,root};
  ModelEventsV1 description{1,sizeof(ModelEventsV1),model.timed?1u:0u,
      model.timed?&family:nullptr,&model,3*sizeof(double),save,restore,update,setTime};
  instance.setModelEventsV1(&description);
}
}

TEST(IDAAlgebraicExecution, DefaultStartAndBothFlowSignsIncludingZero) {
  Guard guard;
  for (double tolerance : {1e-10,1e-11}) {
    getOptions().relativeTolerance=getOptions().absoluteTolerance=tolerance;
    Model model; IDAInstance instance;
    setup(instance,model,31,.1);
    ASSERT_TRUE(instance.calcIC());
    for (unsigned i=1;i<=310;++i) {
      ASSERT_TRUE(instance.step()) << i;
      double time=instance.getCurrentTime();
      double m=(time-15)/(time>=15?2:3);
      EXPECT_NEAR(model.m,m,1e-10);
      EXPECT_NEAR(model.heat,(m>=0?5:7)*m,1e-10);
    }
    EXPECT_FALSE(model.nonzeroAlpha);
  }
}

TEST(IDAAlgebraicExecution, TimeEventAllowsAlgebraicJumpAndKeepsOutputGrid) {
  Guard guard;
  Model model; model.timed=true; IDAInstance instance;
  setup(instance,model,1,.37);
  ASSERT_TRUE(instance.calcIC());
  for (double time : {.37,.74,1.0}) {
    ASSERT_TRUE(instance.step());
    EXPECT_DOUBLE_EQ(instance.getCurrentTime(),time);
    EXPECT_NEAR(model.m,(1+time)/(time<=.5?1:2),1e-10);
    EXPECT_NEAR(model.heat,5*model.m,1e-10);
  }
}

TEST(IDAAlgebraicExecution, CallbackFailureRestoresOpaqueArraysAndTimeWithoutEvents) {
  Guard guard;
  Model model; IDAInstance instance;
  setup(instance,model,1,.1);
  ASSERT_TRUE(instance.calcIC()); ASSERT_TRUE(instance.step());
  double m=model.m, h=model.heat, scratch=model.scratch;
  model.throwResidual=true;
  EXPECT_FALSE(instance.step());
  EXPECT_DOUBLE_EQ(model.m,m); EXPECT_DOUBLE_EQ(model.heat,h);
  EXPECT_DOUBLE_EQ(model.scratch,scratch);
  EXPECT_DOUBLE_EQ(model.time,.1); EXPECT_DOUBLE_EQ(instance.getCurrentTime(),.1);
  model.throwResidual=false;
  EXPECT_TRUE(instance.step());
  EXPECT_DOUBLE_EQ(instance.getCurrentTime(),.2);
}

TEST(IDAAlgebraicExecution, FailedRestoreIsFailStopAndSingularJacobianIsRejected) {
  Guard guard;
  Model model; IDAInstance instance;
  setup(instance,model,1,.1);
  ASSERT_TRUE(instance.calcIC());
  model.singular=true;
  EXPECT_FALSE(instance.step());
  EXPECT_DOUBLE_EQ(instance.getCurrentTime(),0);
  model.singular=false; model.failRestore=true; model.throwResidual=true;
  ASSERT_TRUE(instance.step());
  EXPECT_FALSE(instance.step()); EXPECT_FALSE(instance.step());
}

TEST(IDAAlgebraicExecution, RepeatedRoundedRootUsesFreshAccuracyAtTheSameTime) {
  // 中文：两个非奇异线性分支有不可精确表示的根。同刻重复验收仍须
  // 新鲜求F/J；随后改变同刻输入，证明没有按时间复用旧数值。
  // Two nonsingular branches have a nonrepresentable root. Repeated checks
  // must stay fresh; a changed input at the same time must produce a new root.
  AlgebraicVectors storage;
  ASSERT_TRUE(storage.initialize(2));
  auto *data = N_VGetArrayPointer(storage.values);
  data[0] = 1; data[1] = 0;
  double offset = 0;
  bool fail = false;
  unsigned jacobianCalls = 0;
  AlgebraicExecution execution({2,4,3.3e-16,3.3e-16,100,true,true},
      [&](double time, N_Vector values, N_Vector residuals) {
        if (fail) return -1;
        const auto *x = N_VGetArrayPointer(values);
        auto *f = N_VGetArrayPointer(residuals);
        const bool after = time >= .05;
        f[0] = (after ? 2 : 1)*x[0] + x[1] - (time+1+offset);
        f[1] = x[0] - (after ? 3 : 1)*x[1] - (after ? 2 : 1);
        return 0;
      },
      [&](double time, N_Vector, N_Vector, SUNMatrix matrix) {
        ++jacobianCalls;
        auto *ptr = SUNSparseMatrix_IndexPointers(matrix);
        auto *idx = SUNSparseMatrix_IndexValues(matrix);
        auto *j = SUNSparseMatrix_Data(matrix);
        ptr[0]=0; ptr[1]=2; ptr[2]=4;
        idx[0]=0; idx[1]=1; idx[2]=0; idx[3]=1;
        j[0]=time>=.05?2:1; j[1]=1;
        j[2]=1; j[3]=time>=.05?-3:-1;
        return 0;
      }, {1,1}, {1e-13,1e-13}, 1e-13);
  ASSERT_TRUE(execution.solve(0, storage.values)) << execution.error();
  ASSERT_TRUE(execution.solve(.025, storage.values)) << execution.error();
  ASSERT_TRUE(execution.solve(.05, storage.values)) << execution.error();
  const unsigned before = jacobianCalls;
  ASSERT_TRUE(execution.solve(.05, storage.values)) << execution.error();
  EXPECT_GT(jacobianCalls, before);
  EXPECT_LE(execution.maximumResidual(),3.3e-16);
  EXPECT_LE(execution.maximumCorrection(),1);
  EXPECT_NEAR(data[0],(3*.05+5)/7,2e-16);
  EXPECT_NEAR(data[1],(.05-3)/7,2e-16);
  offset = .2;
  ASSERT_TRUE(execution.solve(.05, storage.values)) << execution.error();
  EXPECT_NEAR(data[0],(3*(.05+offset)+5)/7,2e-16);
  EXPECT_NEAR(data[1],(.05+offset-3)/7,2e-16);
  const double x=data[0], y=data[1];
  fail = true;
  EXPECT_FALSE(execution.solve(.05, storage.values));
  EXPECT_DOUBLE_EQ(data[0],x); EXPECT_DOUBLE_EQ(data[1],y);
}

TEST(IDAAlgebraicExecution, UncertifiedOldPivotDoesNotRejectAnInvertibleBranch) {
  // 中文：两个活动矩阵的行列式均为1，但切换后旧KLU pivot可能不能
  // refactor。可选前检不能拒绝整个系统；原求解后仍需新鲜F/J认证。
  // Both active matrices have determinant one, although the old KLU pivots
  // may not refactor after switching. Optional pre-certification must not
  // reject the system; fresh post-solve F/J certification is still required.
  for (bool commonRoot : {false, true}) {
    AlgebraicVectors storage;
    ASSERT_TRUE(storage.initialize(4));
    N_VConst(0, storage.values);
    AlgebraicExecution execution({4,16,3.3e-16,3.3e-16,100,true,true},
        [&](double time, N_Vector values, N_Vector residuals) {
          const auto *x=N_VGetArrayPointer(values);
          auto *f=N_VGetArrayPointer(residuals);
          const unsigned selected=time<.05?0:2;
          f[0]=x[selected]-(commonRoot?.5:time*time);
          f[1]=x[selected+1]-(commonRoot?.5:time*time+1);
          f[2]=(commonRoot?1:time+1)-x[0]-x[2];
          f[3]=(commonRoot?1:time+2)-x[1]-x[3];
          return 0;
        },
        [&](double time, N_Vector, N_Vector, SUNMatrix matrix) {
          auto *ptr=SUNSparseMatrix_IndexPointers(matrix);
          auto *idx=SUNSparseMatrix_IndexValues(matrix);
          auto *j=SUNSparseMatrix_Data(matrix);
          sunindextype offsets[]{0,4,8,10,12};
          sunindextype columns[]{0,1,2,3,0,1,2,3,0,2,1,3};
          for (unsigned i=0;i<5;++i) ptr[i]=offsets[i];
          for (unsigned i=0;i<12;++i) { idx[i]=columns[i]; j[i]=0; }
          j[time<.05?0:2]=1;
          j[time<.05?5:7]=1;
          for (unsigned i=8;i<12;++i) j[i]=-1;
          return 0;
        },{1,1,1,1},{1e-13,1e-13,1e-13,1e-13},1e-13);
    for (double time : {0.,.025,.05,.05,.075}) {
      ASSERT_TRUE(execution.solve(time,storage.values)) << execution.error();
      const auto *x=N_VGetArrayPointer(storage.values);
      const double r0=commonRoot?.5:time*time;
      const double r1=commonRoot?.5:time*time+1;
      const double u0=commonRoot?1:time+1;
      const double u1=commonRoot?1:time+2;
      EXPECT_NEAR(x[time<.05?0:2],r0,1e-13);
      EXPECT_NEAR(x[time<.05?1:3],r1,1e-13);
      EXPECT_NEAR(x[0]+x[2],u0,1e-13);
      EXPECT_NEAR(x[1]+x[3],u1,1e-13);
      EXPECT_LE(execution.maximumResidual(),3.3e-16);
      EXPECT_LE(execution.maximumCorrection(),1);
    }
  }
}

TEST(IDAAlgebraicExecution, ResidualScalesBelongToTheActiveSolve) {
  // 中文：首支单变量行与后支双变量行共用同一nominal身份。初始化行尺度
  // 不能永久绑定给后续不同的残差行；原残差和解修正阈值保持不变。
  // A one-variable row becomes a two-variable row with the same nominal
  // identities. Initial row scales cannot qualify different active rows.
  AlgebraicVectors storage;
  ASSERT_TRUE(storage.initialize(2));
  auto *data = N_VGetArrayPointer(storage.values);
  data[0] = 0;
  data[1] = 21;
  bool inconsistent = false;
  AlgebraicExecution execution({2,4,3.3e-16,3.3e-16,100,true,true},
      [&](double time, N_Vector values, N_Vector residuals) {
        const auto *x = N_VGetArrayPointer(values);
        auto *f = N_VGetArrayPointer(residuals);
        f[0] = time < .07 ? time*time - x[0]
                         : (3+2*time) - (x[0]-x[1]);
        f[1] = inconsistent ? f[0]+1 : (21+time) - (x[0]+x[1]);
        return 0;
      },
      [&](double time, N_Vector, N_Vector, SUNMatrix matrix) {
        auto *ptr = SUNSparseMatrix_IndexPointers(matrix);
        auto *idx = SUNSparseMatrix_IndexValues(matrix);
        auto *j = SUNSparseMatrix_Data(matrix);
        ptr[0]=0; ptr[1]=2; ptr[2]=4;
        idx[0]=0; idx[1]=1; idx[2]=0; idx[3]=1;
        j[0]=-1; j[1]=time<.07?0:1;
        j[2]=-1; j[3]=inconsistent?j[1]:-1;
        return 0;
      }, {1,21}, {1e-13,1e-13}, 1e-13);
  for (double time : {0.,.025,.07,.07,.1}) {
    ASSERT_TRUE(execution.solve(time,storage.values)) << execution.error();
    const double expected = time<.07 ? time*time : (24+3*time)/2;
    EXPECT_NEAR(data[0],expected,5e-15);
    EXPECT_NEAR(data[1],21+time-expected,5e-15);
    EXPECT_LE(execution.maximumResidual(),3.3e-16);
    EXPECT_LE(execution.maximumCorrection(),1);
  }
  const double x=data[0], y=data[1];
  inconsistent=true;
  EXPECT_FALSE(execution.solve(.1,storage.values));
  EXPECT_DOUBLE_EQ(data[0],x);
  EXPECT_DOUBLE_EQ(data[1],y);
}
