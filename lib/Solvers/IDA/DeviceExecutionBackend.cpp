// 中文：设备路径只接收已证的完整单场。提取系数后仍用主机原残差核验输出。
// English: Admit only a certified whole field to device execution. Check outputs against the original host residual even after coefficient extraction.
#ifdef SUNDIALS_ENABLE
#include "DeviceExecutionBackend.h"
#include "FixedTimeExecution.h"
#include "StructuredInvocation.h"
#include "marco/Runtime/Simulation/Options.h"
#include "marco/Runtime/Solvers/IDA/DeviceOptions.h"
#include "marco/Runtime/Solvers/IDA/Instance.h"
#include "marco/Runtime/Solvers/IDA/LinearOptions.h"
#include "marco/Runtime/Solvers/IDA/Options.h"
#include <cfenv>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace marco::runtime::sundials::ida {
namespace {
struct Work {
  N_Vector y{}, yp{}, f{};
  explicit Work(N_Vector shape)
      : y(N_VClone(shape)), yp(N_VClone(shape)), f(N_VClone(shape)) {}
  ~Work() {
    if (f) N_VDestroy(f);
    if (yp) N_VDestroy(yp);
    if (y) N_VDestroy(y);
  }
  Work(const Work &)=delete;
  explicit operator bool() const noexcept { return y && yp && f; }
};
bool fail(const std::string &s) {
  std::cerr << "[IDA] GPU backend: " << s << '\n';
  return false;
}
template<class F> struct Restore {
  F f;
  ~Restore() { f(); }
};
template<class F> Restore(F)->Restore<F>;
bool trace() { return marco::runtime::simulation::getOptions().profiling; }
} // namespace

#ifndef MARCO_DEVICE_PTX
std::shared_ptr<DeviceExecutionBackend> DeviceExecutionBackend::create() {
  return {};
}
#endif
bool DeviceExecutionBackend::compiled() noexcept {
#ifdef MARCO_DEVICE_PTX
  return true;
#else
  return false;
#endif
}

bool DeviceExecutionBackend::eligible(uint64_t n,bool requested) noexcept {
  // First size with end-to-end wins in both orders on SM75. An explicit
  // request still needs all semantic, storage and physical checks.
  // 两个次序同向的首个实测规模。显式请求不能豁免后续结构与误差核验。
  return n>0 && n<=(1u<<19) && (requested || n>=(1u<<15));
}

// 中文：驻留求解不执行事件迭代或换基，必须在接管前排除这些义务。
// English: The resident solver cannot process events or change bases. Exclude both before handing it the state.
const char *DeviceExecutionBackend::unsupported(IDAInstance &x) {
  if (!compiled()) return "runtime built without device kernels";
  const Options defaults{};
  const auto &o=getOptions();
  if (linearOptions().method!=LinearMethod::Automatic ||
      linearOptions().preconditioner.has_value() ||
      outputMode()!=OutputMode::Strict || forceFullPublication() ||
      !getOptions().equidistantTimeGrid || !(x.timeStep>0) ||
      getOptions().initialStepSize || getOptions().minStepSize ||
      o.maxStepSize || o.publicationFunctionNormTolerance ||
      o.maxNonlinIters!=defaults.maxNonlinIters || o.printJacobian ||
      o.maxConvFails!=defaults.maxConvFails ||
      o.maxErrTestFails!=defaults.maxErrTestFails ||
      o.nonlinConvCoef!=defaults.nonlinConvCoef || std::fegetround()!=FE_TONEAREST)
    return "requires a strict equidistant grid, round-to-nearest and default IDA solver policy";
  const uint64_t n=x.scalarVariablesNumber;
  if (!eligible(n,true) || x.scalarEquationsNumber!=n ||
      x.modelEvents.isConfigured() || !x.constraintComponents.empty() ||
      !x.constraintComponentExecutions.empty() || !x.constraintStateSets.empty() ||
      !x.constraintExecutionEpochs.empty() || x.pendingBasisSwitch ||
      x.evaluatingBasisCandidate || x.basisEpoch ||
      !x.fixedTimeExecution || x.fixedTimeExecution->integrationCorrector ||
      !x.structuredFrame || x.variablesDimensions.size()!=1 ||
      x.stateVariablesMapping.size()!=1 || x.stateVariablesMapping.begin()->first!=0 ||
      x.equationOffsets.empty() || x.equationOffsets.front() ||
      x.directFamilies.size()!=1 || x.directFamilies.front().equation ||
      x.directFamilies.front().rows!=n || !x.batchPreparedAcrossFamilies ||
      x.batchResidualFunctions.size()!=1 || !x.batchResidualFunctions[0].function ||
      x.batchResidualFunctions[0].count!=n ||
      x.batchJacobianFunctions.size()!=1 || !x.batchJacobianFunctions[0].enabled ||
      !x.batchJacobianFunctions[0].pureTangent || !x.batchJacobianFunctions[0].function ||
      x.batchJacobianFunctions[0].count!=n || x.jacobianMatrixData.size()!=n ||
      !x.sparseMatrix)
    return "requires one certified complete field, no events, C2, algebraic rows or basis changes";
  return nullptr;
}

bool DeviceExecutionBackend::admit(IDAInstance &x) {
  if (backend()==Backend::GPU)
    if (const char *reason=unsupported(x)) return fail(reason);
  return true;
}

// An admission sample alone can never prove a polynomial. First acquire the
// terminal proof, then use the registered F and analytic AD on that exact box.
// 首先取得真实原行的结构证明。零、一两次代入只用于已证多项式取系数。
bool DeviceExecutionBackend::extract(IDAInstance &x, DeviceField &m) {
  auto &frame=*x.structuredFrame;
  const auto n=x.scalarVariablesNumber;
  if (frame.capture || !x.chargeRequiredPreparation(16*n,128*n+65536))
    return false;
  Work w(x.variablesVector);
  if (!w) return false;
  Restore rollback{[&] {
    frame.capture=nullptr;
    x.copyVariablesIntoMARCO(x.variablesVector,x.derivativesVector);
  }};
  frame.capture=&m.proof;
  if (x.residualFunction(x.startTime,x.variablesVector,x.derivativesVector,w.f,&x))
    return false;
  frame.capture=nullptr;
  const auto &shape=x.variablesDimensions[0];
  if (shape.rank()>3 ||
      !m.proof.matches(std::vector<uint64_t>(shape.begin(),shape.end())))
    return fail("no terminal certificate; use -Xmarco -ida-device-range on a supported residual");
  size_t width=0;
  for (const auto &row:x.jacobianMatrixData) width=std::max(width,row.size());
  if (width<1 || width>32 || n*width>(1<<23) ||
      !x.chargeRequiredPreparation(n*(128+width*64),n*(1536+width*64)+1048576) ||
      !m.allocate(int(n),int(width))) return false;

  N_VConst(0.,w.y);
  N_VConst(0.,w.yp);
  auto residual=[&](double t) { return x.residualFunction(t,w.y,w.yp,w.f,&x)==0; };
  auto read=[&](double t,std::vector<double> &v) {
    if (!residual(t)) return false;
    std::copy_n(N_VGetArrayPointer(w.f),n,v.begin());
    return true;
  };
  if (!read(0.,m.c) || !read(1.,m.d)) return false;
  for (int i=0;i<m.n;++i) m.d[i]-=m.c[i];
  for (unsigned pass=0;pass<3;++pass) {
    // J(0,0) = A, J(1,0) = A+2B, J(0,1) = A-I.
    // 第三个参数方向独立检查列顺序及单位率块。
    N_VConst(pass==1 ? 1. : 0.,w.y);
    if (!residual(0.) ||
        x.jacobianMatrix(0.,pass==2 ? 1. : 0.,w.y,w.yp,w.f,x.sparseMatrix,
                         &x,nullptr,nullptr,nullptr)) return false;
    for (int i=0;i<m.n;++i) {
      int next=1;
      sunindextype prior=-1;
      bool diagonal=false;
      for (const auto &[col,v]:x.jacobianMatrixData[i]) {
        if (!std::isfinite(v) || col<=prior || col>=m.n) return false;
        prior=col;
        int s=col==i?0:next++;
        if (s>=m.width) return false;
        diagonal|=col==i;
        const int k=s*m.n+i;
        if (!pass) { m.col[k]=int(col); m.a[k]=v; }
        else if (m.col[k]!=col) return false;
        else if (pass==1) m.q[k]=0.5*(v-m.a[k]);
        else if (v!=m.a[k]-double(col==i)) return false;
      }
      if (!diagonal) return false;
    }
  }
  if (!m.complete()) return false;
  double defect=0;
  auto verify=[&](double time) {
    return residual(time) && m.validate(time,N_VGetArrayPointer(w.y),
        N_VGetArrayPointer(w.yp),N_VGetArrayPointer(w.f),defect);
  };
  for(int i=0;i<m.n;++i) {
    N_VGetArrayPointer(w.y)[i]=(i*13%67-33)*0.015625;
    N_VGetArrayPointer(w.yp)[i]=0.125+double(i)/1048576.;
  }
  if (!verify(0.375)) return false;
  N_VScale(1.,x.variablesVector,w.y);
  N_VScale(1.,x.derivativesVector,w.yp);
  if (!verify(x.startTime)) return false;
  m.pack();
  if (trace())
    std::cerr<<"[ida-device] proof=1 n="<<m.n<<" width="<<width
             <<" packed="<<m.width<<" nnz="<<x.nonZeroValuesNumber<<" scaled="<<defect<<'\n';
  return true;
}

bool DeviceExecutionBackend::prepare(IDAInstance &x) try {
  const bool required=backend()==Backend::GPU;
  if (backend()==Backend::CPU) return true;
  const auto n=x.scalarVariablesNumber;
  if (!required && (!eligible(n,false) || !x.structuredFrame ||
                     !x.structuredFrame->terminalSeen || x.nonZeroValuesNumber<6*n))
    return true;
  if (const char *reason=unsupported(x)) return required?fail(reason):true;
  if (x.fixedTimeExecution->device) return fail("duplicate device binding");

  // A missing driver is an ordinary CPU choice in auto. This decision is
  // final before any change to the generation budget, state or solver.
  // 缺驱动时自动保留 CPU。模型尚未被探查，既有预算、状态和求解器未变化。
  auto engine=create();
  if (!engine) return required?fail("no device backend"):true;
  try {
    engine->acquire();
  } catch(const std::exception &e) {
    if (required) return fail(e.what());
    if (trace()) std::cerr<<"[ida-device] route=cpu reason="<<e.what()<<'\n';
    return true;
  }
  DeviceField field;
  if (!extract(x,field)) return fail("coefficient extraction or original F/J validation failed");
  std::string why;
  if (!engine->start(field,N_VGetArrayPointer(x.variablesVector),
                             x.startTime,getOptions().relativeTolerance,
                             getOptions().absoluteTolerance,why))
    return fail("device preparation failed: "+why);
  x.fixedTimeExecution->device=std::move(engine);
  return true;
} catch(const std::exception &e) { return fail(e.what()); }

bool DeviceExecutionBackend::advance(IDAInstance &x,double time) try {
  auto &engine=x.fixedTimeExecution->device;
  if (!engine || !engine->ready || backend()==Backend::CPU || unsupported(x) ||
      !(time>x.currentTime) || !std::isfinite(time)) return fail("invalidated device lease");
  // A failed solve invalidates this lease, including errors detected after
  // download. Never continue with a device state ahead of the last output.
  // 一旦本次推进失败，不得拿已前移的设备状态再次试算。
  engine->ready=false;
  const int n=int(x.scalarVariablesNumber);
  Work w(x.variablesVector);
  if (!w) return fail("output allocation failed");
  std::string why;
  auto *y=N_VGetArrayPointer(w.y), *yp=N_VGetArrayPointer(w.yp);
  if (!engine->output(x.currentTime,time,y,yp,why))
    return fail("output rejected before publication: "+why);
  Restore restore{[&]{x.copyVariablesIntoMARCO(x.variablesVector,x.derivativesVector);}};
  for(int i=0;i<n;++i)
    if (!std::isfinite(y[i]) || !std::isfinite(yp[i])) return fail("nonfinite state");
  if (x.residualFunction(time,w.y,w.yp,w.f,&x)) return fail("original F rejected point");
  double maxF=0;
  for(int i=0;i<n;++i) {
    double r=N_VGetArrayPointer(w.f)[i];
    if (!std::isfinite(r) || std::abs(r)>1.e-10)
      return fail("original row defect exceeds 1e-10");
    maxF=std::max(maxF,std::abs(r));
  }
  N_VScale(1.,w.y,x.variablesVector);
  N_VScale(1.,w.yp,x.derivativesVector);
  engine->ready=true;
  x.currentTime=time;
  ++x.stepsNumber;
  if (trace()) std::cerr<<"[ida-device] output="<<time<<" originalF="<<maxF<<'\n';
  return true;
} catch(const std::exception &e) { return fail(e.what()); }
} // namespace marco::runtime::sundials::ida
#endif
