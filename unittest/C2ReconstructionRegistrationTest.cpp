#include "marco/Runtime/Solvers/IDA/Instance.h"
#include "marco/Runtime/Solvers/IDA/Options.h"
#include "marco/Runtime/Multithreading/Options.h"
#include "marco/Runtime/Solvers/KINSOL/Instance.h"
#include "gtest/gtest.h"
#include <array>
#include <cmath>
#include <stdexcept>
#include <type_traits>

using namespace marco::runtime::sundials::ida;
namespace {
// 中文：只验证真实注册绑定的防御门；不是正常Modelica入口产品资格。
// These are registration defenses, not normal Modelica product qualification.
double r=1.85e15,s=1.85,w=1.15,q=.7,dq=-.69815;
double eta=0;
bool failDefinition=false;
struct OptionsGuard {
  Options options=getOptions();
  double originalEta=eta;
#ifdef THREADS_ENABLE
  marco::runtime::multithreading::MultithreadingOptions threads=
      marco::runtime::multithreading::multithreadingOptions();
#endif
  ~OptionsGuard() {
    getOptions()=options;
    eta=originalEta;
#ifdef THREADS_ENABLE
    marco::runtime::multithreading::multithreadingOptions()=threads;
#endif
  }
};
double getQ(const uint64_t *) {return q;}
double getDQ(const uint64_t *) {return dq;}
void setQ(double v,const uint64_t *) {q=v;}
void setDQ(double v,const uint64_t *) {dq=v;}
double getR(const uint64_t *) {return r;}
double getS(const uint64_t *) {return s;}
double getW(const uint64_t *) {return w;}
void setR(double v,const uint64_t *) {r=v;}
void setS(double v,const uint64_t *) {s=v;}
void setW(double v,const uint64_t *) {w=v;}
void scalar(const int64_t *,uint64_t *out) {out[0]=0;}
void badIndex(const int64_t *,uint64_t *out) {out[0]=1;}
void throwing(const int64_t *,uint64_t *) {throw std::runtime_error("map witness");}
double fr(double,const int64_t *) {return 1e15*(w+q+eta*dq)-r;}
double fs(double,const int64_t *) {return r/1e15-s;}
double fw(double,const int64_t *) {return 3-w-s;}
double fq(double,const int64_t *) {return dq+q-.001*s;}
double jq(double,const int64_t *,const uint64_t *,double alpha,uint64_t,const uint64_t *) {return 1+alpha;}
double js(double,const int64_t *,const uint64_t *,double,uint64_t,const uint64_t *) {return -.001;}
double negative(double,const int64_t *,const uint64_t *,double,uint64_t,const uint64_t *) {return -1;}
double large(double,const int64_t *,const uint64_t *,double,uint64_t,const uint64_t *) {return 1e15;}
double small(double,const int64_t *,const uint64_t *,double,uint64_t,const uint64_t *) {return 1e-15;}
double external(double,const int64_t *,const uint64_t *,double alpha,uint64_t,const uint64_t *) {
  return 1e15*(1+eta*alpha);
}
double pfr(void *,double,const double *z,const int64_t *) {return 1e15*(z[0]+q+eta*dq)-z[1];}
double pfs(void *,double,const double *z,const int64_t *) {return z[1]/1e15-z[2];}
double pfw(void *,double,const double *z,const int64_t *) {return 3-z[0]-z[2];}
double pj(void *,double,const double *,const int64_t *,const uint64_t *,double,uint64_t,const uint64_t *) {return -1;}
double plarge(void *,double,const double *,const int64_t *,const uint64_t *,double,uint64_t,const uint64_t *) {return 1e15;}
double psmall(void *,double,const double *,const int64_t *,const uint64_t *,double,uint64_t,const uint64_t *) {return 1e-15;}
double dr(void *,double,const double *z,const uint64_t *) {
  if(failDefinition) throw std::runtime_error("private definition witness");
  return 1e15*(z[0]+q+eta*dq);
}
double ds(void *,double,const double *z,const uint64_t *) {return z[1]/1e15;}

struct Fixture {
  IDAInstance instance;
  std::array<MarcoC2VariableV2,3> variables;
  std::array<MarcoC2EquationV2,3> equations;
  std::array<MarcoC2JacobianV2,6> jacobians;
  std::array<MarcoC2DefinitionV2,2> definitions;
  MarcoC2KernelV2 descriptor{};
  explicit Fixture(const char *firstRole="auxiliary_support",bool withChart=true,bool withEpoch=true,
                   bool semanticSupport=true,bool stateLast=false) {
    uint64_t one[]={1}; int64_t range[]={0,1};
    uint64_t vq=0;
    if (!stateLast) vq=instance.addStateVariable(1,one,getQ,setQ,getDQ,setDQ,"q");
    auto vr=instance.addAlgebraicVariable(1,one,getR,setR,"r");
    auto vs=instance.addAlgebraicVariable(1,one,getS,setS,"s");
    auto vw=instance.addAlgebraicVariable(1,one,getW,setW,"w");
    if (stateLast) vq=instance.addStateVariable(1,one,getQ,setQ,getDQ,setDQ,"q");
    auto er=instance.addEquation(range,1,"r=scale*w");
    auto es=instance.addEquation(range,1,"s=r/scale");
    auto ew=instance.addEquation(range,1,"w+s=3");
    auto eq=instance.addEquation(range,1,"der(q)+q-.001*s=0");
    instance.setResidualFunction(er,fr); instance.setResidualFunction(es,fs);
    instance.setResidualFunction(ew,fw);
    instance.setResidualFunction(eq,fq);
    instance.addVariableAccess(er,vr,scalar); instance.addVariableAccess(er,vw,scalar);
    instance.addVariableAccess(es,vr,scalar); instance.addVariableAccess(es,vs,scalar);
    instance.addVariableAccess(ew,vw,scalar); instance.addVariableAccess(ew,vs,scalar);
    instance.addVariableAccess(er,vq,scalar);
    instance.addVariableAccess(eq,vq,scalar); instance.addVariableAccess(eq,vs,scalar);
    instance.addJacobianFunction(er,vr,negative,0,nullptr);
    instance.addJacobianFunction(er,vw,large,0,nullptr);
    instance.addJacobianFunction(es,vr,small,0,nullptr);
    instance.addJacobianFunction(es,vs,negative,0,nullptr);
    instance.addJacobianFunction(ew,vw,negative,0,nullptr);
    instance.addJacobianFunction(ew,vs,negative,0,nullptr);
    instance.addJacobianFunction(er,vq,external,0,nullptr);
    instance.addJacobianFunction(eq,vq,jq,0,nullptr);
    instance.addJacobianFunction(eq,vs,js,0,nullptr);
    instance.registerConstraintComponent(7);
    instance.registerConstraintComponentRoleOwnership(7,"position",withChart?1:0,withChart?1:0);
    unsigned support=semanticSupport?(withChart?2:3):0;
    instance.registerConstraintComponentRoleOwnership(7,"auxiliary_support",support,support);
    if (withEpoch) {
      instance.registerConstraintExecutionEpoch(17,10,true,"active",0,0,0);
      instance.registerConstraintExecutionEpochGroup(17,10,31,"constraint","implicit_closure",0,0,0,3,3);
      instance.registerConstraintExecutionEpochGroupMember(17,10,31,7);
    } else {
      instance.registerSolverExecutionGroup(31,"constraint","implicit_closure",0);
      instance.registerSolverExecutionGroupCertificate(31,0,0,3,3);
      instance.registerSolverExecutionGroupMember(31,7);
      instance.enableConstraintComponentExecution(31);
    }
    for (auto [v,name]:{std::pair{vr,"r"},std::pair{vs,"s"},std::pair{vw,"w"}})
    {
      if (withEpoch) instance.registerConstraintExecutionEpochVariable(17,10,31,v,"local",name);
      else instance.registerConstraintVariableExecution(31,v,"local");
      if (semanticSupport || v==vw)
        instance.registerConstraintVariable(7,v,withChart && v==vw?"dependent":"algebraic",name);
    }
    for (auto [e,name]:{std::pair{er,"r"},std::pair{es,"s"},std::pair{ew,"w"}}) {
      const char *role=e==er?firstRole:(withChart && e==ew?"position":"auxiliary_support");
      if (withEpoch) {
        instance.registerConstraintExecutionEpochEquation(17,10,31,e,"local");
        instance.registerConstraintExecutionEpochEquationMetadata(17,10,e,role,0,name);
      } else instance.registerConstraintEquationExecution(31,e,"local");
      if (semanticSupport || e==ew) instance.registerConstraintEquation(7,e,role,0,name);
    }
    // The descriptor order deliberately differs from ordinary local ID order.
    // 中文：私有布局顺序刻意不同，不能假定两个顺序碰巧相同。
    variables={{{vw,reinterpret_cast<const void *>(getW),reinterpret_cast<const void *>(setW)},
                {vr,reinterpret_cast<const void *>(getR),reinterpret_cast<const void *>(setR)},
                {vs,reinterpret_cast<const void *>(getS),reinterpret_cast<const void *>(setS)}}};
    equations={{{er,reinterpret_cast<const void *>(fr),pfr,vr,scalar},
                {es,reinterpret_cast<const void *>(fs),pfs,vs,scalar},
                {ew,reinterpret_cast<const void *>(fw),pfw,vw,scalar}}};
    jacobians={{{er,vr,reinterpret_cast<const void *>(negative),pj},
                {er,vw,reinterpret_cast<const void *>(large),plarge},
                {es,vr,reinterpret_cast<const void *>(small),psmall},
                {es,vs,reinterpret_cast<const void *>(negative),pj},
                {ew,vw,reinterpret_cast<const void *>(negative),pj},
                {ew,vs,reinterpret_cast<const void *>(negative),pj}}};
    definitions={{{er,vr,0,-1,0,scalar,dr},{es,vs,1,-1,0,scalar,ds}}};
    descriptor={2,sizeof(MarcoC2KernelV2),17,10,31,3,3,6,2,
                variables.data(),equations.data(),jacobians.data(),definitions.data(),nullptr};
    if (!withEpoch) descriptor.domain=descriptor.epoch=MARCO_C2_ORDINARY_SCOPE_V2;
    instance.setEndTime(.2); instance.setTimeStep(.02);
  }
  void bindMatching() {
    for (const auto &e:equations)
      ASSERT_EQ(instance.setConstraintEquationMatchingV1(descriptor.domain,descriptor.epoch,31,
          e.equation,e.selectedVariable,e.selectedMatching),0);
  }
};
}

TEST(C2ReconstructionRegistrationTest, RequiresActualMatchingAndCompleteCallbackIdentity) {
  Fixture f;
  EXPECT_EQ(f.instance.registerC2KernelV2(f.descriptor),MARCO_C2_V2_BINDING);
  f.bindMatching();
  for (unsigned kind=0;kind<5;++kind) {
    auto descriptor=f.descriptor;
    auto equations=f.equations;
    auto variables=f.variables;
    auto jacobians=f.jacobians;
    descriptor.equations=equations.data(); descriptor.variables=variables.data();
    descriptor.jacobians=jacobians.data();
    switch(kind) {
    case 0:equations[0].selectedMatching=badIndex;break;
    case 1:variables[0].originalGetter=reinterpret_cast<const void *>(getR);break;
    case 2:jacobians[0].originalJacobian=reinterpret_cast<const void *>(large);break;
    case 3:descriptor.jacobianCount=5;break;
    case 4:equations[0].selectedVariable=f.equations[1].selectedVariable;break;
    }
    EXPECT_EQ(f.instance.registerC2KernelV2(descriptor),MARCO_C2_V2_BINDING);
  }
  EXPECT_EQ(f.instance.registerC2KernelV2(f.descriptor),MARCO_C2_V2_SUCCESS);
  EXPECT_EQ(f.instance.registerC2KernelV2(f.descriptor),MARCO_C2_V2_BINDING);
}

TEST(C2ReconstructionRegistrationTest, RejectsInvalidDefinitionProtectionAndMapsAtomically) {
  for (unsigned kind=0;kind<5;++kind) {
    Fixture f(kind==0?"position":"auxiliary_support");
    f.bindMatching();
    switch(kind) {
    case 0:break;
    case 1:f.definitions[1].order=0;break;
    case 2:f.definitions[0].diagonal=0;break;
    case 3:f.definitions[0].directDefinitionAccess=badIndex;break;
    case 4:f.definitions[0].directDefinitionAccess=throwing;break;
    }
    EXPECT_EQ(f.instance.registerC2KernelV2(f.descriptor),
              kind==4?MARCO_C2_V2_CALLBACK:MARCO_C2_V2_BINDING);
    if (kind!=0) {
      f.definitions[0].directDefinitionAccess=scalar;
      f.definitions[0].diagonal=-1;
      f.definitions[1].order=1;
      EXPECT_EQ(f.instance.registerC2KernelV2(f.descriptor),MARCO_C2_V2_SUCCESS);
    }
  }
}

TEST(C2ReconstructionRegistrationTest, VersionAndOldSymbolsRemainDistinct) {
  static_assert(std::is_standard_layout<MarcoC2KernelV2>::value);
  Fixture f;
  f.bindMatching();
  auto d=f.descriptor;
  d.version=1;
  EXPECT_EQ(f.instance.registerC2KernelV2(d),MARCO_C2_V2_VERSION);
  d=f.descriptor; --d.descriptorBytes;
  EXPECT_EQ(f.instance.registerC2KernelV2(d),MARCO_C2_V2_VERSION);
  EXPECT_EQ(_MidaRegisterC2KernelV2(nullptr,&f.descriptor),MARCO_C2_V2_BINDING);
  EXPECT_EQ(_MidaSetConstraintEquationMatchingV1(nullptr,17,10,31,0,0,scalar),MARCO_C2_V2_BINDING);
  EXPECT_EQ(f.instance.registerC2KernelV2(f.descriptor),MARCO_C2_V2_SUCCESS);
}

TEST(C2ReconstructionRegistrationTest, ExecutesComposedFeedbackAndFullSchurOnOneAndTwoWorkers) {
  OptionsGuard guard;
  getOptions().absoluteTolerance=getOptions().relativeTolerance=1e-12;
  getOptions().equidistantTimeGrid=true;
  for(unsigned workers:{1u,2u}) {
#ifdef THREADS_ENABLE
    auto &threads=marco::runtime::multithreading::multithreadingOptions();
    threads.numOfThreads=workers; threads.enableMultithreading=workers>1;
#endif
    for(double derivativeCoefficient:{0.,.02}) {
    eta=derivativeCoefficient;
    q=.7;dq=-.69815/(1-.0005*eta);
    s=(3+q+eta*dq)/2;w=3-s;r=s*1e15;failDefinition=false;
    Fixture f; f.bindMatching();
    ASSERT_EQ(f.instance.registerC2KernelV2(f.descriptor),0);
    // Descriptors were copied, not retained from these mutable input arrays.
    // 中文：修改输入目录不能影响已复制的注册及实际执行绑定。
    f.variables[0].originalGetter=nullptr; f.definitions[0].evaluate=nullptr;
    ASSERT_TRUE(f.instance.calcIC()) << "workers=" << workers;
    for(unsigned step=1;step<=10;++step) {
      ASSERT_TRUE(f.instance.step());
      EXPECT_NEAR(f.instance.getCurrentTime(),.02*step,4e-16);
      double equilibrium=.0015/.9995;
      double expected=equilibrium+(.7-equilibrium)*std::exp(-.9995/(1-.0005*eta)*.02*step);
      EXPECT_NEAR(q,expected,2e-10);
      EXPECT_NEAR(w,(3-q-eta*dq)/2,2e-11);
      EXPECT_NEAR(s,(3+q+eta*dq)/2,2e-11);
      EXPECT_NEAR(r/1e15,s,2e-11);
      EXPECT_NEAR(dq+q-.001*s,0,2e-10);
    }
    }
  }
}

TEST(C2ReconstructionRegistrationTest, DefinitionFailureDoesNotInstallPartialModelValues) {
  q=.7;dq=-.69815;r=1.85e15;s=1.85;w=1.15;
  Fixture f; f.bindMatching();
  ASSERT_EQ(f.instance.registerC2KernelV2(f.descriptor),0);
  failDefinition=true;
  testing::internal::CaptureStderr();
  EXPECT_FALSE(f.instance.calcIC());
  auto diagnostic=testing::internal::GetCapturedStderr();
  failDefinition=false;
  EXPECT_NE(diagnostic.find("private_definition_or_input_failure"),std::string::npos);
  EXPECT_DOUBLE_EQ(q,.7); EXPECT_DOUBLE_EQ(r,1.85e15);
  EXPECT_DOUBLE_EQ(s,1.85); EXPECT_DOUBLE_EQ(w,1.15);
}

TEST(C2ReconstructionRegistrationTest, NonzeroInitializationAnchorUsesPhysicalTime) {
  static double value=2/3.5, residualTime=-1, jacobianTime=-1;
  marco::runtime::sundials::kinsol::KINSOLInstance instance;
  uint64_t one[]={1}; int64_t range[]={0,1};
  auto variable=instance.addVariable(1,one,
      +[](const uint64_t *) {return value;},
      +[](double x,const uint64_t *) {value=x;},"x");
  auto equation=instance.addEquation(range,1,"(1+time)*x=2");
  instance.setTimedResidualFunction(equation,
      +[](double t,const int64_t *) {residualTime=t;return (1+t)*value-2;});
  instance.addVariableAccess(equation,variable,scalar);
  instance.addTimedJacobianFunction(equation,variable,
      +[](double t,const int64_t *,const uint64_t *,double,uint64_t,const uint64_t *) {
        jacobianTime=t;return 1+t;
      },0,nullptr);
  ASSERT_TRUE(instance.configureInitializationAnchorScaling(2.5));
  EXPECT_DOUBLE_EQ(residualTime,2.5);
  EXPECT_DOUBLE_EQ(jacobianTime,2.5);
  EXPECT_DOUBLE_EQ(value,2/3.5);
}

TEST(C2ReconstructionRegistrationTest, PreservesExistingNoChartEpochBoundary) {
  q=.7;dq=-.69815;r=1.85e15;s=1.85;w=1.15;failDefinition=false;
  Fixture f("auxiliary_support",false); f.bindMatching();
  ASSERT_EQ(f.instance.registerC2KernelV2(f.descriptor),0);
  testing::internal::CaptureStderr();
  EXPECT_FALSE(f.instance.calcIC());
  auto diagnostic=testing::internal::GetCapturedStderr();
  EXPECT_NE(diagnostic.find("condition_block_not_square"),std::string::npos);
}

TEST(C2ReconstructionRegistrationTest, CheckedConsumerPreservesFailureStatus) {
  _MidaCheckC2StatusV2(0);
  EXPECT_DEATH(_MidaCheckC2StatusV2(MARCO_C2_V2_BINDING),"status=-2 kind=binding");
}

TEST(C2ReconstructionRegistrationTest, RevalidatesOriginalCallbacksBeforePreparingPrivateLayout) {
  q=.7;dq=-.69815;r=1.85e15;s=1.85;w=1.15;failDefinition=false;
  Fixture f; f.bindMatching();
  ASSERT_EQ(f.instance.registerC2KernelV2(f.descriptor),0);
  f.instance.setResidualFunction(f.equations[0].equation,fs);
  testing::internal::CaptureStderr();
  EXPECT_FALSE(f.instance.calcIC());
  auto diagnostic=testing::internal::GetCapturedStderr();
  EXPECT_NE(diagnostic.find("original_equation_or_matching_changed"),std::string::npos);
  EXPECT_DOUBLE_EQ(q,.7); EXPECT_DOUBLE_EQ(r,1.85e15);
  EXPECT_DOUBLE_EQ(s,1.85); EXPECT_DOUBLE_EQ(w,1.15);
}

TEST(C2ReconstructionRegistrationTest, OrdinaryGroupUsesRealRegistrationWithoutSyntheticEpoch) {
  OptionsGuard guard;
  getOptions().absoluteTolerance=getOptions().relativeTolerance=1e-12;
  getOptions().equidistantTimeGrid=true;
  eta=.02;q=.7;dq=-.69815/(1-.0005*eta);
  s=(3+q+eta*dq)/2;w=3-s;r=s*1e15;failDefinition=false;
  Fixture f("auxiliary_support",true,false); f.bindMatching();
  auto mixed=f.descriptor;
  mixed.epoch=10;
  EXPECT_EQ(f.instance.registerC2KernelV2(mixed),MARCO_C2_V2_BINDING);
  ASSERT_EQ(f.instance.registerC2KernelV2(f.descriptor),0);
  ASSERT_TRUE(f.instance.calcIC());
  for (unsigned step=1;step<=10;++step) {
    ASSERT_TRUE(f.instance.step());
    double equilibrium=.0015/.9995;
    double expected=equilibrium+(.7-equilibrium)*std::exp(-.9995/(1-.0005*eta)*.02*step);
    EXPECT_NEAR(q,expected,2e-10);
    EXPECT_NEAR(w,(3-q-eta*dq)/2,2e-11);
    EXPECT_NEAR(s,(3+q+eta*dq)/2,2e-11);
    EXPECT_NEAR(r/1e15,s,2e-11);
    EXPECT_NEAR(dq+q-.001*s,0,2e-10);
  }
}

TEST(C2ReconstructionRegistrationTest, AbsorbedSupportUsesActualSourceBindingNotSemanticCatalog) {
  OptionsGuard guard;
  getOptions().absoluteTolerance=getOptions().relativeTolerance=1e-12;
  getOptions().equidistantTimeGrid=true;
  eta=.02;q=.7;dq=-.69815/(1-.0005*eta);
  s=(3+q+eta*dq)/2;w=3-s;r=s*1e15;failDefinition=false;
  // Global variable 3 is differential-state slot 0. Numeric equality of these
  // two identities is deliberately broken, as in normal generated products.
  Fixture f("auxiliary_support",true,false,false,true);
  for (unsigned i=0;i<3;++i) {
    const auto &e=f.equations[i];
    ASSERT_EQ(f.instance.setConstraintEquationMatchingV2(f.descriptor.domain,
        f.descriptor.epoch,31,e.equation,e.selectedVariable,e.selectedMatching,i==2),0);
  }
  // A complete optional polynomial proof is now possible even though the
  // semantic catalog has no absorbed-support entries. Its pairing consumer
  // must use the same real M rather than treating absent names as a conflict.
  uint64_t variables[]={f.variables[1].variable,f.variables[2].variable,f.variables[0].variable};
  const uint64_t masks[3][2]={{1,4},{1,2},{2,4}},zero[]={0,0};
  for (unsigned i=0;i<3;++i)
    ASSERT_TRUE(f.instance.setScalarPolynomialV1(f.equations[i].equation,
        f.equations[i].selectedVariable,3,variables,2,masks[i],zero));
  ASSERT_EQ(f.instance.registerC2KernelV2(f.descriptor),0);
  ASSERT_TRUE(f.instance.calcIC());
  for (unsigned step=1;step<=10;++step) {
    ASSERT_TRUE(f.instance.step());
    double equilibrium=.0015/.9995;
    double expected=equilibrium+(.7-equilibrium)*std::exp(-.9995/(1-.0005*eta)*.02*step);
    EXPECT_NEAR(q,expected,2e-10);
    EXPECT_NEAR(w,(3-q-eta*dq)/2,2e-11);
    EXPECT_NEAR(s,(3+q+eta*dq)/2,2e-11);
    EXPECT_NEAR(r/1e15,s,2e-11);
    EXPECT_NEAR(dq+q-.001*s,0,2e-10);
  }
}

TEST(C2ReconstructionRegistrationTest, SourceBindingCannotOmitOrWeakenKnownProtection) {
  {
    Fixture f("auxiliary_support",true,false,false);
    f.bindMatching(); // V1 cannot supply absent absorbed-support source facts.
    EXPECT_EQ(f.instance.registerC2KernelV2(f.descriptor),MARCO_C2_V2_BINDING);
  }
  {
    Fixture f("auxiliary_support",true,false);
    for (const auto &e:f.equations) {
      EXPECT_EQ(f.instance.setConstraintEquationMatchingV2(f.descriptor.domain,
          f.descriptor.epoch,31,e.equation,e.selectedVariable,e.selectedMatching,2),MARCO_C2_V2_BINDING);
      ASSERT_EQ(f.instance.setConstraintEquationMatchingV2(f.descriptor.domain,
          f.descriptor.epoch,31,e.equation,e.selectedVariable,e.selectedMatching,0),0);
    }
    EXPECT_EQ(f.instance.registerC2KernelV2(f.descriptor),MARCO_C2_V2_BINDING);
  }
}

TEST(C2ReconstructionRegistrationTest, CurrentConditionMayStrengthenSourceSupportProtection) {
  Fixture f("auxiliary_support",true,false);
  for (unsigned i=0;i<3;++i) {
    const auto &e=f.equations[i];
    ASSERT_EQ(f.instance.setConstraintEquationMatchingV2(f.descriptor.domain,
        f.descriptor.epoch,31,e.equation,e.selectedVariable,e.selectedMatching,i!=1),0);
  }
  // Keep r in feedback as required by the stronger condition; only s remains
  // an eliminable definition. This is registration defense, not a new role.
  f.definitions[1].order=0;
  f.descriptor.definitions=&f.definitions[1];
  f.descriptor.definitionCount=1;
  EXPECT_EQ(f.instance.registerC2KernelV2(f.descriptor),MARCO_C2_V2_SUCCESS);
}

TEST(C2ReconstructionRegistrationTest, V4CopiesTypedConditionsAndExecutesCompleteSchurWithoutFeedback) {
  OptionsGuard guard;
  getOptions().absoluteTolerance=getOptions().relativeTolerance=1e-12;
  getOptions().equidistantTimeGrid=true;
  static_assert(sizeof(MarcoC2KernelV2)==104 && sizeof(MarcoC2KernelV4)==120);
  static_assert(offsetof(MarcoC2KernelV4,conditionCount)==sizeof(MarcoC2KernelV2));
  for (bool epoch:{false,true}) for (unsigned workers:{1u,2u}) {
#ifdef THREADS_ENABLE
    auto &threads=marco::runtime::multithreading::multithreadingOptions();
    threads.numOfThreads=workers;threads.enableMultithreading=workers>1;
#endif
    eta=.02;q=.7;dq=-.69815/(1-.0005*eta);
    s=(3+q+eta*dq)/2;w=3-s;r=s*1e15;failDefinition=false;
    Fixture f("auxiliary_support",true,epoch);f.bindMatching();
    const auto &e=f.equations[2];
    MarcoC2ConditionV4 condition{e.equation,e.selectedVariable,0,MARCO_C2_POSITION_V4,0,e.selectedMatching};
    MarcoC2KernelV4 descriptor{f.descriptor,1,&condition};
    descriptor.original.version=4;descriptor.original.descriptorBytes=sizeof(descriptor);
    ASSERT_EQ(_MidaRegisterC2KernelV4(&f.instance,&descriptor),0);
    condition.selectedMatching=nullptr; // copied, never borrowed input storage
    ASSERT_TRUE(f.instance.calcIC()) << "epoch=" << epoch << " workers=" << workers;
    for (unsigned step=1;step<=10;++step) {
      ASSERT_TRUE(f.instance.step());double t=.02*step;
      double equilibrium=.0015/.9995;
      EXPECT_NEAR(q,equilibrium+(.7-equilibrium)*std::exp(-.9995/(1-.0005*eta)*t),2e-10);
      EXPECT_NEAR(w,(3-q-eta*dq)/2,2e-11);
      EXPECT_NEAR(s,(3+q+eta*dq)/2,2e-11);
      EXPECT_NEAR(r/1e15,s,2e-11);EXPECT_NEAR(dq+q-.001*s,0,2e-10);
    }
  }
}

TEST(C2ReconstructionRegistrationTest, V4RejectsRoleOrderMapAndCoverageWithoutPartialRegistration) {
  for (unsigned kind=0;kind<7;++kind) {
    Fixture f;f.bindMatching();const auto &e=f.equations[2];
    MarcoC2ConditionV4 condition{e.equation,e.selectedVariable,0,MARCO_C2_POSITION_V4,0,e.selectedMatching};
    MarcoC2KernelV4 descriptor{f.descriptor,1,&condition};
    descriptor.original.version=4;descriptor.original.descriptorBytes=sizeof(descriptor);
    if (kind==0) condition.order=1;
    if (kind==1) condition.role=MARCO_C2_HIGHEST_V4;
    if (kind==2) condition.selectedMatching=badIndex;
    if (kind==3) condition.variable=f.equations[0].selectedVariable;
    if (kind==4) descriptor.conditionCount=0;
    if (kind==5) condition.reserved=1;
    if (kind==6) condition.equation=f.equations[0].equation;
    EXPECT_EQ(f.instance.registerC2KernelV4(descriptor),MARCO_C2_V2_BINDING);
    condition={e.equation,e.selectedVariable,0,MARCO_C2_POSITION_V4,0,e.selectedMatching};
    descriptor.conditionCount=1;
    EXPECT_EQ(f.instance.registerC2KernelV4(descriptor),0);
  }
  EXPECT_EQ(_MidaRegisterC2KernelV4(nullptr,nullptr),MARCO_C2_V2_BINDING);
  EXPECT_DEATH(_MidaCheckC2StatusV4(MARCO_C2_V2_BINDING),"c2_v4_registration_failed status=-2 kind=binding");
}

TEST(C2ReconstructionRegistrationTest, RowTransportBindsExistingGroupAndRejectsStaleRegistration) {
  Fixture f;f.bindMatching();
  const auto &e=f.equations[2];
  MarcoC2ConditionV4 condition{e.equation,e.selectedVariable,0,MARCO_C2_POSITION_V4,0,e.selectedMatching};
  MarcoC2KernelV4 descriptor{f.descriptor,1,&condition};
  descriptor.original.version=4;descriptor.original.descriptorBytes=sizeof(descriptor);
  auto bind=[&](uint64_t epoch,uint64_t row,uint64_t rep,uint64_t outer,MarcoC2CoordinateMapV2 map,uint64_t n) {
    return _MidaRegisterC2RowTransportV1(&f.instance,17,epoch,31,row,rep,outer,map,n);
  };
  auto row=f.equations[0].equation,rep=f.variables[2].variable;
  ASSERT_EQ(bind(10,row,rep,3,scalar,1),MARCO_C2_V2_BINDING);
  ASSERT_EQ(_MidaRegisterC2KernelV4(&f.instance,&descriptor),MARCO_C2_V2_SUCCESS);
  EXPECT_EQ(bind(11,row,rep,3,scalar,1),MARCO_C2_V2_BINDING);
  EXPECT_EQ(bind(10,row,rep,3,nullptr,1),MARCO_C2_V2_BINDING);
  EXPECT_EQ(bind(10,row,rep,3,scalar,2),MARCO_C2_V2_BINDING);
  EXPECT_EQ(bind(10,row,rep,row,scalar,1),MARCO_C2_V2_BINDING);
  EXPECT_EQ(bind(10,e.equation,rep,3,scalar,1),MARCO_C2_V2_BINDING);
  EXPECT_EQ(bind(10,row,UINT64_MAX,3,scalar,1),MARCO_C2_V2_BINDING);
  // This fixture has no external row owned by group 31. A plausible row
  // handle alone is insufficient when the execution epoch is prepared.
  ASSERT_EQ(bind(10,row,rep,3,scalar,1),MARCO_C2_V2_SUCCESS);
  EXPECT_EQ(bind(10,row,rep,3,scalar,1),MARCO_C2_V2_BINDING);
  EXPECT_FALSE(f.instance.calcIC());
}

TEST(C2ReconstructionRegistrationTest, FixedExteriorBindsOriginalScopeAndCopiesCompleteDirectory) {
  Fixture f;
  f.bindMatching();
  const auto &e=f.equations[2];
  MarcoC2ConditionV4 condition{e.equation,e.selectedVariable,0,MARCO_C2_POSITION_V4,0,e.selectedMatching};
  MarcoC2KernelV4 descriptor{f.descriptor,1,&condition};
  descriptor.original.version=4;
  descriptor.original.descriptorBytes=sizeof(descriptor);
  MarcoC2FixedExteriorRowV1 rows[2]{{e.equation,e.selectedVariable,-.5,pfw},
                                    {e.equation,e.selectedVariable,-.5,pfw}};
  auto bind=[&](uint64_t epoch,uint64_t width,uint64_t count) {
    return _MidaRegisterC2FixedExteriorV1(&f.instance,17,epoch,31,width,count,rows);
  };
  EXPECT_EQ(bind(10,sizeof(rows[0]),1),MARCO_C2_V2_BINDING);
  ASSERT_EQ(f.instance.registerC2KernelV4(descriptor),MARCO_C2_V2_SUCCESS);
  EXPECT_EQ(bind(11,sizeof(rows[0]),1),MARCO_C2_V2_BINDING);
  EXPECT_EQ(bind(10,sizeof(rows[0])-1,1),MARCO_C2_V2_VERSION);
  EXPECT_EQ(bind(10,sizeof(rows[0]),2),MARCO_C2_V2_BINDING);
  rows[0].diagonal=0;
  EXPECT_EQ(bind(10,sizeof(rows[0]),1),MARCO_C2_V2_BINDING);
  rows[0].diagonal=-.5;rows[0].value=nullptr;
  EXPECT_EQ(bind(10,sizeof(rows[0]),1),MARCO_C2_V2_BINDING);
  rows[0].value=pfw;rows[0].variable=UINT64_MAX;
  EXPECT_EQ(bind(10,sizeof(rows[0]),1),MARCO_C2_V2_BINDING);
  rows[0].variable=e.selectedVariable;
  ASSERT_EQ(bind(10,sizeof(rows[0]),1),MARCO_C2_V2_SUCCESS);
  rows[0].value=nullptr;
  EXPECT_EQ(bind(10,sizeof(rows[0]),0),MARCO_C2_V2_BINDING);
  // A V4 row alone supplies no source-affine closure for the remaining
  // private variables. The optional directory must not grant completion.
  EXPECT_FALSE(f.instance.calcIC());
}
