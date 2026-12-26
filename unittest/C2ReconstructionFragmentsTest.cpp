#include "marco/Runtime/Solvers/IDA/Instance.h"
#include "marco/Runtime/Solvers/IDA/Options.h"
#include "marco/Runtime/Multithreading/Options.h"
#include "gtest/gtest.h"
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

using namespace marco::runtime::sundials::ida;
using marco::runtime::sundials::Variable;
using marco::runtime::sundials::Equation;
using marco::runtime::sundials::VariableGetter;
using marco::runtime::sundials::VariableSetter;
using marco::runtime::sundials::AccessFunction;
namespace {
// A single source definition R[i]=scale[i]*Y[i] crosses two real R handles;
// its actual M selects Y instead. Nonuniform values/offsets distinguish direct
// definition projection from actual matching and block-local coordinates.
// 中文：同一定义跨两个真实R块，实际M选Y；非均匀数据检查偏移与两种映射。
constexpr uint64_t none=std::numeric_limits<uint64_t>::max();
double y[3],r[3],z[3],q,dq;
const double scale[3]={1e14,1e15,3e16};
bool changedMask=false,failDefinition=false;
struct OptionsGuard {
  Options options=getOptions();
  ~OptionsGuard() {getOptions()=options;changedMask=failDefinition=false;}
};
template<unsigned K> double get(const uint64_t *i) {
  if constexpr(K==0) return y[i[0]];
  if constexpr(K==1) return r[0];
  if constexpr(K==2) return r[i[0]+1];
  return z[i[0]];
}
template<unsigned K> void set(double v,const uint64_t *i) {
  if constexpr(K==0) y[i[0]]=v;
  else if constexpr(K==1) r[0]=v;
  else if constexpr(K==2) r[i[0]+1]=v;
  else z[i[0]]=v;
}
void identity(const int64_t *i,uint64_t *o) {o[0]=i[0];}
void scalar(const int64_t *,uint64_t *o) {o[0]=0;}
void localB(const int64_t *i,uint64_t *o) {o[0]=i[0]-1;}
void fragmentA(const int64_t *i,uint64_t *o) {o[0]=i[0]==0&&!changedMask?0:none;}
void fragmentB(const int64_t *i,uint64_t *o) {o[0]=i[0]>0?i[0]-1:none;}
void empty(const int64_t *,uint64_t *o) {o[0]=none;}
void invalid(const int64_t *,uint64_t *o) {o[0]=4;}
void throwing(const int64_t *,uint64_t *) {throw std::runtime_error("fragment map");}
double target(double t,unsigned i) {return 5+.1*i+.01*t;}
template<unsigned K> double residual(double t,const int64_t *p) {
  unsigned i=p[0];
  if constexpr(K==0) return scale[i]*y[i]-r[i];
  if constexpr(K==1) return target(t,i)-y[i]-r[i]/scale[i]-z[i];
  return 2+.01*i+.1*q-z[i];
}
template<unsigned K,unsigned V> double jacobian(double,const int64_t *p,
    const uint64_t *c,double,uint64_t,const uint64_t *) {
  unsigned i=p[0];
  if constexpr(K==0) {
    if constexpr(V==0) return i==c[0]?scale[i]:0;
    if constexpr(V==1) return i==0?-1:0;
    return i==c[0]+1?-1:0;
  } else if constexpr(K==1) {
    if constexpr(V==0 || V==3) return i==c[0]?-1:0;
    if constexpr(V==1) return i==0?-1/scale[i]:0;
    return i==c[0]+1?-1/scale[i]:0;
  } else return i==c[0]?-1:0;
}
unsigned privateR(unsigned i) {return 3+i;}
template<unsigned K> double privateResidual(void *,double t,const double *v,const int64_t *p) {
  unsigned i=p[0];
  if constexpr(K==0) return scale[i]*v[i]-v[privateR(i)];
  if constexpr(K==1) return target(t,i)-v[i]-v[privateR(i)]/scale[i]-v[6+i];
  return 2+.01*i+.1*q-v[6+i];
}
template<unsigned K,unsigned V> double privateJacobian(void *,double t,const double *,
    const int64_t *p,const uint64_t *c,double a,uint64_t pool,const uint64_t *seeds) {
  return jacobian<K,V>(t,p,c,a,pool,seeds);
}
template<unsigned Offset> double definition(void *,double,const double *v,const uint64_t *c) {
  if (failDefinition) throw std::runtime_error("fragment definition");
  unsigned i=c[0]+Offset;
  return scale[i]*v[i];
}
struct FragmentFixture {
  IDAInstance instance;
  std::array<Variable,4> variables;
  std::array<Equation,4> equations;
  std::array<MarcoC2VariableV2,4> variableDescriptors;
  std::array<MarcoC2EquationV2,4> equationDescriptors;
  std::vector<MarcoC2JacobianV2> jacobians;
  std::array<MarcoC2DefinitionV2,2> definitions;
  MarcoC2KernelV3 descriptor{};
  FragmentFixture() {
    uint64_t three[]={3},one[]={1},two[]={2};
    int64_t all[]={0,3},a[]={0,1},b[]={1,3};
    q=.7;dq=-(1.00015*q-.004635);
    changedMask=failDefinition=false;
    for (unsigned i=0;i<3;++i) {z[i]=2+.01*i+.1*q;y[i]=(target(0,i)-z[i])/2;r[i]=scale[i]*y[i];}
    variables={instance.addAlgebraicVariable(1,three,get<0>,set<0>,"Y"),
               instance.addAlgebraicVariable(1,one,get<1>,set<1>,"RA"),
               instance.addAlgebraicVariable(1,two,get<2>,set<2>,"RB"),
               instance.addAlgebraicVariable(1,three,get<3>,set<3>,"Z")};
    auto state=instance.addStateVariable(1,one,
        +[](const uint64_t *) {return q;},+[](double v,const uint64_t *) {q=v;},
        +[](const uint64_t *) {return dq;},+[](double v,const uint64_t *) {dq=v;},"q");
    equations={instance.addEquation(all,1,"scale*Y-R"),instance.addEquation(a,1,"T-Y-R/scale-Z (A)"),
               instance.addEquation(b,1,"T-Y-R/scale-Z (B)"),instance.addEquation(all,1,"Z(q)-Z")};
    ResidualFunction originals[]={residual<0>,residual<1>,residual<1>,residual<2>};
    MarcoC2PrivateResidualV2 privates[]={privateResidual<0>,privateResidual<1>,privateResidual<1>,privateResidual<2>};
    VariableGetter getters[]={get<0>,get<1>,get<2>,get<3>};
    VariableSetter setters[]={set<0>,set<1>,set<2>,set<3>};
    const char *names[]={"Y","RA","RB","Z"};
    AccessFunction maps[]={identity,scalar,localB,identity};
    instance.registerConstraintComponent(7);
    instance.registerConstraintComponentRoleOwnership(7,"position",3,3);
    instance.registerConstraintComponentRoleOwnership(7,"auxiliary_support",6,6);
    instance.registerSolverExecutionGroup(31,"constraint","implicit_closure",0);
    instance.registerSolverExecutionGroupCertificate(31,0,0,9,9);
    instance.registerSolverExecutionGroupMember(31,7);
    instance.enableConstraintComponentExecution(31);
    for (unsigned i=0;i<4;++i) {
      instance.registerConstraintVariable(7,variables[i],i==3?"dependent":"algebraic",names[i]);
      instance.registerConstraintVariableExecution(31,variables[i],"local");
      instance.registerConstraintEquation(7,equations[i],i==3?"position":"auxiliary_support",0,names[i]);
      instance.registerConstraintEquationExecution(31,equations[i],"local");
      instance.setResidualFunction(equations[i],originals[i]);
      variableDescriptors[i]={variables[i],reinterpret_cast<const void *>(getters[i]),reinterpret_cast<const void *>(setters[i])};
      equationDescriptors[i]={equations[i],reinterpret_cast<const void *>(originals[i]),privates[i],variables[i],maps[i]};
      EXPECT_EQ(instance.setConstraintEquationMatchingV2(none,none,31,equations[i],variables[i],maps[i],i==3),0);
    }
    auto add=[&](unsigned e,unsigned v,JacobianFunction j,MarcoC2PrivateJacobianV2 pj) {
      instance.addJacobianFunction(equations[e],variables[v],j,0,nullptr);
      // Reuse the ordinary affine block-intersection protocol: i for RA and
      // i-1 for RB. Out-of-block images are not columns of that block. A whole
      // range would invent cross-coordinate support and invalidate this DAG.
      // 中文：复用既有块交集访问，不能用整块上界伪造定义之间的依赖。
      instance.addVariableAccess(equations[e],variables[v],v==2?localB:identity);
      jacobians.push_back({equations[e],variables[v],reinterpret_cast<const void *>(j),pj});
    };
    add(0,0,jacobian<0,0>,privateJacobian<0,0>);
    add(0,1,jacobian<0,1>,privateJacobian<0,1>);
    add(0,2,jacobian<0,2>,privateJacobian<0,2>);
    for (unsigned e:{1u,2u}) {
      add(e,0,jacobian<1,0>,privateJacobian<1,0>);
      if (e==1) add(e,e,jacobian<1,1>,privateJacobian<1,1>);
      else add(e,e,jacobian<1,2>,privateJacobian<1,2>);
      add(e,3,jacobian<1,3>,privateJacobian<1,3>);
    }
    add(3,3,jacobian<2,3>,privateJacobian<2,3>);
    instance.addVariableAccess(equations[3],state,scalar);
    instance.addJacobianFunction(equations[3],state,
        +[](double,const int64_t *,const uint64_t *,double,uint64_t,const uint64_t *) {return .1;},0,nullptr);
    auto outer=instance.addEquation(a,1,"dq+q-.001*sum(Y)");
    instance.setResidualFunction(outer,+[](double,const int64_t *) {return dq+q-.001*(y[0]+y[1]+y[2]);});
    instance.addVariableAccess(outer,state,scalar);
    instance.addVariableRangeAccess(outer,variables[0],all,1);
    instance.addJacobianFunction(outer,state,
        +[](double,const int64_t *,const uint64_t *,double alpha,uint64_t,const uint64_t *) {return 1+alpha;},0,nullptr);
    instance.addJacobianFunction(outer,variables[0],
        +[](double,const int64_t *,const uint64_t *,double,uint64_t,const uint64_t *) {return -.001;},0,nullptr);
    definitions={{{equations[0],variables[1],0,-1,0,fragmentA,definition<0>},
                  {equations[0],variables[2],1,-1,0,fragmentB,definition<1>}}};
    descriptor={3,sizeof(MarcoC2KernelV3),none,none,31,4,4,jacobians.size(),2,
        variableDescriptors.data(),equationDescriptors.data(),jacobians.data(),definitions.data(),nullptr};
    instance.setEndTime(.2);instance.setTimeStep(.02);
  }
};
}

TEST(C2ReconstructionFragmentsTest, SplitDefinitionsPreserveAllValuesAndSchurResponse) {
  OptionsGuard guard;
  getOptions().absoluteTolerance=getOptions().relativeTolerance=1e-12;
  getOptions().equidistantTimeGrid=true;
  FragmentFixture f;
  EXPECT_EQ(f.instance.registerC2KernelV2(f.descriptor),MARCO_C2_V2_VERSION);
  auto old=f.descriptor;old.version=2;
  EXPECT_EQ(f.instance.registerC2KernelV2(old),MARCO_C2_V2_BINDING);
  ASSERT_EQ(_MidaRegisterC2KernelV3(&f.instance,&f.descriptor),0);
  ASSERT_TRUE(f.instance.calcIC());
  for (unsigned step=1;step<=10;++step) {
    ASSERT_TRUE(f.instance.step());
    double t=.02*step,a=1.00015,b=.004635,c=.000015,decay=std::exp(-a*t);
    EXPECT_NEAR(q,.7*decay+b/a*(1-decay)+c*(t/a-(1-decay)/(a*a)),2e-10);
    for (unsigned i=0;i<3;++i) {
      EXPECT_NEAR(z[i],2+.01*i+.1*q,2e-11);
      EXPECT_NEAR(y[i],(target(t,i)-z[i])/2,2e-11);
      EXPECT_NEAR(r[i]/scale[i],y[i],2e-11);
    }
    EXPECT_NEAR(dq+q-.001*(y[0]+y[1]+y[2]),0,2e-10);
  }
}

TEST(C2ReconstructionFragmentsTest, RejectsMissingOverlappingEmptyAndInvalidFragmentsAtomically) {
  for (unsigned kind=0;kind<6;++kind) {
    FragmentFixture f;
    auto definitions=f.definitions;
    auto d=f.descriptor;d.definitions=definitions.data();
    if (kind==0) d.definitionCount=1;
    if (kind==1) {definitions[1]=definitions[0];definitions[1].order=1;}
    if (kind==2) definitions[0].directDefinitionAccess=empty;
    if (kind==3) definitions[0].directDefinitionAccess=invalid;
    if (kind==4) definitions[0].directDefinitionAccess=throwing;
    if (kind==5) definitions[1].order=0;
    EXPECT_EQ(f.instance.registerC2KernelV3(d),kind==4?MARCO_C2_V2_CALLBACK:MARCO_C2_V2_BINDING);
    EXPECT_EQ(f.instance.registerC2KernelV3(f.descriptor),0);
  }
}

TEST(C2ReconstructionFragmentsTest, RevalidatesFragmentCoverageBeforePublishingLayout) {
  FragmentFixture f;
  ASSERT_EQ(f.instance.registerC2KernelV3(f.descriptor),0);
  changedMask=true;
  testing::internal::CaptureStderr();
  EXPECT_FALSE(f.instance.calcIC());
  auto diagnostic=testing::internal::GetCapturedStderr();
  EXPECT_NE(diagnostic.find("empty_definition_fragment"),std::string::npos);
  EXPECT_DOUBLE_EQ(q,.7);
  for (unsigned i=0;i<3;++i) EXPECT_DOUBLE_EQ(r[i]/scale[i],y[i]);
  changedMask=false;
}
