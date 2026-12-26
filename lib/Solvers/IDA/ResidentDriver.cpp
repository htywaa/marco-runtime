// 中文：在一次求解内保持系数和阶段向量驻留，仅在输出边界取回待核验的状态与率。
// English: Keep coefficients and stage vectors resident for one solve. Fetch candidate states and rates for validation only at output boundaries.
#ifdef MARCO_DEVICE_PTX
#include "DeviceExecutionBackend.h"
#include "ResidentSession.h"
#include "ResidentPtx.inc"
#include "marco/Runtime/Simulation/Options.h"
#include "marco/Runtime/Solvers/IDA/Options.h"
#include <array>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace marco::runtime::sundials::ida {
namespace resident {
// Only a verified cooperative launch may enter the grid-wide loop. The
// ordinary per-phase path remains necessary for old PTX or devices.
// 中文：按本实例真实核的驻留上限决定启动方式，不能直接使用普通网格。
struct CooperativeSolve {
  using Launch=int(*)(Handle,unsigned,unsigned,unsigned,unsigned,unsigned,
                      unsigned,unsigned,Handle,Handle*);
  Launch issue=nullptr;
  Handle kernel=nullptr;
  int grid=0;

  void bind(Driver &dev,int blocks) {
    auto attr=dev.sym<int(*)(int*,int,int)>("cuDeviceGetAttribute");
    int device=-1,capable=0,units=0,active=0;
    dev.check(dev.sym<int(*)(int*)>("cuCtxGetDevice")(&device));
    if(attr(&capable,95,device)!=0 || !capable) return;
    auto lookup=dev.sym<int(*)(Handle*,Handle,const char*)>("cuModuleGetFunction");
    int status=lookup(&kernel,dev.module,"iterate");
    if(status==500) return; // CUDA_ERROR_NOT_FOUND on PTX built below SM70.
    dev.check(status);
    auto occupancy=dev.sym<int(*)(int*,Handle,int,size_t)>(
        "cuOccupancyMaxActiveBlocksPerMultiprocessor");
    dev.check(attr(&units,16,device));
    dev.check(occupancy(&active,kernel,lanes,0));
    grid=cooperativeGrid(blocks,active,units);
    if (grid) issue=dev.sym<Launch>("cuLaunchCooperativeKernel");
  }
  void solve(Driver &dev,MarcoRangeKernelDesc &box) const {
    Handle args[]={&box};
    dev.check(issue(kernel,grid,1,1,lanes,1,1,0,dev.stream,args));
  }
};

class Resident final : public DeviceExecutionBackend {
  Driver dev;
  CooperativeSolve team;
  MarcoRangeKernelDesc box{};
  int count=0,blocks=0;
  double maxStep=0,now=0;
  size_t pub=0,yOffset=0,ypOffset=0;
  uint64_t solves=0;
  Handle begin{},f{},jv{},add{},finish{},rate{},seal{};
  bool profile=false;

  void acquire() override { dev.open(); }

  bool start(const DeviceField &m,const double *initial,double t,
             double rtol,double atol,std::string &reason) override {
    if (!m.complete() || !std::isfinite(t) || !(rtol>0) || !(atol>0) ||
        !std::isfinite(atol+rtol) || !(getOptions().maxSteps>0)) {
      reason="invalid integration controls";
      return false;
    }
    count=m.n;
    blocks=(count+lanes-1)/lanes;
    now=t;
    double maxState=1;
    for(int i=0;i<count;++i) {
      if (!std::isfinite(initial[i])) {reason="nonfinite initial state";return false;}
      maxState=std::max(maxState,std::abs(initial[i]));
    }
    const double bound=m.rateBound(maxState);
    const double radius=4.*std::min(1.,std::pow(atol/1.e-10,1./9.));
    maxStep=radius/std::max(1.,bound);
    if (!(maxStep>0) || !std::isfinite(maxStep)) {reason="invalid step radius";return false;}
    box=m.proof.box;
    profile=marco::runtime::simulation::getOptions().profiling;
    Layout l;
    auto control=l.take<Control>(1);
    yOffset=l.take<double>(count);
    ypOffset=l.take<double>(count);
    pub=l.used;
    size_t input=l.take<MarcoStridedSlice>(4),output=l.take<MarcoStridedSlice>(2);
    size_t table=l.take<Scratch>(1),indices=l.take<int>(m.col.size());
    std::array<const std::vector<double>*,4> coefficients{&m.a,&m.q,&m.c,&m.d};
    std::array<size_t,4> offsets{};
    for(int i=0;i<4;++i) offsets[i]=l.take<double>(coefficients[i]->size());
    size_t immutable=l.used;
    auto inv=l.take<double>(16*count),increment=l.take<double>(4*count),
         residual=l.take<double>(4*count),direction=l.take<double>(4*count),
         values=l.take<double>(4*count),stages=l.take<double>(4*count),
         difference=l.take<double>(4*count),
         step=l.take<double>(count),coarse=l.take<double>(count),
         mid=l.take<double>(count),
         partial=l.take<Reduction>(blocks);
    Driver::Lease active(dev);
    dev.setup(devicePtx,l.used,pub);
    auto addr=[&](size_t offset){return reinterpret_cast<double*>(dev.arena+offset);};
    Scratch work{count,m.width,rtol,atol,reinterpret_cast<int*>(addr(indices)),
                 addr(inv),addr(increment),addr(residual),addr(direction),addr(values),addr(stages),
                 addr(difference),
                 addr(step),addr(coarse),addr(mid),
                 reinterpret_cast<Reduction*>(addr(partial)),
                 reinterpret_cast<Control*>(addr(control))};
    std::vector<unsigned char> data(immutable);
    MarcoStridedSlice in[4]{},out[2]={{addr(yOffset),0,1,count},{addr(ypOffset),0,1,count}};
    for(int i=0;i<4;++i) {
      auto &v=*coefficients[i];
      in[i]={addr(offsets[i]),0,1,int64_t(v.size())};
      std::memcpy(data.data()+offsets[i],v.data(),v.size()*sizeof(double));
    }
    box.inputs=reinterpret_cast<MarcoStridedSlice*>(addr(input));
    box.outputs=reinterpret_cast<MarcoStridedSlice*>(addr(output));
    box.numInputs=4; box.numOutputs=2; box.auxConstTable=addr(table);
    std::memcpy(data.data()+input,in,sizeof(in));
    std::memcpy(data.data()+output,out,sizeof(out));
    std::memcpy(data.data()+table,&work,sizeof(work));
    std::memcpy(data.data()+indices,m.col.data(),m.col.size()*sizeof(int));
    std::memcpy(data.data()+yOffset,initial,count*sizeof(double));
    dev.upload(data.data(),data.size(),l.used);
    begin=dev.get("prepareStep"); f=dev.get("residual"); jv=dev.get("krylov");
    add=dev.get("axpy"); finish=dev.get("completeStep");
    rate=dev.get("rate"); seal=dev.get("seal");
    team.bind(dev,blocks);
    if (profile)
      std::cerr<<"[ida-device] route=gpu resident="<<l.used<<" HtoD="<<immutable
               <<" grid="<<team.grid<<" maxStep="<<maxStep<<'\n';
    return true;
  }

  void step(double t,double h,int branch,int depth=0) {
    dev.call(begin,blocks,box,t,h,branch,depth);
    if (team.grid) {
      team.solve(dev,box);
    } else {
      for (int k=0;k<iterations;++k) {
        int last=(k+1==iterations);
        dev.call(f,blocks,box);
        dev.call(jv,blocks,box,last);
        if(!last) dev.call(add,blocks,box);
      }
    }
    dev.call(finish,blocks,box);
  }

  // 中文：一个子区间需要一次整步和两次半步，提交前按完整代价检查步数限额。
  // English: Each subdivision needs one full and two half steps. Check the entire step cost before submission.
  bool output(double start,double stop,double *y,double *yp,
              std::string &reason) override {
    const double interval=stop-start;
    const double subdivisions=std::ceil(interval/maxStep);
    if (now!=start || !(interval>0.) || !std::isfinite(subdivisions) ||
        subdivisions<1 || subdivisions>4096 ||
        subdivisions*3>getOptions().maxSteps) {
      reason="step or submission budget exhausted"; return false;
    }
    Driver::Lease active(dev);
    const int pieces=int(subdivisions);
    double previous=0.;
    int depth=0;
    for(int k=0;k<pieces;++k) {
      double t=start+interval*k/pieces;
      double next=k+1==pieces?stop:start+interval*(k+1)/pieces;
      double half=(next-t)*.5;
      if (!(t+half>t && t+half<next)) {reason="time resolution exhausted";return false;}
      // Predict only on a uniform subdivision, never across an observation.
      // 中文：只接纳舍入量级的步宽差，下一个输出窗口不承接历史。
      const double width=next-t;
      if (std::abs(width-previous)>1024*std::numeric_limits<double>::epsilon()*width)
        depth=0;
      step(t,width,0,depth);
      previous=width;
      depth=std::min(4,depth+1);
      step(t,half,1);
      step(t+half,half,2);
      dev.call(seal,1,box);
    }
    dev.call(rate,blocks,box,stop);
    dev.check(dev.download(dev.pinned,dev.arena,pub,dev.stream));
    dev.check(dev.sync(dev.stream));
    auto *bytes=static_cast<const unsigned char*>(dev.pinned);
    Control c;
    std::memcpy(&c,bytes,sizeof(c));
    if (profile || c.failed)
      std::cerr<<"[ida-device] t="<<stop<<" accepted="<<c.accepted<<" solves="<<c.solves
               <<" krylov="<<c.corrections<<" defect="<<c.defect<<" weightedError="<<c.error
               <<" status="<<c.failed<<" DtoH="<<pub<<'\n';
    if (c.failed || !c.done || c.arrivals || c.accepted*3!=c.solves ||
        c.solves!=solves+3*uint64_t(pieces) ||
        !std::isfinite(c.defect+c.error) || c.error>1.) {
      reason="collocation, precision or completion gate"; return false;
    }
    std::memcpy(y,bytes+yOffset,sizeof(double)*count);
    std::memcpy(yp,bytes+ypOffset,sizeof(double)*count);
    solves=c.solves;
    now=stop;
    return true;
  }
};
} // namespace resident

std::shared_ptr<DeviceExecutionBackend> DeviceExecutionBackend::create() {
  return std::make_shared<resident::Resident>();
}
} // namespace marco::runtime::sundials::ida
#endif
