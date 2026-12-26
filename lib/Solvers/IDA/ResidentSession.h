// 中文：将驱动符号、上下文与设备内存限定在本实例，主机只固定输出所需的缓冲区。
// English: Scope driver symbols, context and device memory to one instance. Pin only the host buffer needed for output.
#pragma once
#include "DeviceKernelLayout.h"
#include <cstdint>
#include <cstddef>
#include <dlfcn.h>
#include <stdexcept>
#include <string>

namespace marco::runtime::sundials::ida::resident {
using Handle=void *;
using Address=uint64_t;
static_assert(sizeof(void*)==8 && sizeof(double)==8 &&
              sizeof(MarcoRangeKernelDesc)==144 && sizeof(MarcoStridedSlice)==32);

// The library is never opened on CPU invocations. A context is owned by
// this solver, never the process's global primary CUDA context.
// CPU 不打开驱动。显式设备实例保有独立上下文，每次借用后恢复调用者。
struct Driver {
  Handle lib=nullptr,context=nullptr,stream=nullptr,module=nullptr,pinned=nullptr;
  Address arena=0;
  Driver()=default;
  Driver(const Driver&)=delete;
  Driver& operator=(const Driver&)=delete;
  using Kernel=int(*)(Handle,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,
                      unsigned,Handle,Handle*,Handle*);
  Kernel launch=nullptr;
  int (*download)(Handle,Address,size_t,Handle)=nullptr;
  int (*sync)(Handle)=nullptr;
  int (*push)(Handle)=nullptr;
  int (*pop)(Handle*)=nullptr;
  int (*describe)(int,const char**)=nullptr;

  template<class T> T sym(const char *name) const {
    void *p=dlsym(lib,name);
    if(!p) throw std::runtime_error(std::string("missing driver symbol ")+name);
    return reinterpret_cast<T>(p);
  }
  void check(int code) const {
    if (!code) return;
    const char *msg=nullptr;
    if (describe) describe(code,&msg);
    throw std::runtime_error("CUDA "+std::to_string(code)+(msg?std::string(" ")+msg:""));
  }
  void open() {
    lib=dlopen("libcuda.so.1",RTLD_LOCAL|RTLD_NOW);
    if(!lib)throw std::runtime_error("libcuda.so.1 unavailable");
    describe=sym<decltype(describe)>("cuGetErrorName");
    check(sym<int(*)(unsigned)>("cuInit")(0));
    int dev=-1;
    check(sym<int(*)(int*,int)>("cuDeviceGet")(&dev,0));
    launch=sym<Kernel>("cuLaunchKernel");
    push=sym<decltype(push)>("cuCtxPushCurrent_v2");
    pop=sym<decltype(pop)>("cuCtxPopCurrent_v2");
    download=sym<decltype(download)>("cuMemcpyDtoHAsync_v2");
    sync=sym<decltype(sync)>("cuStreamSynchronize");
    check(sym<int(*)(Handle*,unsigned,int)>("cuCtxCreate_v2")(&context,0,dev));
    Handle current=nullptr;
    check(pop(&current));
    if (current!=context) throw std::runtime_error("context mismatch");
  }
  struct Lease {
    Driver &owner;
    explicit Lease(Driver &d):owner(d) { d.check(d.push(d.context)); }
    ~Lease(){ Handle ctx=nullptr; owner.pop(&ctx); }
    Lease(const Lease&)=delete;
  };

  void setup(const char *ptx,size_t bytes,size_t publication) {
    check(sym<int(*)(Handle*,unsigned)>("cuStreamCreate")(&stream,1));
    check(sym<int(*)(Handle*,const void*)>("cuModuleLoadData")(&module,ptx));
    size_t available=0,total=0;
    check(sym<int(*)(size_t*,size_t*)>("cuMemGetInfo_v2")(&available,&total));
    if (bytes>available/2 || bytes>(1ull<<30) || publication>bytes)
      throw std::runtime_error("insufficient device budget");
    check(sym<int(*)(Address*,size_t)>("cuMemAlloc_v2")(&arena,bytes));
    check(sym<int(*)(Handle*,size_t,unsigned)>("cuMemHostAlloc")(&pinned,publication,0));
  }
  void upload(const void *data,size_t size,size_t bytes) {
    check(sym<int(*)(Address,const void*,size_t)>("cuMemcpyHtoD_v2")(arena,data,size));
    // Order the single pageable upload before work on the nonblocking stream.
    // 只在一次性输入完成后同步，时间推进中没有宿主轮询。
    check(sym<int(*)()>("cuCtxSynchronize")());
    check(sym<int(*)(Address,unsigned char,size_t,Handle)>("cuMemsetD8Async")(
              arena+size,0,bytes-size,stream));
  }
  Handle get(const char *name) {
    Handle fn=nullptr;
    check(sym<int(*)(Handle*,Handle,const char*)>("cuModuleGetFunction")(&fn,module,name));
    return fn;
  }
  template<class... Args>
  void call(Handle fn,int blocks,Args &...args) {
    Handle argv[]={&args...};
    check(launch(fn,blocks,1,1,lanes,1,1,0,stream,argv,nullptr));
  }
  ~Driver() {
    if (!lib) return;
    if (context) {
      if (!push(context)) {
        if (stream) sync(stream);
        auto release=[&](auto value,const char *name){
          if(auto fn=reinterpret_cast<int(*)(decltype(value))>(dlsym(lib,name)))
            fn(value);
        };
        if (arena) release(arena,"cuMemFree_v2");
        if (pinned) release(pinned,"cuMemFreeHost");
        if (module) release(module,"cuModuleUnload");
        if (stream) release(stream,"cuStreamDestroy_v2");
        Handle prior=nullptr;
        pop(&prior);
      }
      if (auto destroy=reinterpret_cast<int(*)(Handle)>(dlsym(lib,"cuCtxDestroy_v2")))
        destroy(context);
    }
    dlclose(lib);
  }
};

// 中文：在分配前按实际元素类型检查总容量，各平面的起点保持对齐。
// English: Check total capacity by element type before allocating and keep each plane aligned.
struct Layout {
  size_t used=0;
  template<class T> size_t take(size_t n) {
    if (!n || n>((1ull<<30)-used)/sizeof(T))
      throw std::runtime_error("invalid field allocation");
    const size_t offset=used;
    used=(used+sizeof(T)*n+15)&~size_t(15);
    return offset;
  }
};

} // namespace marco::runtime::sundials::ida::resident
