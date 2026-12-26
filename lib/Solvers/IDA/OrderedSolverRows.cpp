// Ordered lowering shared by the two existing solver registrars.
// The table owns no solver state. All IDs are the IDs returned by the
// current instance, including non-contiguous IDs. No descriptor is retained.
// 只读指令流仅替代逐条登记的直线调用。句柄、顺序及首次拒绝均交原有登记者。
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
using I = uint64_t;
using R = int64_t;
using P = void *;
extern "C" {
I _MidaAddEquation_i64_pvoid_pi64_i64_pvoid(P,R*,I,P);
I _MkinsolAddEquation_i64_pvoid_pi64_i64_pvoid(P,R*,I,P);
void _MidaSetResidual_void_pvoid_i64_pvoid(P,I,P);
void _MkinsolSetResidual_void_pvoid_i64_pvoid(P,I,P);
void _MidaAddVariableAccess_void_pvoid_i64_i64_pvoid(P,I,I,P);
void _MkinsolAddVariableAccess_void_pvoid_i64_i64_pvoid(P,I,I,P);
void _MidaAddVariableRangeAccess_void_pvoid_i64_i64_pi64_i64(P,I,I,R*,I);
void _MidaAddJacobian_void_pvoid_i64_i64_pvoid_i64_pi64(P,I,I,P,I,I*);
void _MkinsolAddJacobian_void_pvoid_i64_i64_pvoid_i64_pi64(P,I,I,P,I,I*);
int32_t _MidaBindJacobianSeedsV1(P,I,I,P,P,P);
void _MidaCheckJacobianSeedsStatusV1(int32_t);
}
namespace {
[[noreturn]] void malformed() {
  std::fputs("invalid compiled solver registration stream v1\n",stderr);
  std::abort();
}
}
// 中文：先读求解器类型、输出槽数及外部句柄与指针表，再按长度解析登记指令；调用间不保留基或事件状态。
// Layout: solver kind, number of output equation slots, external handles,
// pointer slots (instance address first), followed by length-checked records.
// No cached C2, event, variable or epoch state crosses this call.
extern "C" void marcoRegisterSolverRowsV1(const I *p, I length, P const *fn,
                                           I *slots) {
  if(!p || length<4 || !fn || !fn[0] || !slots) malformed();
  auto end=p+length;
  const I kind=*p++, n=*p++, m=*p++, k=*p++;
  if(kind>1 || !n || !k || m>65536 || n>65536 || k>65536) malformed();
  auto take=[&](I count)->const I * {
    if(count>I(end-p)) malformed();
    const I *s=p;p+=count;return s;
  };
  auto word=[&](){return *take(1);};
  auto symbol=[&]()->P { I id=word(); if(!id || id>=k || !fn[id]) malformed();return fn[id]; };
  I written=0;
  while(p!=end) {
    const I op=word();
    P instance;
    std::memcpy(&instance,fn[0],sizeof(instance));
    if(op==0) {
      if(written>=n) malformed();
      I rank=word(); if(rank>I(end-p)/2) malformed();
      auto *range=(R*)take(2*rank);
      I sz=word(); auto *text=sz?(P)take(sz):nullptr;
      if(text && static_cast<char*>(text)[sz*sizeof(I)-1]!=0) malformed();
      slots[m+written++]=(kind?_MkinsolAddEquation_i64_pvoid_pi64_i64_pvoid:
                         _MidaAddEquation_i64_pvoid_pi64_i64_pvoid)(instance,range,rank,text);
      continue;
    }
    I id=word();if(id>=written) malformed();
    I eq=slots[m+id];
    if(op==1) {
      (kind?_MkinsolSetResidual_void_pvoid_i64_pvoid:
            _MidaSetResidual_void_pvoid_i64_pvoid)(instance,eq,symbol());
      continue;
    }
    I j=word(); if(j>=m) malformed();
    I var=slots[j];
    if(op==2) {
      (kind?_MkinsolAddVariableAccess_void_pvoid_i64_i64_pvoid:
            _MidaAddVariableAccess_void_pvoid_i64_i64_pvoid)(instance,eq,var,symbol());
    } else if(op==3 && !kind) {
      I rank=word();if(rank>I(end-p)/2) malformed();
      _MidaAddVariableRangeAccess_void_pvoid_i64_i64_pi64_i64(instance,eq,var,(R*)take(2*rank),rank);
    } else if(op==4 || (op==5 && !kind)) {
      P f=symbol(); I seeds=word();auto *sizes=const_cast<I*>(take(seeds));
      (kind?_MkinsolAddJacobian_void_pvoid_i64_i64_pvoid_i64_pi64:
            _MidaAddJacobian_void_pvoid_i64_i64_pvoid_i64_pi64)(instance,eq,var,f,seeds,sizes);
      if(op==5) {
        P seeded=symbol();P indexed=symbol();
        _MidaCheckJacobianSeedsStatusV1(_MidaBindJacobianSeedsV1(instance,eq,var,f,seeded,indexed));
      }
    } else malformed();
  }
  if(written!=n) malformed();
}
