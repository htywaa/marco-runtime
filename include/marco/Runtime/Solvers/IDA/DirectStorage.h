// Included only in the IDA registration TU. The public add functions keep
// their original callable ABI. A separate entry accepts static data only.
// 中文：外层和分块求解器共享物理切片，局部变量仍有自己的求解坐标。
#pragma once

namespace marco::runtime::sundials::ida {
// 中文：两类求解器按各自编号登记，只有底层数据和读写约定共用。
// English: The solvers assign their own variable IDs while sharing storage and its access contract.
struct BoundRegistration {
  using Slot = const DirectStorageV1 *;
  static Variable add(kinsol::KINSOLInstance &solver, uint64_t n, const uint64_t *dims,
                      BoundRead r, BoundWrite w, const char *name=nullptr) {
    auto v=solver.addVariable(n,dims,r.legacy,w.legacy,name);
    if(r.slot || w.slot) {
      DirectStorageV1::validate(n,dims,r.slot,w.slot,r.slot ? r.slot->kind : 0);
      solver.variableGetters.at(v)=r;
      solver.variableSetters.at(v)=w;
    }
    return v;
  }

  static Variable algebraic(IDAInstance &solver, uint64_t n, const uint64_t *dims,
                            Slot r, Slot w, const char *name) {
    DirectStorageV1::validate(n,dims,r,w,0);
    auto v=solver.addAlgebraicVariable(n,dims,nullptr,nullptr,name);
    solver.algebraicAndStateVariablesGetters.at(v)=BoundRead(r);
    solver.algebraicAndStateVariablesSetters.at(v)=BoundWrite(w);
    return v;
  }
  static Variable state(IDAInstance &solver, uint64_t n, const uint64_t *dims,
                        Slot r, Slot w, Slot dr, Slot dw, const char *name) {
    DirectStorageV1::validate(n,dims,r,w,2);
    DirectStorageV1::validate(n,dims,dr,dw,4);
    auto v=solver.addStateVariable(n,dims,nullptr,nullptr,nullptr,nullptr,name);
    auto d=solver.stateVariablesMapping.at(v);
    solver.algebraicAndStateVariablesGetters.at(v)=BoundRead(r);
    solver.algebraicAndStateVariablesSetters.at(v)=BoundWrite(w);
    solver.derivativeVariablesGetters.at(d)=BoundRead(dr);
    solver.derivativeVariablesSetters.at(d)=BoundWrite(dw);
    return v;
  }
};
// An initial scalar axis may be a proved contiguous range in a higher-rank
// physical array. The slot is tied to the full storage and its exact origin.
// 中文：仅当整条逻辑轴在物理数组中连续，才允许按展平后的起点登记。
extern "C" uint64_t marcoKinStorageV1(
    kinsol::KINSOLInstance *s, uint64_t n, const uint64_t *dims,
    BoundRegistration::Slot r, BoundRegistration::Slot w, const char *name) {
  if(!s || n!=1) throw std::invalid_argument("invalid initial storage");
  DirectStorageV1::validate(n,dims,r,w,6);
  return BoundRegistration::add(*s,n,dims,BoundRead(r),BoundWrite(w),name);
}
extern "C" uint64_t marcoIdaAlgebraicStorageV1(
    IDAInstance *s, uint64_t n, const uint64_t *dims, BoundRegistration::Slot r,
    BoundRegistration::Slot w, const char *name) {
  if(!s) throw std::invalid_argument("missing solver");
  return BoundRegistration::algebraic(*s,n,dims,r,w,name);
}
extern "C" uint64_t marcoIdaStateStorageV1(
    IDAInstance *s, uint64_t n, const uint64_t *dims, BoundRegistration::Slot r,
    BoundRegistration::Slot w, BoundRegistration::Slot dr,
    BoundRegistration::Slot dw, const char *name) {
  if(!s) throw std::invalid_argument("missing solver");
  return BoundRegistration::state(*s,n,dims,r,w,dr,dw,name);
}
} // namespace marco::runtime::sundials::ida
