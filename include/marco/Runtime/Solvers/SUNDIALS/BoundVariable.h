// The slot belongs to the executable. It never stores an evaluated value.
// 中文：静态切片只记录基址与各轴约束。试探、换基或回滚后仍读取调用方当前存储。
#pragma once
#include "marco/Runtime/Solvers/SUNDIALS/Instance.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <type_traits>

namespace marco::runtime::sundials {
struct DirectStorageV1 {
  double *base;
  // 中文：先记录秩及读写和求解角色，再按轴存放物理长度、起点和逻辑长度。
  // rank, read/write + solver role, then {physical extent, origin, logical extent}.
  uint64_t rank, kind;
  uint64_t axis[3][3];

  static void validate(uint64_t n, const uint64_t *dims, const DirectStorageV1 *r,
                       const DirectStorageV1 *w, uint64_t role) {
    // 中文：标量在求解器中占一个逻辑坐标，但物理存储没有下标。
    // Scalars use one logical coordinate in the solver but no physical subscript.
    if (r && !r->rank && n==1 && dims && *dims==1) n=0;
    if (!r || !w || !r->base || r->base!=w->base || n>3 || (n && !dims) ||
        n!=r->rank || n!=w->rank || r->kind!=role || w->kind!=role+1)
      throw std::invalid_argument("invalid solver storage pair");
    uint64_t size=sizeof(double);
    for(uint64_t j=0;j<3;++j) {
      const auto &a=r->axis[j];
      if (!std::equal(a,a+3,w->axis[j]) ||
          (j>=n ? (a[0] || a[1] || a[2]) :
          (!a[0] || !a[2] || a[2]!=dims[j] || a[1]>=a[0] ||
           a[2]>a[0]-a[1] || a[0]>INT64_MAX/size)))
        throw std::invalid_argument("invalid solver storage axis");
      if (j<n) size*=a[0];
    }
  }
  [[noreturn]] static void invalid() {
    std::fputs("error: index out of bounds\n",stderr);
    std::fflush(stderr);
    std::abort();
  }
  inline double &at(const uint64_t *indices) const {
    uint64_t flat=0;
    for(uint64_t i=0;i<rank;++i) {
      if(!indices || indices[i]>=axis[i][2]) invalid();
      flat=flat*axis[i][0]+axis[i][1]+indices[i];
    }
    return base[flat];
  }
};
static_assert(sizeof(DirectStorageV1)==12*sizeof(uint64_t));
template<class Fn> struct BoundAccess {
  Fn legacy=nullptr;
  const DirectStorageV1 *slot=nullptr;
  BoundAccess() = default;
  BoundAccess(Fn fn): legacy(fn) {}
  explicit BoundAccess(const DirectStorageV1 *s):slot(s) {}
  explicit operator bool() const {return legacy || slot;}
  const void *identity() const {
    return slot ? static_cast<const void*>(slot) : reinterpret_cast<const void*>(legacy);
  }
  double operator()(const uint64_t *i) const {
    static_assert(std::is_same_v<Fn,VariableGetter>);
    return slot ? slot->at(i) : legacy(i);
  }
  void operator()(double v,const uint64_t *i) const {
    static_assert(std::is_same_v<Fn,VariableSetter>);
    if(slot) slot->at(i)=v;
    else legacy(v,i);
  }
};
using BoundRead=BoundAccess<VariableGetter>;
using BoundWrite=BoundAccess<VariableSetter>;
} // namespace marco::runtime::sundials
