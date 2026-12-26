#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace marco::runtime::sundials::kinsol {
// A trial-local bipartite partition. Rows and columns need not have the
// same permutation. Never infer structural independence from near zeros.
// 本次线性化的二分连通块。行列置换独立，不用数值近零猜测稀疏性。
class ComponentPartitionedClosure {
  static constexpr unsigned limit=16;
  using Index=uint32_t;
  using V=std::array<double,limit>;
  // 中文：行主元交换只作用于局部分解和右端；响应仍按独立列映射写回。
  // English: Pivot permutations apply to the local factor and right-hand side. Scatter responses through the separate column map.
  struct Block {
    unsigned nr=0,n=0;
    Index rows[limit],cols[limit],piv[limit];
    double lu[limit][limit]{};
    bool factor() {
      for(unsigned k=0;k<n;++k) {
        unsigned p=k;
        for(unsigned i=k+1;i<n;++i)
          if(std::abs(lu[i][k])>std::abs(lu[p][k])) p=i;
        if(!std::isfinite(lu[p][k]) || !lu[p][k]) return false;
        piv[k]=p;
        if(p!=k) std::swap(lu[k],lu[p]);
        for(unsigned i=k+1;i<n;++i) {
          if(!lu[i][k]) continue;
          const double f=lu[i][k]/=lu[k][k];
          for(unsigned j=k+1;j<n;++j) lu[i][j]-=f*lu[k][j];
        }
      }
      return true;
    }
    bool solve(V &b) const {
      for(unsigned k=0;k<n;++k) if(k!=piv[k]) std::swap(b[k],b[piv[k]]);
      for(unsigned i=0;i<n;++i)
        for(unsigned j=0;j<i;++j) b[i]-=lu[i][j]*b[j];
      for(unsigned k=n;k--;) {
        for(unsigned j=k+1;j<n;++j) b[k]-=lu[k][j]*b[j];
        b[k]/=lu[k][k];
        if(!std::isfinite(b[k])) return false;
      }
      return true;
    }
  };
  std::vector<Block> blocks;
  std::vector<Index> owner;
  std::vector<unsigned char> position;
public:
  // 中文：工作区有固定上界，不适用的矩阵仍交给稀疏求解器。
  // Bounded scratch only. Ineligible matrices retain the sparse solver.
  template<class P,class C,class A>
  bool build(Index n,const P &ptr,const C &cols,const A &values) {
    if(n<2 || n>32768 || ptr.size()!=n+1 || cols.size()!=values.size() ||
       uint64_t(ptr.back())!=values.size()) return false;
    std::vector<Index> parent(2*n),sizes(2*n,1);
    std::iota(parent.begin(),parent.end(),0);
    auto root=[&](Index a) {
      while(parent[a]!=a) {parent[a]=parent[parent[a]];a=parent[a];}
      return a;
    };
    for(Index r=0;r<n;++r)
      for(auto k=ptr[r];k<ptr[r+1];++k) {
        if(uint64_t(cols[k])>=n || !std::isfinite(values[k])) return false;
        auto a=root(r),b=root(n+cols[k]);
        if(a==b) continue;
        if(sizes[b]>sizes[a]) std::swap(a,b);
        if((sizes[a]+=sizes[b])>2*limit) return false;
        parent[b]=a;
      }
    Index count=0;
    for(Index i=0;i<2*n;++i) if(parent[i]==i) sizes[i]=count++;
    if(count<=1 || count>4096) return false;
    blocks.clear();blocks.resize(count);
    owner.resize(n);position.resize(n);
    for(Index i=0;i<n;++i) {
      auto &r=blocks[owner[i]=sizes[root(i)]];
      auto &c=blocks[sizes[root(n+i)]];
      if(r.nr>=limit || c.n>=limit) return false;
      r.rows[r.nr++]=i;
      position[i]=c.n;
      c.cols[c.n++]=i;
    }
    for(auto &b:blocks) {
      if(b.nr!=b.n || !b.n) return false;
      for(unsigned i=0;i<b.n;++i) {
        auto r=b.rows[i];
        unsigned seen=0;
        for(auto k=ptr[r];k<ptr[r+1];++k) {
          auto j=position[cols[k]];
          if(seen&(1u<<j)) return false;
          seen|=1u<<j;
          b.lu[i][j]=values[k];
        }
      }
      if(!b.factor()) return false;
    }
    return true;
  }

  // 中文：按行读取 CSC 实际分解的是转置矩阵；原矩阵与逆矩阵的范数最大值可能来自不同块。
  // For CSC the above factor is A^T. Its row sums are column sums
  // of A. Maxima of the matrix and inverse may be in different blocks.
  template<class Estimate,class CSC>
  bool condition(const CSC &c,double inf,Estimate &estimate) const {
    double one=0,invOne=0,invInf=0,low=INFINITY,high=0;
    for(const auto &b:blocks) {
      V sums{};
      for(unsigned i=0;i<b.n;++i) {
        double norm=0;
        auto r=b.rows[i];
        for(auto p=c.ptr[r];p<c.ptr[r+1];++p) norm+=std::abs(c.values[p]);
        one=std::max(one,norm);
        low=std::min(low,std::abs(b.lu[i][i]));
        high=std::max(high,std::abs(b.lu[i][i]));
        V y{};y[i]=1;
        if(!b.solve(y)) return false;
        double s=0;
        for(unsigned j=0;j<b.n;++j) {
          s+=std::abs(y[j]);sums[j]+=std::abs(y[j]);
        }
        invInf=std::max(invInf,s);
      }
      invOne=std::max(invOne,*std::max_element(sums.begin(),sums.end()));
    }
    double tol=100*std::numeric_limits<double>::epsilon()*std::max(1.,inf);
    if(!(low>tol && low>tol*high && 1/(one*invOne)>tol && 1/(inf*invInf)>tol))
      return false;
    estimate.rank=owner.size();estimate.sparseEstimator=true;
    estimate.oneNormCondition=one*invOne;
    estimate.reciprocalCondition=std::min(low/high,1/estimate.oneNormCondition);
    estimate.minimumPivot=low;estimate.maximumPivot=high;
    return true;
  }

  template<class Frame,class A,class Rows>
  bool respond(const Frame &f,const A &a,const Rows &support,
               const std::vector<double> &rhs,std::vector<double> &out,double tol) const {
    out.assign(owner.size(),0.);
    return scatter(f,a,support,rhs,[&](Index i,double x){out[i]=x;},tol);
  }

  // 中文：按完整非奇异连通块分发，保留主元次序、行序和原方程缺陷界，不按数值掩码裁剪。
  // Preserve pivoting, row order and the original-equation defect bound.
  // Scatter whole nonsingular connected components, never a numeric mask.
  template<class Frame,class A,class Rows,class Emit>
  bool scatter(const Frame &f,const A &a,const Rows &support,
               const std::vector<double> &rhs,Emit emit,double tol) const {
    if(support.size()>limit) return false;
    Index used[limit];unsigned count=0;
    for(auto r:support) {
      if(r>=owner.size()) return false;
      const Index id=owner[r];
      if(std::find(used,used+count,id)!=used+count) continue;
      used[count++]=id;
      auto &b=blocks[id];
      V v{};
      for(unsigned i=0;i<b.n;++i) v[i]=rhs[b.rows[i]];
      if(!b.solve(v)) return false;
      for(unsigned j=0;j<b.n;++j) emit(f.localForPrivate[b.cols[j]],v[j]);
      for(unsigned i=0;i<b.n;++i) {
        auto row=b.rows[i];
        long double s=0,m=0;
        auto begin=f.layout.rowPointers[row],end=f.layout.rowPointers[row+1];
        for(auto p=begin;p<end;++p) {
          auto term=static_cast<long double>(a[p])*v[position[f.layout.columnIndices[p]]];
          s+=term;m+=std::abs(term);
        }
        if(!std::isfinite(s) || !std::isfinite(m) ||
           std::abs(rhs[row]-s)>tol*std::max(1.,std::abs(rhs[row]))+
                (end-begin+2)*std::numeric_limits<double>::epsilon()*m) return false;
      }
    }
    return true;
  }
};
} // namespace marco::runtime::sundials::kinsol
