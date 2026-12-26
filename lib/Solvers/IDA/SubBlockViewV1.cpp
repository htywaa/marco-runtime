// 中文：沿最后一轴优先解码切片序号，按物理形状换算地址，全部验界后才返回结果。
// English: Decode slice ordinals last axis first, compute offsets in the physical shape and publish only after all bounds checks.
#include "SubBlockViewV1.h"
#include <algorithm>
#include <limits>

extern "C" int32_t marcoVarSliceOffsetV1(const MarcoVarSliceViewV1 *v,uint64_t handle,
    uint32_t rank,const uint64_t *shape,uint64_t ordinal,uint64_t *offset,uint64_t *size) {
  if (!v || v->physicalVarHandle!=handle || v->rank!=rank || v->reserved ||
      rank>MARCO_SLICE_VIEW_MAX_RANK_V1 || (rank && !shape) ||
      !offset || !size || offset==size) return -1;
  uint64_t linear=0, pitch=1, count=1;
  for (uint32_t j=rank;j>0;--j) {
    const auto k=j-1;
    if (v->begin[k]<0 || v->end[k]<=v->begin[k] || v->stride[k]<1 ||
        uint64_t(v->end[k])>shape[k] || pitch>UINT64_MAX/shape[k]) return -2;
    uint64_t n=1+uint64_t(v->end[k]-1-v->begin[k])/uint64_t(v->stride[k]);
    uint64_t x=uint64_t(v->begin[k])+(ordinal%n)*uint64_t(v->stride[k]);
    linear+=pitch*x;
    count*=n;
    pitch*=shape[k];
    ordinal/=n;
  }
  if (ordinal) return -3;
  *offset=linear;
  *size=count;
  return 0;
}

namespace marco::runtime::sundials::ida {
// 中文：首槽的块标记只计一次覆盖义务，每个坐标另有独立的写入标记。
// English: A marker at the first slot charges coverage once per block. Each coordinate has its own write bit.
bool SliceWriters::write(uint64_t base,uint64_t n,uint64_t delta) {
  if (failed || !n || base>claimed.size() || n>claimed.size()-base ||
      delta>=n || (claimed[base+delta]&1)) {
    failed=true;
    return false;
  }
  if (!(claimed[base]&2)) {
    claimed[base]|=2;
    outstanding+=n;
  }
  claimed[base+delta]|=1;
  --outstanding;
  return true;
}

bool bindSliceRows(SliceWriters &writers,uint64_t handle,uint64_t rank,
    const uint64_t *shape,uint64_t base,uint64_t eq,uint64_t row,uint64_t count,
    const SliceRows &rows,uint64_t owner,SliceMap actual,
    std::vector<uint64_t> &conditionRows,std::vector<uint64_t> &conditionColumns) {
  if (!count || (rank && !shape) || row>rows.size() || count>rows.size()-row ||
      (actual && owner!=handle)) return false;
  uint64_t variableSize=1;
  for (uint64_t k=0;k<rank;++k) {
    if (!shape[k] || variableSize>UINT64_MAX/shape[k]) return false;
    variableSize*=shape[k];
  }
  // Keep R3p's chart order on an entire block. Only a strict subimage needs M.
  // 整块沿用原图坐标顺序。真子集必须存在当前组的实际配对。
  if (count==variableSize) actual=nullptr;
  else if (count>variableSize || !actual || rank>MARCO_SLICE_VIEW_MAX_RANK_V1)
    return false;
  MarcoVarSliceViewV1 point{handle,static_cast<uint32_t>(rank),0,{},{},{}};
  uint64_t coords[MARCO_SLICE_VIEW_MAX_RANK_V1];
  for (uint64_t i=0;i<count;++i) {
    if (rows[row+i].first!=eq) return false;
    uint64_t flat=i;
    if (actual) {
      // A certified piece need not be a rectangle. Consume its exact map in
      // the original row order, one singleton per already scalarized row.
      // M 可为带孔的多片映射。沿已有标量行逐点建栈上视图，不取外包。
      std::fill_n(coords,rank,UINT64_MAX);
      actual(rows[row+i].second.data(),coords);
      for (uint32_t k=0;k<rank;++k) {
        if (coords[k]>=INT64_MAX) return false;
        point.begin[k]=int64_t(coords[k]);
        point.end[k]=int64_t(coords[k])+1;
        point.stride[k]=1;
      }
      uint64_t width=0;
      if (marcoVarSliceOffsetV1(&point,handle,rank,shape,0,&flat,&width) || width!=1)
        return false;
    }
    if (!writers.write(base,variableSize,flat)) return false;
    conditionRows.push_back(row+i);
    conditionColumns.push_back(base+flat);
  }
  return true;
}
} // namespace marco::runtime::sundials::ida
