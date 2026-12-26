// Keep the old (id,index)->double getter ABI and its error policy.
// 调用者的坐标逐轴核验；不得将同形的相邻物理存储视为一个变量。
#include <cstdint>
#include <cstring>
extern "C" void _Massert_void_i1_pvoid_i64(bool,void*,uint64_t);
extern "C" double marcoReadOutputSlotsV1(int64_t id,const int64_t *idx,
     int64_t count,const int64_t *metadata,const void *const *storage) {
  if(id<0 || id>=count)return 0;
  // 中文：形状表首项为秩，其后依次给出各物理轴的长度。
  // Metadata entries contain the physical shape, with rank stored at [0].
  auto *m=metadata+metadata[id];
  uint64_t p=0;
  for(int64_t i=0;i<m[0];++i) {
    int64_t x=idx[i], n=m[2+i];
    if(x<0 || x>=n) {
      static char message[]="index out of bounds";
      _Massert_void_i1_pvoid_i64(false,message,1);
      return 0;
    }
    p=p*n+x;
  }
  auto *bytes=static_cast<const unsigned char*>(storage[id])+p*8;
  if(m[1]) {int64_t v;std::memcpy(&v,bytes,sizeof(v));return double(v);}
  double x;std::memcpy(&x,bytes,sizeof(x));return x;
}
