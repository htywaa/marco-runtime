// 中文：由原始行读取关系推导反馈稀疏模式和逐方向操作序列，结构可达性与试探数值无关。
// English: Derive feedback sparsity and direction programs from original row accesses. Structural reachability is independent of trial values.
#include "marco/Runtime/Solvers/KINSOL/ReconstructedNonlinearSystem.h"
#include "ReconstructedNonlinearBlocks.h"
#ifdef SUNDIALS_ENABLE
#include <algorithm>
#include <limits>
#include <vector>

namespace marco::runtime::sundials::kinsol {

bool ReconstructedNonlinearSystem::prepareFeedbackPattern(
    const HierarchicalLayoutView *hierarchy,const Charge &charge,Failure &failure) {
  const uint64_t n=layout.size,m=layout.feedbackColumns.size();
  auto multiply=[](uint64_t a,uint64_t b,uint64_t &result) {
    if(b && a>std::numeric_limits<uint64_t>::max()/b)return false;
    result=a*b;return true;
  };
  auto add=[](uint64_t &target,uint64_t value) {
    if(value>std::numeric_limits<uint64_t>::max()-target)return false;
    target+=value;return true;
  };
  failure=Failure::ResourceLimit;
  uint64_t edges=0,work=0,bytes=0,value,perDirection=0;
  // 中文：只消费已验证原CSR／DAG／条件块。这里是潜在导数路径的
  // 保守上界，不是另一套matching，也不读取当前数值或按零值推结构。
  // Derive a potential derivative-path upper bound from the validated source
  // CSR/DAG/condition blocks. This is neither a new matching nor a sparsity
  // proof from sampled numeric zeros. Charge before building the graph.
  for(const auto &definition:layout.definitions)
    if(!add(edges,layout.rowPointers[definition.row+1]-layout.rowPointers[definition.row]))return false;
  // initializeImplicit has proved the exact incidence of each condition
  // block, including every read through the definition DAG. A diagonal
  // inverse transports row j to its own column j, not the entire fibre.
  // 条件块由同一已验证布局产生，只有证实独立才逐坐标传递依赖。
  if (hierarchy && (!implicit || implicit->blocks.size()!=hierarchy->blocks.size())) {
    failure=Failure::InvalidBinding;return false;
  }
  uint64_t consumers=0;
  if(hierarchy)for(const auto &bound:implicit->blocks) {
    const auto &block=bound.layout;
    uint64_t rowEntries=0;
    for(auto row:block.rows)
      if(!add(rowEntries,layout.rowPointers[row+1]-layout.rowPointers[row]))return false;
    if(!multiply(rowEntries,bound.independent ? 1 : block.columns.size(),value) ||
       !add(edges,value) || !add(consumers,bound.independent ? block.columns.size() : 1))
      return false;
  }
  // Two traversals count then fill the same CSR. Charge both before building
  // the temporary graph; only one direction's reachability is resident.
  // 中文：先计数再填CSR，两遍均预付同一owner；仅驻留一个方向的可达性。
  if(!add(perDirection,n) || !add(perDirection,edges) ||
      !add(perDirection,layout.columnIndices.size()) || !add(perDirection,m) ||
      !multiply(perDirection,m,value) || !multiply(value,2,work) ||
      !add(work,edges) || !add(work,edges) || !add(work,n) ||
      !multiply(n,sizeof(std::vector<uint64_t>)+2*sizeof(uint64_t),bytes) ||
      !multiply(edges,sizeof(uint64_t),value) || !add(bytes,value) ||
      !multiply(m,sizeof(uint64_t),value) || !add(bytes,value) ||
      !charge(work,bytes))return false;
  std::vector<std::vector<uint64_t>> readers(n);
  std::vector<uint64_t> counts(n);
  auto visitEdges=[&](auto &&visitor) {
    for(const auto &d:layout.definitions)
      for(auto p=layout.rowPointers[d.row];p<layout.rowPointers[d.row+1];++p)
        if(layout.columnIndices[p]!=d.column)visitor(layout.columnIndices[p],d.column);
    if(hierarchy)for(const auto &bound:implicit->blocks) {
      const auto &block=bound.layout;
      for (size_t i=0;i<block.rows.size();++i) {
        const auto row=block.rows[i];
        for(auto p=layout.rowPointers[row];p<layout.rowPointers[row+1];++p) {
          const auto source=layout.columnIndices[p];
          if (bound.independent) visitor(source,block.columns[i]);
          else for(auto column:block.columns) visitor(source,column);
        }
      }
    }
  };
  visitEdges([&](uint64_t source,uint64_t){++counts[source];});
  for(uint64_t i=0;i<n;++i)readers[i].reserve(counts[i]);
  visitEdges([&](uint64_t source,uint64_t target){readers[source].push_back(target);});
  // 中文：复用出度缓冲区记录各方向的访问标记。
  // Reuse the outdegree workspace for per-direction visit stamps.
  std::fill(counts.begin(),counts.end(),0);
  std::vector<uint64_t> pending;
  pending.reserve(n);
  const bool keepSupport = implicit && !implicit->feedbackSupport[0].empty();
  if (keepSupport) {
    for (auto &word : implicit->feedbackSupport) std::fill(word.begin(),word.end(),0);
  }
  uint64_t visit = 0;
  auto trace=[&](uint64_t direction, bool recordMask) {
    ++visit;
    pending.clear();
    auto root=layout.feedbackColumns[direction];
    counts[root]=visit;
    pending.push_back(root);
    for(uint64_t cursor=0;cursor<pending.size();++cursor)
      for(auto target:readers[pending[cursor]])
        if(counts[target]!=visit) {
          counts[target]=visit;
          pending.push_back(target);
        }
    // 中文：只有第二次已计费的遍历才保存可达集；用计数缓冲区记录访问代次，避免逐方向反复清零。
    // Only the second pre-charged traversal writes persistent reachability.
    // Reusing the old count buffer for visit stamps replaces 2*m full clears
    // by three n-length clears and at most m*n support updates (m >= 4).
    if (recordMask && keepSupport) {
      auto &word=implicit->feedbackSupport[(direction/64)%2];
      const auto bit=uint64_t{1} << (direction%64);
      for (auto column:pending) word[column] |= bit;
    }
  };
  auto contains=[&](uint64_t row) {
    for(auto p=layout.rowPointers[row];p<layout.rowPointers[row+1];++p)
      if(counts[layout.columnIndices[p]]==visit)return true;
    return false;
  };
  uint64_t nonzeros=0;
  uint64_t operationBound=0;
  // Count actual reachable writes and consumers. Count/fill use the existing
  // two CSR searches. Dense graphs can retain the charged generic traversal.
  // 中文：依原图计数后才分配，不按 n×m 扩张，也不根据当前数值裁剪。
  const uint64_t blocks=hierarchy ? hierarchy->blocks.size() : 0;
  bool sparsePlan=keepSupport || !hierarchy;
  auto countOperations=[&](auto emit) {
    for(size_t i=0;i<layout.definitions.size();++i)
      if(counts[layout.definitions[i].column]==visit) emit(i);
    size_t id=layout.definitions.size();
    if(hierarchy)for(const auto &bound:implicit->blocks) {
      const auto &cols=bound.layout.columns;
      if(bound.independent
            ? std::any_of(cols.begin(),cols.end(),[&](auto c){return counts[c]==visit;})
            : counts[cols.front()]==visit)
        emit(id);
      ++id;
    }
  };
  std::vector<uint64_t> rowCounts(m,0);
  for(uint64_t direction=0;direction<m;++direction) {
    trace(direction,false);
    // 中文：每个已纳入的定义或条件块都有独立的可达坐标，待处理表已对这些坐标去重。
    // Each admitted definition or condition block owns a distinct reached
    // coordinate. pending already contains those coordinates exactly once.
    if(sparsePlan) sparsePlan=add(operationBound,pending.size());
    for(uint64_t row=0;row<m;++row)
      if(contains(layout.feedbackRows[row])) {
        if(!add(nonzeros,1))return false;
        ++rowCounts[row];
      }
  }
  if(nonzeros>static_cast<uint64_t>(std::numeric_limits<sunindextype>::max()))return false;
  // 中文：CSR容量在路径分析后按实际上界收费，仍属同一owner；
  // 临时图在此函数结束销毁，只有索引和逐trial原值缓冲留在Core。
  // Charge the resulting CSR capacity on the same owner. Temporary path
  // analysis dies here; only indices and a current-J buffer remain in Core.
  if(!multiply(nonzeros,sizeof(sunindextype)+sizeof(double),bytes) ||
      !multiply(m+1,sizeof(sunindextype),value) || !add(bytes,value) ||
      !multiply(m,sizeof(uint64_t),value) || !add(bytes,value) ||
      !charge(nonzeros,bytes))return false;
  feedbackPatternRows.reserve(m+1);feedbackPatternColumns.reserve(nonzeros);
  feedbackPatternRows.push_back(0);
  for(auto count:rowCounts)
    feedbackPatternRows.push_back(feedbackPatternRows.back()+count);
  feedbackPatternColumns.resize(nonzeros);
  if(sparsePlan) {
    uint64_t capacity=0, storage=0, inspected=0;
    // A structural index is optional. Cap it with the size of the input graph
    // and its admitted feedback CSR; leave a dense dependency relation streamed.
    // 中文：按原图和反馈 CSR 大小限制附加索引，稠密情况沿用原逐列执行。
    sparsePlan=add(operationBound,nonzeros) && add(capacity,n) && add(capacity,edges) &&
        add(capacity,nonzeros) && multiply(capacity,8,capacity) && operationBound<=capacity &&
        add(storage,operationBound) && add(storage,m+1) &&
        add(storage,nonzeros) && multiply(storage,sizeof(uint64_t),storage) &&
        multiply(m,layout.definitions.size()+consumers,inspected) &&
        add(inspected,operationBound) && add(inspected,nonzeros);
    if(sparsePlan && charge(inspected,storage)) {
      directionStarts.reserve(m+1);directionStarts.push_back(0);
      directionSteps.reserve(operationBound);
      feedbackSlots.resize(nonzeros);
    } else sparsePlan=false;
  }
  // Build a temporary coordinate-to-consumer CSR only after the mandatory
  // feedback CSR has been charged. A denied directory keeps the original
  // ordered emitter. No numerical value participates in this index.
  // 必需反馈布局先计费。可选索引只保存原有指令序号，不读数值。
  const uint64_t definitions=layout.definitions.size();
  const uint64_t feedbackBegin=definitions+blocks;
  if(!sparsePlan) feedbackSlots.resize(m);
  std::vector<uint64_t> consumerStarts,consumerIds,emitted;
  if (sparsePlan) {
    uint64_t entries=definitions,totalIds=feedbackBegin;
    bool fits=add(entries,consumers) && add(totalIds,m);
    for(auto row:layout.feedbackRows)
      fits=fits && add(entries,layout.rowPointers[row+1]-layout.rowPointers[row]);
    uint64_t cells=0, indexWork=0, indexBytes=0, sortWork=0;
    uint64_t levels=1;
    for(auto k=totalIds;k>1;k>>=1) ++levels;
    // 中文：两次方向搜索已覆盖原读取访问，仍须另计索引构造和各切片排序成本。
    // Both direction searches already pay for visiting the original reads.
    // Also pay for constructing the index and ordering each admitted slice.
    fits=fits && add(cells,n) && add(cells,n) && add(cells,1) &&
        add(cells,entries) && add(cells,totalIds) &&
        multiply(cells,sizeof(uint64_t),indexBytes) &&
        multiply(operationBound,8*levels,sortWork) &&
        add(indexWork,sortWork) && add(indexWork,cells) &&
        add(indexWork,entries) && add(indexWork,entries);
    if(fits && charge(indexWork,indexBytes)) {
      consumerStarts.assign(n+1,0);
      auto enumerate=[&](auto append) {
        for(uint64_t i=0;i<definitions;++i) append(layout.definitions[i].column,i);
        // One block instruction regardless of how many lanes were reached.
        // 共享消费者编号，沿用原排序和去重，非首列触发也不能漏解。
        for(uint64_t i=0;i<blocks;++i) {
          const auto &b=implicit->blocks[i];
          if(b.independent)
            for(auto column:b.layout.columns) append(column,definitions+i);
          else append(b.layout.columns.front(),definitions+i);
        }
        for(uint64_t i=0;i<m;++i) {
          auto row=layout.feedbackRows[i];
          for(auto p=layout.rowPointers[row];p<layout.rowPointers[row+1];++p)
            append(layout.columnIndices[p],feedbackBegin+i);
        }
      };
      enumerate([&](uint64_t col,uint64_t){++consumerStarts[col+1];});
      for(uint64_t col=0;col<n;++col) consumerStarts[col+1]+=consumerStarts[col];
      if (consumerStarts.back()!=entries) {failure=Failure::InvalidBinding;return false;}
      consumerIds.resize(entries);
      std::vector<uint64_t> cursor(consumerStarts.begin(),consumerStarts.end()-1);
      enumerate([&](uint64_t col,uint64_t id){consumerIds[cursor[col]++]=id;});
      emitted.assign(totalIds,UINT64_MAX);
    }
  }
  std::fill(rowCounts.begin(),rowCounts.end(),0);
  for(uint64_t direction=0;direction<m;++direction) {
    trace(direction,!sparsePlan);
    if(!consumerStarts.empty()) {
      auto &steps=directionSteps;
      const auto start=steps.size();
      for(auto col:pending)
        for(auto p=consumerStarts[col];p<consumerStarts[col+1];++p) {
          const auto id=consumerIds[p];
          if(emitted[id]==direction) continue;
          emitted[id]=direction;
          // 中文：追加前以独立计数的 CSR 和可达坐标表双重限界，避免无效布局越界。
          // The independently counted CSR and the reachable coordinate list
          // bound the slice before append, including on malformed layout.
          if(steps.size()>=operationBound) {failure=Failure::InvalidBinding;return false;}
          steps.push_back(id);
        }
      std::sort(steps.begin()+start,steps.end());
      for(auto it=std::lower_bound(steps.begin()+start,steps.end(),feedbackBegin);
          it!=steps.end();++it) {
        const auto row=*it-feedbackBegin;
        const auto pos=feedbackPatternRows[row]+rowCounts[row]++;
        if(pos>=uint64_t(feedbackPatternRows[row+1])) {failure=Failure::InvalidBinding;return false;}
        feedbackPatternColumns[pos]=direction;
        feedbackSlots[pos]=row;
        *it=feedbackBegin+pos;
      }
      directionStarts.push_back(steps.size());
      continue;
    }
    if(sparsePlan) countOperations([&](size_t id){directionSteps.push_back(id);});
    for(uint64_t row=0;row<m;++row) {
      if(contains(layout.feedbackRows[row])) {
        const uint64_t pos=feedbackPatternRows[row]+rowCounts[row]++;
        if(pos>=uint64_t(feedbackPatternRows[row+1])) {failure=Failure::InvalidBinding;return false;}
        feedbackPatternColumns[pos]=direction;
        if(sparsePlan) {
          feedbackSlots[pos]=row;
          directionSteps.push_back(feedbackBegin+pos);
        }
      }
    }
    if(sparsePlan) directionStarts.push_back(directionSteps.size());
  }
  if(sparsePlan && directionSteps.size()>operationBound) {
    failure=Failure::InvalidBinding;return false;
  }
  for (uint64_t row=0;row<m;++row)
    if (feedbackPatternRows[row]+rowCounts[row]!=uint64_t(feedbackPatternRows[row+1])) {
      failure=Failure::InvalidBinding;
      return false;
    }
  rawFeedbackJacobian.resize(nonzeros);
  failure=Failure::None;
  return true;
}
} // namespace marco::runtime::sundials::kinsol
#endif
