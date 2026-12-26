// 中文：将源端仿射证书绑定到活动角色，在固定外部输入下恢复私有坐标并核验原行。
// English: Bind the source affine certificate to active roles, recover private coordinates at fixed inputs and verify the original rows.
#include "PublicationAffineExecution.h"
#ifdef SUNDIALS_ENABLE
#include "FixedTimeExecution.h"
#include "ConstraintExecutionRuntime.h"
#include "C2ReconstructionRuntime.h"
#include "SourceAffineSolve.h"
#include "marco/Runtime/Solvers/IDA/Instance.h"
#include "marco/Runtime/Support/MemoryManagement.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <tuple>
#include <cstdio>
#include <cstdlib>

namespace marco::runtime::sundials::ida {
// 中文：登记描述与数值解有不同有效期，后者还取决于当前试探的全部输入。
// English: Registration metadata outlives individual solutions, which also depend on all inputs to the current trial.
struct PublicationAffineExecution::Storage {
  struct DirectInput {
    Equation equation;
    Variable variable;
    MarcoIDAPublicationAccess access;
    MarcoIDAPublicationInputValue evaluate;
    std::vector<int64_t> rows;
    std::vector<uint64_t> indices, offsets;
  };
  std::vector<DirectInput> directInputs;
  std::vector<size_t> directOrder;
  std::vector<uint8_t> completedOuterColumns;
  // 中文：坐标在下次准备前固定，只绑定访问器，实际值仍属当前试探。
  // A coordinate is immutable until prepare() replaces this basis. Only
  // the accessor is bound here. The pointee belongs to the current trial.
  struct Coordinate {
    Variable variable;
    std::vector<uint64_t> indices;
    bool rate;
    BoundRead read{};
    BoundWrite write{};
  };
  struct Buffers {
    std::vector<uint64_t> ids;
    std::vector<std::pair<double *, uint64_t>> spans;
  };
  struct Row { Equation equation; std::vector<int64_t> indices; };
  struct Entry { uint64_t row, column; const Buffers *seeds; };
  std::vector<Variable> variables;
  std::vector<Equation> equations;
  std::vector<uint8_t> rates, mask;
  std::vector<MarcoIDAPublicationDefinitionV2> definitions;
  std::vector<std::vector<Variable>> definitionDependencies;
  std::vector<Coordinate> coordinates;
  std::vector<Row> rows;
  std::vector<structured::Run> residualRuns;
  std::vector<double> origin;
  std::vector<Entry> entries;
  struct PartialFamily {
    Equation row;
    Variable column;
    bool rate;
    const void *original, *seeded;
  };
  using PartialKey = std::tuple<Equation,Variable,uint64_t,uint64_t>;
  struct PartialSlot {
    PartialKey key;
    size_t sourceSlot;
    size_t family;
    bool rate;
  };
  std::vector<PartialFamily> partialFamilies;
  std::vector<PartialSlot> partialSlots;
  bool partialRegistrationSeen{false};
  const bool observePartials{std::getenv("MARCO_PUBLICATION_PARTIAL_PROBE") != nullptr};
  uint64_t physicalReads{0}, rateReads{0}, crossReads{0};
  uint64_t localRowReads{0}, localResponseReads{0};
  std::vector<uint64_t> selected;
  std::map<std::vector<uint64_t>,Buffers> seedCapacity;
  ModelEventsRegistryV1::State events;
  SourceAffineSolve::Trial trial{};
  std::unique_ptr<SourceAffineSolve> solve;
  N_Vector point{nullptr}, residual{nullptr};
  uint64_t epoch{0}, generation{0}, eventGeneration{0};
  bool active{false}, complete{false};
  std::string failure;
  ~Storage() { if(point) N_VDestroy(point); if(residual) N_VDestroy(residual); }
};

PublicationAffineExecution::PublicationAffineExecution(IDAInstance &owner)
    : owner(owner), data(std::make_unique<Storage>()) {}
PublicationAffineExecution::~PublicationAffineExecution() {
  if (data->observePartials) {
    std::fprintf(stderr,"[source-partials] families=%zu slots=%zu physical=%llu rate=%llu cross=%llu\n",
        data->partialFamilies.size(),data->partialSlots.size(),
        (unsigned long long)data->physicalReads,(unsigned long long)data->rateReads,
        (unsigned long long)data->crossReads);
    std::fprintf(stderr,"[source-partial-consumers] local_rows=%llu local_response=%llu\n",
        (unsigned long long)data->localRowReads,(unsigned long long)data->localResponseReads);
  }
}
const std::string &PublicationAffineExecution::error() const { return data->failure; }
const std::vector<uint64_t> &PublicationAffineExecution::sourceVariables() const {
  return data->variables;
}
const std::vector<uint64_t> &PublicationAffineExecution::sourceEquations() const {
  return data->equations;
}
bool PublicationAffineExecution::matchesActiveRoles() const {
  for(size_t i=0;i<data->variables.size();++i) {
    auto v=data->variables[i];
    if(bool(data->rates[i])!=bool(owner.stateVariablesMapping.count(v)) ||
       (data->rates[i] && owner.isLocalVariable(v))) return false;
  }
  return true;
}

bool PublicationAffineExecution::coversRatesOnly() const {
  return data->directInputs.empty() && !data->rates.empty() &&
         std::all_of(data->rates.begin(), data->rates.end(),
                     [](uint8_t rate) { return rate == 1; });
}

int32_t PublicationAffineExecution::bindPartials(uint32_t version, uint32_t bytes,
    uint64_t count, const MarcoIDAPublicationPartialV1 *rows) {
  auto &s = *data;
  if (version != 1 || bytes != sizeof(*rows))
    return MARCO_IDA_AFFINE_V1_VERSION;
  if (s.partialRegistrationSeen || !rows || !count ||
      __uint128_t(count) > __uint128_t(s.equations.size()) * s.variables.size() ||
      count > SIZE_MAX / sizeof(Storage::PartialFamily))
    return MARCO_IDA_AFFINE_V1_BINDING;
  for (uint64_t i = 0; i < count; ++i) {
    const auto &r = rows[i];
    if (r.rowOrdinal >= s.equations.size() || r.variableOrdinal >= s.variables.size() ||
        (i && std::tie(r.rowOrdinal,r.variableOrdinal) <=
              std::tie(rows[i-1].rowOrdinal,rows[i-1].variableOrdinal)))
      return MARCO_IDA_AFFINE_V1_BINDING;
    const auto eq = s.equations[r.rowOrdinal], var = s.variables[r.variableOrdinal];
    if (eq >= owner.jacobianFunctions.size() || var >= owner.jacobianFunctions[eq].size())
      return MARCO_IDA_AFFINE_V1_BINDING;
    const auto &callbacks = owner.jacobianFunctions[eq];
    auto seeded = callbacks.independentSeeds.find(var);
    const void *actualSeed = seeded == callbacks.independentSeeds.end() ? nullptr :
        reinterpret_cast<const void *>(seeded->second.evaluate);
    if (!r.original || reinterpret_cast<const void *>(callbacks[var].first) != r.original ||
        r.seeded != actualSeed || (s.rates[r.variableOrdinal] && !r.seeded))
      return MARCO_IDA_AFFINE_V1_BINDING;
  }
  s.partialRegistrationSeen = true;
  if (!owner.chargeBatchAnalysis(count + 1, count * sizeof(Storage::PartialFamily)))
    return MARCO_IDA_AFFINE_V1_SUCCESS;
  s.partialFamilies.reserve(count);
  for (uint64_t i = 0; i < count; ++i) {
    const auto &r = rows[i];
    s.partialFamilies.push_back({s.equations[r.rowOrdinal],s.variables[r.variableOrdinal],
                                 bool(s.rates[r.variableOrdinal]),r.original,r.seeded});
  }
  std::sort(s.partialFamilies.begin(),s.partialFamilies.end(),[](const auto &a, const auto &b) {
    return std::tie(a.row,a.column) < std::tie(b.row,b.column);
  });
  return MARCO_IDA_AFFINE_V1_SUCCESS;
}

bool PublicationAffineExecution::hasSharedPartials() const {
  return !data->partialSlots.empty();
}

int PublicationAffineExecution::readPartial(uint64_t generation, uint64_t equation,
    uint64_t row, uint64_t variable, uint64_t column, bool rate, double &value,
    PartialConsumer consumer) const {
  auto &s = *data;
  if (!generation || s.partialSlots.empty()) return 0;
  if (generation != s.generation || !s.complete || s.active || s.eventGeneration ||
      !s.solve || s.trial.epoch != owner.basisEpoch) return -1;
  const Storage::PartialKey key{equation,variable,row,column};
  auto slot = std::lower_bound(s.partialSlots.begin(),s.partialSlots.end(),key,
      [](const auto &entry, const auto &k) { return entry.key < k; });
  if (slot == s.partialSlots.end() || slot->key != key || slot->rate != rate) return 0;
  const auto &family = s.partialFamilies[slot->family];
  const auto &callbacks = owner.jacobianFunctions[equation];
  if (!owner.jacobianRegistrationValid || variable >= callbacks.size() ||
      reinterpret_cast<const void *>(callbacks[variable].first) != family.original)
    return -1;
  if (rate) {
    auto seeds = callbacks.independentSeeds.find(variable);
    if (seeds == callbacks.independentSeeds.end() ||
        reinterpret_cast<const void *>(seeds->second.evaluate) != family.seeded)
      return -1;
  }
  if (!s.solve->readSourceCoefficient(s.trial,slot->sourceSlot,value) || !std::isfinite(value))
    return -1;
  if (s.observePartials) {
    ++(rate ? s.rateReads : s.physicalReads);
    if (owner.isLocalEquation(equation) != owner.isLocalVariable(variable)) ++s.crossReads;
    if (consumer == PartialConsumer::LocalRows) ++s.localRowReads;
    if (consumer == PartialConsumer::LocalResponse) ++s.localResponseReads;
  }
  return 1;
}

std::unique_ptr<PublicationAffineExecution> PublicationAffineExecution::create(
    IDAInstance &owner,const MarcoIDAPublicationAffineV1 &d,int32_t &status) {
  status=MARCO_IDA_AFFINE_V1_BINDING;
  if(d.version!=1 || d.descriptorBytes!=sizeof(d)) {
    status=MARCO_IDA_AFFINE_V1_VERSION;return nullptr;
  }
  if(owner.initialized || !d.variableCount || !d.equationCount ||
      !d.variables || !d.equations || !d.rateVariables ||
      d.variableCount>owner.variablesDimensions.size() ||
      d.equationCount>owner.equationRanges.size()) return nullptr;
  __uint128_t work=__uint128_t(d.variableCount)*d.variableCount+
      __uint128_t(d.equationCount)*d.equationCount+1;
  __uint128_t bytes=sizeof(PublicationAffineExecution)+sizeof(Storage)+
      __uint128_t(d.variableCount)*9+__uint128_t(d.equationCount)*8;
  if(work>UINT64_MAX || bytes>UINT64_MAX ||
      !owner.chargeRequiredPreparation(uint64_t(work),uint64_t(bytes))) {
    status=MARCO_IDA_AFFINE_V1_RESOURCE;return nullptr;
  }
  uint64_t columns=0,rows=0;
  bool hasRate=false;
  for(uint64_t i=0;i<d.variableCount;++i) {
    auto v=d.variables[i];
    if(v>=owner.variablesDimensions.size() || d.rateVariables[i]>1 ||
        bool(d.rateVariables[i])!=bool(owner.stateVariablesMapping.count(v)) ||
        std::find(d.variables,d.variables+i,v)!=d.variables+i) return nullptr;
    const auto size=owner.getVariableFlatSize(v);
    if(!size || columns>UINT64_MAX-size) return nullptr;
    columns+=size;hasRate|=bool(d.rateVariables[i]);
  }
  for(uint64_t i=0;i<d.equationCount;++i) {
    auto e=d.equations[i];
    if(e>=owner.equationRanges.size() || !owner.residualFunctions[e] ||
        std::find(d.equations,d.equations+i,e)!=d.equations+i) return nullptr;
    const auto size=owner.getDeclaredEquationFlatSize(e);
    if(!size || rows>UINT64_MAX-size) return nullptr;
    rows+=size;
  }
  if(!hasRate || rows!=columns) return nullptr;
  auto result=std::unique_ptr<PublicationAffineExecution>(new PublicationAffineExecution(owner));
  result->data->variables.assign(d.variables,d.variables+d.variableCount);
  result->data->equations.assign(d.equations,d.equations+d.equationCount);
  result->data->rates.assign(d.rateVariables,d.rateVariables+d.variableCount);
  status=MARCO_IDA_AFFINE_V1_SUCCESS;
  return result;
}

std::unique_ptr<PublicationAffineExecution> PublicationAffineExecution::create(
    IDAInstance &owner,const MarcoIDAPublicationAffineV2 &d,int32_t &status) {
  status=MARCO_IDA_AFFINE_V1_VERSION;
  if(d.version!=2 || d.descriptorBytes!=sizeof(d)) return nullptr;
  status=MARCO_IDA_AFFINE_V1_BINDING;
  if(d.definitionCount>d.variableCount || (d.definitionCount && !d.definitions)) return nullptr;
  MarcoIDAPublicationAffineV1 source{1,sizeof(source),d.variableCount,d.equationCount,
      d.variables,d.equations,d.rateVariables};
  auto result=create(owner,source,status);
  if(!result) return nullptr;
  __uint128_t work=__uint128_t(d.definitionCount)*(d.variableCount+d.equationCount+1)+1;
  __uint128_t bytes=__uint128_t(d.definitionCount)*sizeof(MarcoIDAPublicationDefinitionV2);
  if(work>UINT64_MAX || bytes>UINT64_MAX ||
      !owner.chargeRequiredPreparation(uint64_t(work),uint64_t(bytes))) {
    status=MARCO_IDA_AFFINE_V1_RESOURCE;return nullptr;
  }
  for(uint64_t i=0;i<d.definitionCount;++i) {
    const auto &definition=d.definitions[i];
    if(definition.order!=i || definition.reserved || !definition.access ||
       (definition.diagonal!=1 && definition.diagonal!=-1) ||
       std::find(d.variables,d.variables+d.variableCount,definition.variable)==d.variables+d.variableCount ||
       std::find(d.equations,d.equations+d.equationCount,definition.equation)==d.equations+d.equationCount) {
      status=MARCO_IDA_AFFINE_V1_BINDING;return nullptr;
    }
  }
  if(d.definitionCount)
    result->data->definitions.assign(d.definitions,d.definitions+d.definitionCount);
  status=MARCO_IDA_AFFINE_V1_SUCCESS;return result;
}

std::unique_ptr<PublicationAffineExecution> PublicationAffineExecution::create(
    IDAInstance &owner,const MarcoIDAPublicationAffineV3 &d,int32_t &status) {
  status=MARCO_IDA_AFFINE_V1_VERSION;
  if(d.version!=3 || d.descriptorBytes!=sizeof(d)) return nullptr;
  status=MARCO_IDA_AFFINE_V1_BINDING;
  if(!d.dependencyOffsets || (d.dependencyCount && !d.dependencyVariables) ||
     d.definitionCount>d.variableCount ||
     __uint128_t(d.dependencyCount)>__uint128_t(d.definitionCount)*d.variableCount)
    return nullptr;
  MarcoIDAPublicationAffineV2 base{2,sizeof(base),d.variableCount,d.equationCount,
      d.variables,d.equations,d.rateVariables,d.definitionCount,d.definitions};
  auto result=create(owner,base,status);
  if(!result) return nullptr;
  __uint128_t work=__uint128_t(d.dependencyCount)*(d.variableCount+1)+d.definitionCount+1;
  __uint128_t bytes=__uint128_t(d.dependencyCount)*sizeof(Variable)+
      __uint128_t(d.definitionCount)*sizeof(std::vector<Variable>);
  if(work>UINT64_MAX || bytes>UINT64_MAX ||
     !owner.chargeRequiredPreparation(uint64_t(work),uint64_t(bytes))) {
    status=MARCO_IDA_AFFINE_V1_RESOURCE;return nullptr;
  }
  status=MARCO_IDA_AFFINE_V1_BINDING;
  if(d.dependencyOffsets[0] || d.dependencyOffsets[d.definitionCount]!=d.dependencyCount)
    return nullptr;
  auto &dependencies=result->data->definitionDependencies;
  dependencies.resize(d.definitionCount);
  for(uint64_t i=0;i<d.definitionCount;++i) {
    auto first=d.dependencyOffsets[i],last=d.dependencyOffsets[i+1];
    if(first>last || last>d.dependencyCount) return nullptr;
    for(auto j=first;j<last;++j) {
      auto v=d.dependencyVariables[j];
      if(std::find(d.variables,d.variables+d.variableCount,v)==d.variables+d.variableCount ||
         std::find(dependencies[i].begin(),dependencies[i].end(),v)!=dependencies[i].end())
        return nullptr;
      dependencies[i].push_back(v);
    }
  }
  status=MARCO_IDA_AFFINE_V1_SUCCESS;return result;
}

bool PublicationAffineExecution::prepare() {
  auto &s=*data;
  auto fail=[&](const char *text){s.failure=text;return false;};
  if(s.solve && s.epoch==owner.basisEpoch) return true;
  s.complete=false;s.solve.reset();
  if(!owner.initialized || !owner.jacobianRegistrationValid ||
      !owner.modelEvents.isInitialized() || !owner.modelEvents.hasCompleteCheckpoint())
    return fail("source-affine invalid initialized registry or event side");
  if(!matchesActiveRoles()) return fail("source-affine stale role binding");
  uint64_t points=0,rows=0,rank=1;
  for(Variable v=0;v<owner.variablesDimensions.size();++v) {
    // getVariableFlatSize is the OUTER integration layout and intentionally
    // returns zero for a local C2 variable. Publication recovery retains those
    // registered coordinates; count the same immutable dimensions enumerated
    // below, with the existing checked accounting arithmetic.
    // 中文：完整恢复含local存储，不能把外层向量的零宽度当作声明域。
    uint64_t size=1;
    for(auto extent:owner.variablesDimensions[v])
      if(!PreparationAccounting::multiply(size,extent,size))
        return fail("resource_limit: source-affine registered storage extent");
    const auto factor=owner.stateVariablesMapping.count(v)?2:1;
    if(size>UINT64_MAX/factor || points>UINT64_MAX-size*factor)
      return fail("resource_limit: source-affine point extent");
    points+=size*factor;rank=std::max<uint64_t>(rank,owner.getVariableRank(v));
  }
  for(auto e:s.equations) {
    const auto size=owner.getDeclaredEquationFlatSize(e);
    if(rows>UINT64_MAX-size) return fail("resource_limit: source-affine row extent");
    rows+=size;rank=std::max<uint64_t>(rank,owner.getEquationRank(e));
  }
  // Bound raw-access traversal and descriptor storage BEFORE asking the
  // existing access producer to enumerate coordinates. No graph per element.
  // 中文：原访问迭代前预计上界；仅数值CSR坐标，不创建逐元素语义图。
  __uint128_t work=__uint128_t(rows)*(points+1)*(rank+1)+__uint128_t(points)*3+1;
  __uint128_t bytes=__uint128_t(rows)*(points+1)*(64+8*rank)+
      __uint128_t(points)*(64+8*rank+sizeof(BoundRead)+sizeof(BoundWrite))+__uint128_t(owner.scalarVariablesNumber)*17;
  if(work>UINT64_MAX || bytes>UINT64_MAX ||
      !owner.chargeRequiredPreparation(uint64_t(work),uint64_t(bytes)))
    return fail("resource_limit: source-affine registered layout");
  s.coordinates.clear();s.rows.clear();s.entries.clear();s.selected.clear();
  s.partialSlots.clear();
  s.mask.assign(owner.scalarVariablesNumber,0);
  std::map<JacobianColumn,uint64_t> pointIndex,selectedIndex;
  for(Variable v=0;v<owner.variablesDimensions.size();++v) {
    const bool rate=owner.stateVariablesMapping.count(v);
    const auto &dimensions=owner.variablesDimensions[v];
    for(auto it=dimensions.indicesBegin(),end=dimensions.indicesEnd();it!=end;++it) {
      std::vector<uint64_t> index(*it,*it+dimensions.rank());
      pointIndex.emplace(JacobianColumn(v,index),s.coordinates.size());
      s.coordinates.push_back({v,index,rate});
    }
  }
  for(auto v:owner.stateVariablesMapping) {
    const auto &dimensions=owner.variablesDimensions[v.first];
    for(auto it=dimensions.indicesBegin(),end=dimensions.indicesEnd();it!=end;++it)
      s.coordinates.push_back({v.first,std::vector<uint64_t>(*it,*it+dimensions.rank()),false});
  }
  for(size_t i=0;i<s.variables.size();++i) {
    auto v=s.variables[i];
    const auto &dimensions=owner.variablesDimensions[v];
    for(auto it=dimensions.indicesBegin(),end=dimensions.indicesEnd();it!=end;++it) {
      std::vector<uint64_t> index(*it,*it+dimensions.rank());
      const auto found=pointIndex.find({v,index});
      if(found==pointIndex.end()) return fail("source-affine missing registered coordinate");
      selectedIndex.emplace(JacobianColumn(v,index),s.selected.size());
      s.selected.push_back(found->second);
      if(s.rates[i]) {
        auto offset=owner.variableOffsets[v]+getVariableFlatIndex(dimensions,index);
        if(offset>=s.mask.size()) return fail("source-affine stale outer rate layout");
        s.mask[offset]=1;
      }
    }
  }
  for (auto &c : s.coordinates) {
    if (c.rate) {
      const auto derivative = owner.stateVariablesMapping.at(c.variable);
      c.read = owner.derivativeVariablesGetters.at(derivative);
      c.write = owner.derivativeVariablesSetters.at(derivative);
    } else {
      c.read = owner.algebraicAndStateVariablesGetters.at(c.variable);
      c.write = owner.algebraicAndStateVariablesSetters.at(c.variable);
    }
    if (!c.read) return fail("source-affine absent reader");
  }
  for (auto i : s.selected)
    if (!s.coordinates[i].write) return fail("source-affine absent writer");
  // Only active private scopes with the same registered residual are eligible.
  // The affine solve installs +0 for selected coordinates. No value survives
  // this source invocation, and input columns still use the live trial.
  // 仿射原点只清已选坐标，未选列来自当前试探。跨基重建布局。
  s.residualRuns.clear();s.origin.clear();
  // Resolve one family per vectorized equation. Only use bindings already
  // available from the selected CSR columns. No second pointIndex lookup,
  // no shadow copy of the full trial. Both operands must be in the selected
  // set, which has the exact +0.0 source origin by construction.
  // 只使用本次选中列已建立的映射。两列均须在原点置正零，缺列保留原回调。
  struct Owner { const structured::Family *family=nullptr; bool seen=false; };
  std::vector<Owner> eligible;
  std::vector<structured::Lane> lanes;
  const __uint128_t owners=owner.getNumOfVectorizedEquations();
  __uint128_t total=0;
  for(const auto &group:owner.constraintComponentExecutions)
    if (group->reconstruction) total+=group->reconstruction->registration->families.size();
  const __uint128_t laneCount=rows;
  const __uint128_t runWork=owners+total+owner.constraintComponentExecutions.size()+
      s.equations.size()+9*laneCount;
  const __uint128_t runBytes=owners*sizeof(Owner)+laneCount*(sizeof(structured::Lane)+
      sizeof(structured::Run)+sizeof(double));
  // A partial lookup or an affine-origin run saves a few reads. It must
  // not crowd out the completed-column projection at every output point.
  // Reserve only by preflight. The actual surviving direct order is billed
  // once below, on the same ledger as the optional plans.
  // 中文：覆盖表优先于可选索引。此处只预检，按真实顺序在下方一次扣账。
  auto coverageCost = [&](size_t inputs) -> __uint128_t {
    return inputs ? 2 * __uint128_t(owner.scalarVariablesNumber) + inputs +
                        s.selected.size() + 1 : 0;
  };
  auto fitsWithProjection = [&](__uint128_t w, __uint128_t b) {
    return w <= owner.batchAnalysisWork && b <= owner.batchAnalysisStorage &&
        coverageCost(s.directInputs.size()) <= owner.batchAnalysisWork - w &&
        (s.directInputs.empty() ||
         owner.scalarVariablesNumber <= owner.batchAnalysisStorage - b);
  };
  if (total && fitsWithProjection(runWork,runBytes) &&
      owner.chargeBatchAnalysis(uint64_t(runWork),uint64_t(runBytes))) {
    eligible.resize(size_t(owners));
    for(const auto &group:owner.constraintComponentExecutions) {
      if (!group->reconstruction) continue;
      for(const auto &[e,f]:group->reconstruction->registration->families) {
        if (e>=owners) return fail("source-affine structured owner out of range");
        auto &slot=eligible[e];
        slot.family=slot.seen?nullptr:&f;
        slot.seen=true;
      }
    }
    lanes.resize(rows);
  }
  SourceAffineSolve::Layout layout{points,owner.basisEpoch,s.selected,{0},{},0};
  for(auto e:s.equations) {
    if(e>=owner.jacobianFunctions.size() || !owner.jacobianFunctions[e].independentSeedsFrozen)
      return fail("source-affine unfrozen original callback registry");
    std::vector<int64_t> indices;
    getEquationIndicesFromFlatIndex(0,indices,owner.equationRanges[e]);
    do {
      const uint64_t row=s.rows.size();s.rows.push_back({e,indices});
      auto columns=owner.computeAccessedJacobianColumns(e,indices.data(),true);
      std::map<uint64_t,JacobianColumn> selectedColumns;
      for(auto &column:columns) {
        auto found=selectedIndex.find(column);
        if(found!=selectedIndex.end()) selectedColumns.emplace(found->second,column);
      }
      if (!lanes.empty() && columns.size()==2 && selectedColumns.size()==2) {
        if (const auto *f=eligible.at(e).family) {
          auto a=selectedColumns.begin(), b=std::next(a);
          if (a->second.first!=f->lhs) std::swap(a,b);
          if (a->second.first==f->lhs && b->second.first==f->rhs)
            lanes[row]={f,a->first,b->first};
        }
      }
      for(const auto &[local,column]:selectedColumns) {
        auto v=column.first;
        if(v>=owner.jacobianFunctions[e].size()) return fail("source-affine missing original Jacobian");
        const auto &callback=owner.jacobianFunctions[e][v];
        if(!callback.first || (owner.stateVariablesMapping.count(v) &&
            !owner.jacobianFunctions[e].independentSeeds.count(v)))
          return fail("source-affine missing independent original Jacobian");
        auto capacity=s.seedCapacity.find(callback.second);
        if(capacity==s.seedCapacity.end()) {
          __uint128_t slots=0;for(auto size:callback.second) slots+=size;
          __uint128_t storage=slots*sizeof(double)+__uint128_t(callback.second.size())*48+160;
          const __uint128_t preparation=slots+2*__uint128_t(callback.second.size())+1;
          if(preparation>UINT64_MAX || storage>UINT64_MAX ||
              !owner.chargeRequiredPreparation(uint64_t(preparation),uint64_t(storage)))
            return fail("resource_limit: source-affine seed capacity");
          Storage::Buffers seeds;
          seeds.ids.reserve(callback.second.size());
          seeds.spans.reserve(callback.second.size());
          auto &pool=MemoryPoolManager::getInstance().get(owner.memoryPoolId);
          for(auto size:callback.second) {
            auto id=pool.create(size);
            seeds.ids.push_back(id);
            if (!size) continue;
            double *ptr=pool.get(id);
            if (!ptr) return fail("resource_limit: source-affine seed storage");
            seeds.spans.emplace_back(ptr,size);
          }
          capacity=s.seedCapacity.emplace(callback.second,std::move(seeds)).first;
        }
        __uint128_t cost=layout.sourceWork+1;
        for(auto size:callback.second) cost+=size;
        if(cost>UINT64_MAX) return fail("resource_limit: source-affine source work");
        layout.sourceWork=uint64_t(cost);
        layout.columnIndices.push_back(local);
        s.entries.push_back({row,local,&capacity->second});
      }
      if(layout.sourceWork==UINT64_MAX) return fail("resource_limit: source-affine source work");
      ++layout.sourceWork;
      layout.rowPointers.push_back(layout.columnIndices.size());
    } while(advanceEquationIndices(indices,owner.equationRanges[e]));
  }
  if(s.rows.size()!=s.selected.size() || s.coordinates.size()!=points) {
    s.failure="source-affine inconsistent source coverage: rows="+std::to_string(s.rows.size())+
        " selected="+std::to_string(s.selected.size())+" coordinates="+
        std::to_string(s.coordinates.size())+" declared="+std::to_string(points);
    return false;
  }
  // 中文：仅为已有稀疏算子建索引；可选预算不足时沿用原回调，不逐坐标创建求解器。
  // Index the existing sparse operator. Optional exhaustion leaves the
  // original callbacks in place. No per-coordinate solver is created.
  if (!s.partialFamilies.empty()) {
    const uint64_t count = s.entries.size();
    uint64_t levels = 1;
    for (auto n = std::max(count,uint64_t(s.partialFamilies.size())); n > 1; n >>= 1) ++levels;
    uint64_t work, bytes;
    if (PreparationAccounting::multiply(count, 4 + 2 * levels, work) &&
        PreparationAccounting::multiply(count, sizeof(Storage::PartialSlot), bytes) &&
        // Oversized optional indexes have done no work yet. Decline before
        // charging so the point kernels can still bid for their own storage.
        // 预检失败不创建索引，不耗尽无关算术工作区的剩余额度。
        fitsWithProjection(work,bytes) &&
        owner.chargeBatchAnalysis(work,bytes)) {
      s.partialSlots.reserve(count);
      for (size_t i = 0; i < s.entries.size(); ++i) {
        const auto &entry = s.entries[i];
        const auto &row = s.rows[entry.row];
        const auto &col = s.coordinates[s.selected[entry.column]];
        const auto key = std::tie(row.equation,col.variable);
        auto family = std::lower_bound(s.partialFamilies.begin(),s.partialFamilies.end(),key,
            [](const auto &f, const auto &k) { return std::tie(f.row,f.column) < k; });
        if (family == s.partialFamilies.end() || std::tie(family->row,family->column) != key)
          continue;
        if (family->rate != col.rate) return fail("source partial has stale coordinate role");
        const auto r = getEquationFlatIndex(row.indices,owner.equationRanges[row.equation]);
        const auto c = getVariableFlatIndex(owner.variablesDimensions[col.variable],col.indices);
        s.partialSlots.push_back({{row.equation,col.variable,r,c},i,
            size_t(family-s.partialFamilies.begin()),col.rate});
      }
      std::sort(s.partialSlots.begin(),s.partialSlots.end(),[](const auto &a,const auto &b) {
        return a.key < b.key;
      });
    }
  }
  // Expand only the already certified compact definition maps into the
  // numerical layout. No matching, graph or solver object is made per element.
  // 中文：只运输已证明映射到数值布局，不逐点重新配对／建图／创建求解器。
  for(const auto &definition:s.definitions) {
    const auto &dimensions=owner.variablesDimensions[definition.variable];
    std::vector<uint64_t> index(dimensions.rank());
    for(uint64_t row=0;row<s.rows.size();++row) {
      if(s.rows[row].equation!=definition.equation) continue;
      std::fill(index.begin(),index.end(),UINT64_MAX);
      definition.access(s.rows[row].indices.data(),index.data());
      if(std::all_of(index.begin(),index.end(),[](uint64_t i){return i==UINT64_MAX;})) continue;
      auto found=selectedIndex.find({definition.variable,index});
      if(found==selectedIndex.end()) return fail("source-affine definition outside exact registered domain");
      layout.definitions.push_back({row,found->second,double(definition.diagonal)});
      if(!s.definitionDependencies.empty()) {
        const auto &dependencies=s.definitionDependencies[definition.order];
        for(auto k=layout.rowPointers[row];k<layout.rowPointers[row+1];++k) {
          auto v=s.coordinates[s.selected[layout.columnIndices[k]]].variable;
          // The exact pivot is one coordinate. Other elements of that same
          // array can appear in IDA's union CSR solely through fixed state
          // values. Apply the dependency proof to those elements too. The
          // original Jacobian still checks every excluded entry on each trial.
          // 中文：保留本行的实际枢轴坐标；同数组其它坐标也须按依赖目录
          // 区别固定值与率。原J仍逐trial检查排除项。
          if(layout.columnIndices[k]!=static_cast<sunindextype>(found->second) &&
             std::find(dependencies.begin(),dependencies.end(),v)==dependencies.end())
            layout.independentEntries.push_back(k);
        }
      }
    }
  }
  std::sort(layout.independentEntries.begin(),layout.independentEntries.end());
  if(s.point) N_VDestroy(s.point);
  if(s.residual) N_VDestroy(s.residual);
  s.point=nullptr;s.residual=nullptr;
#if SUNDIALS_VERSION_MAJOR >= 6
  s.point=N_VNew_Serial(points,owner.ctx);
#else
  s.point=N_VNew_Serial(points);
#endif
  s.residual=N_VClone(owner.variablesVector);
  if(!s.point || !s.residual) return fail("resource_limit: source-affine point storage");
  s.solve=SourceAffineSolve::create(layout,
      [this](double t,const double *point,double *a,double *b){return source(t,point,a,b);},
      [this](uint64_t work,uint64_t bytes){return owner.chargeRequiredPreparation(work,bytes);},s.failure);
  if(!s.solve) return false;
  if (!prepareDirectInputs()) {
    s.solve.reset();
    return false;
  }
  // Bind the columns actually written on this side. Registration alone does
  // not give a coordinate an implied writer. 同一侧只记录实际完整回代的外层列。
  s.completedOuterColumns.clear();
  const __uint128_t coverageWork = coverageCost(s.directOrder.size());
  if (s.observePartials)
    std::fprintf(stderr, "[coverage-bid] direct=%zu partial=%zu work=%llu left=%llu\n",
        s.directOrder.size(), s.partialSlots.size(), (unsigned long long)coverageWork,
        (unsigned long long)owner.batchAnalysisWork);
  if (!s.directOrder.empty() && coverageWork <= UINT64_MAX &&
      owner.chargeBatchAnalysis(uint64_t(coverageWork), owner.scalarVariablesNumber)) {
    s.completedOuterColumns.assign(owner.scalarVariablesNumber, 0);
    for (size_t k : s.directOrder)
      for (uint64_t offset : s.directInputs[k].offsets)
        s.completedOuterColumns.at(offset) = 1;
    for (uint64_t position : s.selected) {
      const auto &c = s.coordinates[position];
      if (owner.isLocalVariable(c.variable)) continue;
      const auto offset = owner.variableOffsets[c.variable] +
          getVariableFlatIndex(owner.variablesDimensions[c.variable], c.indices);
      s.completedOuterColumns.at(offset) = 1;
    }
  }
  if (!lanes.empty()) {
    s.residualRuns.resize(rows);
    structured::plan(lanes.data(),rows,s.residualRuns.data());
    if(std::any_of(s.residualRuns.begin(),s.residualRuns.end(),[](const auto &r){return r.length>1;}))
      s.origin.assign(s.selected.size(),0.0);
    else s.residualRuns.clear();
  }
  s.epoch=owner.basisEpoch;
  return true;
}

int32_t PublicationAffineExecution::addDirectInput(uint64_t e,uint64_t v,
    MarcoIDAPublicationAccess access,MarcoIDAPublicationInputValue value) {
  auto &s=*data;
  if (owner.initialized || !access || !value || e>=owner.equationRanges.size() ||
      v>=owner.variablesDimensions.size() || owner.stateVariablesMapping.count(v)) return MARCO_IDA_AFFINE_V1_BINDING;
  if (!owner.chargeRequiredPreparation(2*s.directInputs.size()+s.variables.size()+s.equations.size()+1,
                                      sizeof(Storage::DirectInput))) return MARCO_IDA_AFFINE_V1_RESOURCE;
  if (std::find(s.variables.begin(),s.variables.end(),v)!=s.variables.end() ||
      std::find(s.equations.begin(),s.equations.end(),e)!=s.equations.end()) return MARCO_IDA_AFFINE_V1_BINDING;
  for (const auto &item:s.directInputs)
    if (item.equation==e || item.variable==v) return MARCO_IDA_AFFINE_V1_BINDING;
  s.directInputs.push_back({e,v,access,value,{},{},{}});
  return MARCO_IDA_AFFINE_V1_SUCCESS;
}

bool PublicationAffineExecution::prepareDirectInputs() {
  auto invalid=[&] { data->failure="invalid stable publication input binding";return false; };
  auto resource=[&] { data->failure="resource_limit: stable publication dependencies";return false; };
  auto &s=*data;
  s.directOrder.clear();
  if(s.directInputs.empty()) return true;
  const size_t families=s.directInputs.size();
  if(!owner.chargeRequiredPreparation(families+s.variables.size(),
      192*families+64*s.variables.size())) return resource();
  std::map<Variable,size_t> candidates;
  std::set<Variable> downstream(s.variables.begin(),s.variables.end());
  std::set<Variable> movingAlgebraics;
  for(size_t i=0;i<s.variables.size();++i)
    if(!s.rates[i]) movingAlgebraics.insert(s.variables[i]);
  std::vector<std::set<size_t>> predecessors(families);
  std::vector<std::set<size_t>> recoveredInputs(families);
  std::vector<std::vector<size_t>> consumers(families);
  std::vector<bool> eligible(families,owner.precomputedAccesses);
  for(size_t k=0;k<families;++k) candidates.emplace(s.directInputs[k].variable,k);
  struct DirectedLayout {
    std::vector<uint64_t> row, visited, stack;
  };
  using Scope=IDAInstance::ConstraintComponentExecutionRuntime;
  std::map<const Scope*,DirectedLayout> directed;
  for(const auto &entry:owner.constraintComponentExecutions) {
    const auto &group=*entry;
    if(!group.reconstruction || group.reconstruction->fixedExterior.source!=this) continue;
    const auto &frame=*group.reconstruction;
    uint64_t n=frame.layout.size;
    if(n>UINT64_MAX/32 || !owner.chargeRequiredPreparation(3*n+1,32*n+128)) return resource();
    auto &d=directed[&group];
    d.row.assign(n,UINT64_MAX);d.visited.assign(n,UINT64_MAX);d.stack.reserve(n);
    for(const auto &step:frame.fixedExterior.directed) {
      if(step.column>=n || step.row>=n || d.row[step.column]!=UINT64_MAX) return invalid();
      d.row[step.column]=step.row;
    }
  }
  for(size_t k=0;k<families;++k) {
    auto &d=s.directInputs[k];
    const bool trace=std::getenv("MARCO_PUBLICATION_INPUT_TRACE")!=nullptr;
    if(trace) std::fprintf(stderr,"[input-layout] k=%zu e=%llu v=%llu sparse=%d\n",k,
       (unsigned long long)d.equation,(unsigned long long)d.variable,int(owner.precomputedAccesses));
    auto e=d.equation,v=d.variable;
    uint64_t n=owner.getEquationFlatSize(e), vr=owner.getVariableRank(v), er=owner.getEquationRank(e);
    if (!n || n!=owner.getVariableFlatSize(v) || owner.isLocalEquation(e) ||
        owner.isLocalVariable(v) || owner.stateVariablesMapping.count(v)) return invalid();
    __uint128_t count=(__uint128_t(vr)+er+2)*n;
    if (count>UINT64_MAX/16 || !owner.chargeRequiredPreparation(uint64_t(count),uint64_t(count)*16)) {
      data->failure="resource_limit: stable publication input layout";
      return false;
    }
    d.rows.clear();d.rows.reserve(n*er);
    d.indices.clear();d.indices.reserve(n*vr);
    d.offsets.clear();d.offsets.reserve(n);
    std::vector<uint8_t> covered(n);
    std::vector<int64_t> row;
    std::vector<uint64_t> relative(vr);
    uint64_t entries=e<owner.variableAccesses.size()?owner.variableAccesses[e].size():0;
    if(e<owner.variableRangeAccesses.size()) {
      for(const auto &[variable,ranges]:owner.variableRangeAccesses[e]) {
        uint64_t points=1;
        for(const auto &range:ranges) {
          if(range.end<range.begin) return invalid();
          if(!PreparationAccounting::multiply(points,uint64_t(range.end)-uint64_t(range.begin),points)) return resource();
        }
        if(entries>UINT64_MAX-points) return resource();
        entries+=points;
      }
    }
    // 中文：展开访问程序及其结果元组前计费，准备后只保留方程族依赖边。
    // Charge the registered access programs and their result tuples before
    // expanding them. Only the family dependency edges survive preparation.
    uint64_t rank=0;
    for(const auto &dims:owner.variablesDimensions) rank=std::max<uint64_t>(rank,dims.rank());
    uint64_t work=0,bytes=0;
    if (!PreparationAccounting::multiply(n,entries,work) ||
        !PreparationAccounting::multiply(work,128+16*rank,bytes) ||
        !owner.chargeRequiredPreparation(work,bytes)) return resource();
    for (uint64_t i=0;i<n;++i) {
      getEquationIndicesFromFlatIndex(i,row,owner.equationRanges[e]);
      std::fill(relative.begin(),relative.end(),UINT64_MAX);
      d.access(row.data(),relative.data());
      for (uint64_t axis=0;axis<vr;++axis)
        if (relative[axis]>=owner.variablesDimensions[v][axis]) return invalid();
      auto flat=getVariableFlatIndex(owner.variablesDimensions[v],relative);
      if (flat>=n || covered[flat]++ || owner.variableOffsets[v]+flat>=owner.scalarVariablesNumber) return invalid();
      d.offsets.push_back(owner.variableOffsets[v]+flat);
      d.rows.insert(d.rows.end(),row.begin(),row.end());
      d.indices.insert(d.indices.end(),relative.begin(),relative.end());
      if(!eligible[k]) continue;
      for(const auto &col:owner.computeAccessedJacobianColumns(e,row.data(),true)) {
        Variable read=col.first;
        if(trace && !i) std::fprintf(stderr,"[input-read] e=%llu v=%llu local=%d selected=%d\n",
            (unsigned long long)e,(unsigned long long)read,int(owner.isLocalVariable(read)),int(downstream.count(read)));
        if(read==v) continue;
        if(owner.isLocalVariable(read)) {
          // 中文：首次原残差已恢复该私有值；若其输入有变，读取前必须重做局部恢复。
          // The initial original F already recovered this private value. Use
          // its existing basis-bound component support. A changed argument
          // would require a fresh private recovery before this read.
          size_t owners=0;
          for(const auto &scope:owner.constraintComponentExecutions) {
            auto c=scope->localColumnComponents.find(col);
            if(c==scope->localColumnComponents.end()) continue;
            ++owners;
            if(std::find(scope->outerResidualConsumers.begin(),scope->outerResidualConsumers.end(),e)==
                scope->outerResidualConsumers.end()) {eligible[k]=false;break;}
            auto it=directed.find(scope.get());
            if(it==directed.end()) {eligible[k]=false;break;}
            auto &chart=it->second;
            const auto &frame=*scope->reconstruction;
            auto index=scope->localColumnIndices.find(col);
            if(index==scope->localColumnIndices.end() || index->second>=frame.privateForLocal.size())
              return invalid();
            auto visit=[&](uint64_t privateColumn) {
              if(privateColumn>=chart.row.size()) return false;
              if(chart.visited[privateColumn]!=k) {
                chart.visited[privateColumn]=k;chart.stack.push_back(privateColumn);
              }
              return true;
            };
            chart.stack.clear();
            if(!visit(frame.privateForLocal[index->second])) return invalid();
            while(!chart.stack.empty() && eligible[k]) {
              uint64_t target=chart.stack.back();chart.stack.pop_back();
              uint64_t source=chart.row[target];
              if(source==UINT64_MAX) {eligible[k]=false;break;}
              const auto &offsets=scope->externalReadOffsets;
              const auto &layout=frame.layout;
              if(source+1>=offsets.size() || source+1>=layout.rowPointers.size()) return invalid();
              auto start=offsets[source],end=offsets[source+1];
              auto first=layout.rowPointers[source],last=layout.rowPointers[source+1];
              if(end<start || end>scope->externalReads.size() || last<first ||
                 uint64_t(last)>layout.columnIndices.size()) return invalid();
              if(!owner.chargeRequiredPreparation(end-start+last-first+1,0)) return resource();
              for(auto slot=start;slot<end;++slot) {
                Variable outer=scope->externalReads[slot].first;
                // 中文：证书已证明未选有向行独立于变化集；状态值固定而导数可变，外部代数量写入仍可能使读取失效。
                // The complete source certificate classified each unselected
                // directed row as independent of its varying set. Its state
                // entries denote y', whereas y is fixed in this transaction.
                // A combined structural y/y' access alone cannot invalidate
                // a certified value read. Exterior algebraic writes still do.
                if(owner.isLocalVariable(outer) || outer==v || movingAlgebraics.count(outer)) {
                  if(trace) std::fprintf(stderr,"[input-source-edge] e=%llu localRow=%llu outer=%llu\n",
                      (unsigned long long)e,(unsigned long long)source,(unsigned long long)outer);
                  eligible[k]=false;break;
                }
                auto input=candidates.find(outer);
                if(input!=candidates.end()) recoveredInputs[k].insert(input->second);
              }
              for(auto pos=first;pos<last && eligible[k];++pos) {
                auto dependency=uint64_t(layout.columnIndices[pos]);
                if(dependency!=target && !visit(dependency)) return invalid();
              }
            }
          }
          if(owners!=1 || !eligible[k]) {eligible[k]=false;break;}
          continue;
        }
        if(movingAlgebraics.count(read)) {
          eligible[k]=false;
          break;
        }
        auto other=candidates.find(read);
        if(other!=candidates.end()) predecessors[k].insert(other->second);
      }
    }
  }
  std::vector<size_t> left(families);
  for(size_t k=0;k<families;++k) {
    if(!eligible[k]) continue;
    for(auto dependency:predecessors[k]) {
      if(!eligible[dependency]) continue;
      consumers[dependency].push_back(k);
      ++left[k];
    }
    if(!left[k]) s.directOrder.push_back(k);
  }
  for(size_t i=0;i<s.directOrder.size();++i)
    for(size_t k:consumers[s.directOrder[i]])
      if(!--left[k]) s.directOrder.push_back(k);
  // 中文：登记不等于写入；只有整个前缀都保持外部输入不变时，才能沿用局部恢复值。
  // Registration alone does not write an exterior coordinate. Keep a
  // recovered local value only if its exterior inputs are held fixed for
  // the entire prefix. Cyclic or unavailable definitions remain fixed here.
  std::vector<bool> held(families);
  for(size_t k:s.directOrder)
    for(size_t dependency:recoveredInputs[k]) held[dependency]=true;
  s.directOrder.erase(std::remove_if(s.directOrder.begin(),s.directOrder.end(),
      [&](size_t k) {return held[k];}),s.directOrder.end());
  if(std::getenv("MARCO_PUBLICATION_INPUT_TRACE"))
    for(size_t k:s.directOrder) std::fprintf(stderr,"[input-ready] %llu\n",(unsigned long long)s.directInputs[k].equation);
  return true;
}

bool PublicationAffineExecution::applyDirectInputs(double time,N_Vector y,N_Vector u) {
  if (bool(y) != bool(u)) return false;
  if (owner.physicalEventEntry || owner.modelEventConsistencyActive) return true;
  if (owner.pendingBasisSwitch || owner.evaluatingBasisCandidate) return false;
  for (size_t k:data->directOrder) {
    const auto &d=data->directInputs[k];
    auto n=d.offsets.size();
    if (!owner.chargeRequiredPreparation(n+1,0)) return false;
    auto er=owner.getEquationRank(d.equation),vr=owner.getVariableRank(d.variable);
    auto set=owner.algebraicAndStateVariablesSetters[d.variable];
    if (!set) return false;
    for (size_t i=0;i<n;++i) {
      auto value=d.evaluate(time,er?d.rows.data()+i*er:nullptr);
      if(y && std::getenv("MARCO_PUBLICATION_INPUT_TRACE") && !i)
        std::fprintf(stderr,"[input-value] e=%llu time=%a old=%a new=%a\n",(unsigned long long)d.equation,
                     time,N_VGetArrayPointer(y)[d.offsets[i]],value);
      if (!std::isfinite(value)) return false;
      set(value,vr?d.indices.data()+i*vr:nullptr);
      // 中文：观测只写显示别名，不改 IDA 向量。
      // Observation writes only display aliases, never the IDA vectors.
      if (y) {
        const auto offset = d.offsets[i];
        N_VGetArrayPointer(y)[offset] = N_VGetArrayPointer(u)[offset] = value;
      }
    }
  }
  return true;
}

bool PublicationAffineExecution::readPoint() {
  auto &s=*data;auto *values=N_VGetArrayPointer(s.point);
  for(size_t i=0;i<s.coordinates.size();++i) {
    const auto &c=s.coordinates[i];
    values[i]=c.read(c.indices.data());
    if(!std::isfinite(values[i])) return false;
  }
  return true;
}

bool PublicationAffineExecution::writePoint(const double *values) {
  for(auto i:data->selected) {
    const auto &c=data->coordinates[i];
    const double value=values ? values[i] : 0.0;
    if(!std::isfinite(value)) return false;
    c.write(value,c.indices.data());
  }
  return true;
}

int PublicationAffineExecution::source(double time,const double *point,double *a,double *b) {
  auto &s=*data;
  try {
    // 中文：写集与最终发表一致，仅含已选坐标。
    // Only selected coordinates are written, exactly as at final publication.
    if(!writePoint(nullptr)) return -1;
    // 中文：残差与系数种子必须共享同一仿射原点；借用结束或异常展开后恢复源点。
    // The private affine origin is now installed. Residuals and coefficient
    // seeds read this same origin. Restore the source point after the lease
    // ends on success, and after stack unwinding on an exception.
    {
    auto *clock = owner.fixedTimeExecution.get();
    const bool stable = s.active && clock && clock->publication.get() == this &&
        !clock->checkingReturnedExterior && !owner.modelEvents.proposalActive() &&
        (s.eventGeneration || (!clock->eventExterior && !owner.modelEventConsistencyActive)) &&
        sameSourceBinding(time);
    // The loaded affine origin is fixed even before entering the continuous
    // interval. A generation-zero loan is cleared on entry AND on exit;
    // it never crosses a write, an initial event or a side change.
    // The event path additionally checks the exact active iteration and
    // side in sameSourceBinding. Its physical checkpoint is never a cache.
    // 初值或当前事件私有迭代只借本遍的纯算术，不借连续侧或前次的结果。
    StablePointLease::Reserve reserve = [&](uint64_t work, uint64_t bytes) {
      return owner.chargeBatchAnalysis(work, bytes);
    };
    StablePointLease valuesLease(stable ? &clock->directPointValues : nullptr, reserve);
    for(size_t i=0;i<s.rows.size();++i) {
      if (!s.residualRuns.empty() && s.residualRuns[i].length>1) {
        const auto &run=s.residualRuns[i];
        if (structured::dispatch(run,MARCO_RANGE_PUBLICATION_AFFINE,time,s.origin.data(),b+i,run.length,&owner.threadPool))
          throw std::runtime_error("source-affine structured evaluation failed");
        for(uint64_t k=0;k<run.length;++k) b[i+k]=-b[i+k];
        i+=run.length-1;
        continue;
      }
      const auto &row=s.rows[i];
      valuesLease.selectEquation(row.equation);
      b[i]=-owner.residualFunctions[row.equation](time,row.indices.data());
    }
    for(size_t i=0;i<s.entries.size();++i) {
      const auto &entry=s.entries[i];const auto &row=s.rows[entry.row];
      valuesLease.selectEquation(row.equation);
      const auto &column=s.coordinates[s.selected[entry.column]];
      const auto &original=owner.jacobianFunctions[row.equation][column.variable];
      // 中文：旧回调不报告清零状态，仅重置已登记范围，避免逐槽重入内存池。
      // Old callbacks have no cleanliness flag. Bound the reset to the
      // registered spans, without reentering the pool per Jacobian slot.
      for(const auto &span:entry.seeds->spans)
        std::fill_n(span.first,span.second,0.);
      const auto &seeds=entry.seeds->ids;
      if(column.rate) {
        const double valueWeight=0,rateWeight=1;
        if(owner.evaluateJacobianSeedsV1(row.equation,column.variable,time,1,
            row.indices.data(),row.indices.size(),column.indices.data(),column.indices.size(),
            &valueWeight,&rateWeight,1,owner.memoryPoolId,seeds.data(),seeds.size(),a+i,1))
          throw std::runtime_error("source-affine rate callback failed");
      } else a[i]=original.first(time,row.indices.data(),column.indices.data(),0,
                                owner.memoryPoolId,seeds.data());
    }
    }
    return writePoint(point)?0:-1;
  } catch(...) { try {writePoint(point);} catch(...) {} return -1; }
}

bool PublicationAffineExecution::sameSourceBinding(double time) const {
  const auto &s=*data;
  const auto *clock=owner.fixedTimeExecution.get();
  if(s.eventGeneration) {
    if(!owner.physicalEventEntry || !owner.modelEventConsistencyActive ||
       !clock || !clock->holdsEventPointScope(time,owner.basisEpoch,owner.modelEvents.state()) ||
       clock->eventExteriorGeneration!=s.eventGeneration || !clock->point ||
       !owner.continuousEventSideEntered) return false;
  } else if(owner.physicalEventEntry) return false;
  return owner.basisEpoch==s.trial.epoch && !owner.pendingBasisSwitch &&
      !owner.evaluatingBasisCandidate &&
      owner.modelEvents.isInitialized() && owner.modelEvents.state()==s.events &&
      std::memcmp(&time,&s.trial.time,sizeof(time))==0;
}

bool PublicationAffineExecution::unchangedContext(double time) const {
  return sameSourceBinding(time) &&
      (!data->eventGeneration || owner.fixedTimeExecution->point->isActive());
}

bool PublicationAffineExecution::hasStableCorrection(double time) const {
  return !data->completedOuterColumns.empty() && data->complete &&
      !data->eventGeneration && owner.continuousEventSideEntered &&
      !owner.physicalEventEntry && !owner.modelEventConsistencyActive &&
      owner.fixedTimeExecution && owner.fixedTimeExecution->point &&
      owner.fixedTimeExecution->point->isActive() && unchangedContext(time);
}

bool PublicationAffineExecution::advanceFeedback(double time, N_Vector values,
    const std::vector<double> &direction, double fraction) {
  const auto &covered = data->completedOuterColumns;
  if (!hasStableCorrection(time) || !values || covered.size() != direction.size() ||
      covered.size() != uint64_t(N_VGetLength(values)) || !(fraction > 0 && fraction <= 1))
    return false;
  if (!owner.chargeRequiredPreparation(covered.size() + 1)) return false;
  double *x = N_VGetArrayPointer(values);
  for (size_t i = 0; i < covered.size(); ++i) {
    if (covered[i]) continue;
    x[i] += fraction * direction[i];
    if (!std::isfinite(x[i])) return false;
  }
  // All covered values will be recomputed from their source rows at the new
  // trial, with a fresh affine and physical certificate. 旧数值在写入时失效。
  data->complete = false;
  return true;
}

int PublicationAffineExecution::identifyEventInitialGuess(double time, bool &identical) {
  identical=false;
  auto &s=*data;
  if(!s.complete || s.active || !s.eventGeneration || !sameSourceBinding(time) ||
     owner.fixedTimeExecution->point->isActive()) return 0;

  uint64_t work;
  if(!PreparationAccounting::multiply(s.coordinates.size(),2,work) || work==UINT64_MAX ||
     !owner.chargeRequiredPreparation(work+1)) return -2;
  if(!readPoint()) return -1;
  identical=s.solve->isCurrent(s.trial,s.point);
  return 0;
}

bool PublicationAffineExecution::solveBoundPoint(double time) {
  auto &s=*data;
  if(s.generation==UINT64_MAX) {s.failure="source-affine generation exhausted";return false;}
  const auto &events=owner.modelEvents.state();
  if(!owner.chargeRequiredPreparation(events.truth.size()+events.active.size()+1,
      events.truth.size()+events.active.size())) {
    s.failure="resource_limit: source-affine event binding";return false;
  }
  s.events.truth=events.truth;s.events.active=events.active;
  // 中文：即使时刻、坐标和关系值相同，事件私有初猜与返回点也不得共享数值凭据。
  // A returned point and a private event guess never share a numerical
  // receipt, even if the time, coordinates and relation values coincide.
  s.eventGeneration=owner.physicalEventEntry && owner.fixedTimeExecution &&
      owner.fixedTimeExecution->eventExterior ? owner.fixedTimeExecution->eventExteriorGeneration : 0;
  s.trial={time,owner.basisEpoch,++s.generation,s.generation};
  if(!unchangedContext(time) || !s.solve->solve(s.trial,s.point)) {
    s.failure="source-affine completion: "+s.solve->error();return false;
  }
  return true;
}

// 中文：局部求解只认证自身行；两端点还须满足联合源系统，私有解不得写回积分向量或冒充完整发表凭据。
// A returned C2 solve qualifies only its own rows for a fixed exterior.
// The observable must also satisfy the joint source system *at the two
// endpoints*. SourceAffineSolve visits the origin and restores the actual
// input, leaving the checked solution in private s.point. Never copy that
// solve to y or yp, or publish it as a reusable full-point certificate.
bool PublicationAffineExecution::captureObservation(double time,
                                                     std::vector<double> &frame) {
  auto &s = *data;
  if (s.active || !prepare() || !matchesActiveRoles() ||
      owner.physicalEventEntry || owner.modelEventConsistencyActive ||
      owner.pendingBasisSwitch || owner.evaluatingBasisCandidate)
    return false;
  if (s.selected.empty()) return true;
  const auto n = s.selected.size();
  if (!owner.chargeRequiredPreparation(s.coordinates.size() + n,
                                      n > frame.capacity() ? n * sizeof(double) : 0))
    return false;
  s.complete = false;
  struct Hold {
    bool &flag;
    ~Hold() { flag = false; }
  } guard{s.active};
  s.active = true;
  if (!readPoint() || !solveBoundPoint(time) ||
      !s.solve->isCurrent(s.trial, s.point) || !unchangedContext(time))
    return false;
  frame.resize(n);
  const auto *point = N_VGetArrayPointer(s.point);
  for (size_t j = 0; j < n; ++j)
    frame[j] = point[s.selected[j]];
  return true;
}

bool PublicationAffineExecution::writeObservation(
    double time, const std::vector<double> &a, const std::vector<double> &b, double fraction) {
  const auto &s = *data;
  if (s.active || owner.basisEpoch != s.epoch ||
      a.size() != s.selected.size() || b.size() != a.size())
    return false;
  for (size_t j = 0; j < a.size(); ++j) {
    const auto &c = s.coordinates[s.selected[j]];
    if (c.rate) continue; // preserve both IDAGetDky vectors
    const auto value = DenseOutputStep::blend(a[j], b[j], fraction);
    if (!std::isfinite(value)) return false;
    c.write(value, c.indices.data());
  }
  return owner.prepareDirectedOutput(time) && applyDirectInputs(time, nullptr, nullptr);
}

const std::vector<uint8_t> *PublicationAffineExecution::complete(
    double time,N_Vector y,N_Vector yp,N_Vector u) {
  auto &s=*data;s.complete=false;s.failure.clear();
  if(s.active || !prepare() || !y || !yp || !u ||
      uint64_t(N_VGetLength(u))!=owner.scalarVariablesNumber) return nullptr;
  struct Guard {bool &v;Guard(bool &v):v(v){v=true;}~Guard(){v=false;}} guard(s.active);
  // Prepare the SAME physical point through the existing complete recovery.
  // This is not an extra nonlinear solver or a new event loop.
  // 中文：原恢复提供当次w；不从前一trial缓存或假定局部量恒定。
  auto recover = [&] {
    auto *fixed = owner.fixedTimeExecution.get();
    if (!fixed || !fixed->point || !fixed->point->smoothTrial())
      return IDAInstance::residualFunction(time,y,yp,s.residual,&owner) == 0;
    // 中文：补全依赖已同步的局部解，外层残差在仿射行与直接输入生效后才会使用。
    // The completion needs the synchronized local solution. The actual outer
    // residual is consumed only after applying the affine rows and direct inputs.
    if (!owner.validateBatchRegistration() || owner.pendingBasisSwitch) return false;
    owner.copyVariablesIntoMARCO(y,yp);
    // 中文：联合求解覆盖全部仿射私有坐标，已认证的有向补集不依赖临时仿射解。
    // The joint source solve writes every affine private coordinate. Its
    // certified directed complement needs no tentative affine solution.
    if (fixed->dense.preparing) {
      if (!owner.prepareDirectedOutput(time)) return false;
    } else if (owner.solveConstraintComponents(time) || owner.pendingBasisSwitch) {
      return false;
    }
    return !owner.modelEvents.isConfigured() || owner.modelEvents.update(time);
  };
  if(!recover() || !applyDirectInputs(time,y,u) || !readPoint()) {
    s.failure="source-affine original recovery failed";return nullptr;
  }
  if (!solveBoundPoint(time) || !writePoint(N_VGetArrayPointer(s.point)))
    return nullptr;
  for(auto i:s.selected) {
    const auto &c=s.coordinates[i];
    if(owner.isLocalVariable(c.variable)) continue;
    const auto offset=owner.variableOffsets[c.variable]+
        getVariableFlatIndex(owner.variablesDimensions[c.variable],c.indices);
    if(offset>=owner.scalarVariablesNumber) {s.failure="source-affine stale publication layout";return nullptr;}
    const auto value=N_VGetArrayPointer(s.point)[i];
    N_VGetArrayPointer(u)[offset]=value;
    N_VGetArrayPointer(c.rate?yp:y)[offset]=value;
  }
  s.complete=true;
  return &s.mask;
}

bool PublicationAffineExecution::validateRecovered(double time,N_Vector,N_Vector,N_Vector) {
  auto &s=*data;
  if(!s.complete || s.active || !unchangedContext(time) || !readPoint()) {
    s.complete=false;s.failure="source-affine recovery changed trial, role or event binding";return false;
  }
  s.complete=false;
  if(!s.solve->validateRecovered(s.trial,s.point)) {
    s.failure=s.solve->error();return false;
  }
  s.complete=true;return true;
}

bool PublicationAffineExecution::matchesCompleted(double time) {
  return completedGeneration(time)!=0;
}

uint64_t PublicationAffineExecution::arithmeticGeneration(double time) {
  auto &s = *data;
  if (!s.complete || s.active || s.eventGeneration || !owner.continuousEventSideEntered ||
      !owner.fixedTimeTrialActive() ||
      !unchangedContext(time) || !owner.chargeBatchAnalysis(s.coordinates.size()+1, 0))
    return 0;
  // Bind numerical scratch to the entire current point using the original
  // certificate. Optional reuse becoming unavailable leaves the row intact.
  // 完整坐标不符时重新计算；不借用上一试探的种子或结果。
  return readPoint() && s.solve->isCurrent(s.trial, s.point) ? s.generation : 0;
}

uint64_t PublicationAffineExecution::completedGeneration(double time) {
  auto &s=*data;
  // Only the owner's active point transaction may consume this receipt.
  // Compare the entire registered physical point, not merely its time or y.
  // 中文：完整物理点与事务绑定匹配才允许只验证，不能按同刻复用。
  const bool current=s.complete && !s.active && owner.fixedTimeTrialActive() &&
      unchangedContext(time) && owner.chargeRequiredPreparation(s.coordinates.size()+1,0) &&
      readPoint() && s.solve->isCurrent(s.trial,s.point);
  return current ? s.generation : 0;
}

int32_t IDAInstance::registerPublicationInput(uint64_t e,uint64_t v,
    MarcoIDAPublicationAccess access,MarcoIDAPublicationInputValue value) {
  if (initialized || !fixedTimeExecution || !fixedTimeExecution->publicationRegistrationValid ||
      !fixedTimeExecution->publication) return MARCO_IDA_AFFINE_V1_BINDING;
  auto status=fixedTimeExecution->publication->addDirectInput(e,v,access,value);
  if(status) fixedTimeExecution->publicationRegistrationValid=false;
  return status;
}
int32_t IDAInstance::bindPublicationPartials(uint32_t version, uint32_t bytes,
    uint64_t count, const MarcoIDAPublicationPartialV1 *rows) {
  auto *fixed = fixedTimeExecution.get();
  if (!fixed || !fixed->publicationRegistrationValid) return MARCO_IDA_AFFINE_V1_BINDING;
  if (initialized || !fixed->publication) {
    fixed->publicationRegistrationValid = false;
    return MARCO_IDA_AFFINE_V1_BINDING;
  }
  try {
    auto status = fixed->publication->bindPartials(version,bytes,count,rows);
    if (status) fixed->publicationRegistrationValid = false;
    return status;
  } catch (const std::bad_alloc &) {
    fixed->publicationRegistrationValid = false;
    return MARCO_IDA_AFFINE_V1_RESOURCE;
  }
}
// Unique installation transaction. Versioned parsers still check their own wire format.
// 三种公开入口共用安装和失败事务，格式验证仍由相应解析器承担。
template <class Descriptor>
int32_t IDAInstance::registerPublication(const Descriptor &d) {
  if(!fixedTimeExecution) {
    if(!chargeRequiredPreparation(1,sizeof(FixedTimeExecution))) return MARCO_IDA_AFFINE_V1_RESOURCE;
    fixedTimeExecution=std::make_unique<FixedTimeExecution>();
  }
  if(initialized || !fixedTimeExecution->publicationRegistrationValid || fixedTimeExecution->publication) {
    fixedTimeExecution->publicationRegistrationValid=false;return MARCO_IDA_AFFINE_V1_BINDING;
  }
  int32_t status;
  auto value=PublicationAffineExecution::create(*this,d,status);
  if(!value) {fixedTimeExecution->publicationRegistrationValid=false;return status;}
  fixedTimeExecution->publication=std::move(value);
  return MARCO_IDA_AFFINE_V1_SUCCESS;
}
int32_t IDAInstance::registerPublicationAffineV1(const MarcoIDAPublicationAffineV1 &d) {
  return registerPublication(d);
}
int32_t IDAInstance::registerPublicationAffineV2(const MarcoIDAPublicationAffineV2 &d) {
  return registerPublication(d);
}
int32_t IDAInstance::registerPublicationAffineV3(const MarcoIDAPublicationAffineV3 &d) {
  return registerPublication(d);
}
} // namespace marco::runtime::sundials::ida

extern "C" int32_t _MidaBindPublicationPartialsV1(void *owner, uint32_t version,
    uint32_t bytes, uint64_t count, const MarcoIDAPublicationPartialV1 *rows) {
  if (!owner) return MARCO_IDA_AFFINE_V1_BINDING;
  try {
    return static_cast<marco::runtime::sundials::ida::IDAInstance *>(owner)
        ->bindPublicationPartials(version,bytes,count,rows);
  } catch (...) { return MARCO_IDA_AFFINE_V1_BINDING; }
}

extern "C" int32_t _MidaRegisterPublicationInputV1(void *owner,uint64_t e,uint64_t v,
    MarcoIDAPublicationAccess access,MarcoIDAPublicationInputValue value) {
  if (!owner) return MARCO_IDA_AFFINE_V1_BINDING;
  try { return static_cast<marco::runtime::sundials::ida::IDAInstance *>(owner)->registerPublicationInput(e,v,access,value); }
  catch (...) { return MARCO_IDA_AFFINE_V1_RESOURCE; }
}
extern "C" int32_t _MidaRegisterPublicationAffineV1(void *owner,const MarcoIDAPublicationAffineV1 *d) {
  if(!owner || !d) return MARCO_IDA_AFFINE_V1_BINDING;
  try {return static_cast<marco::runtime::sundials::ida::IDAInstance *>(owner)->registerPublicationAffineV1(*d);}
  catch(...) {return MARCO_IDA_AFFINE_V1_RESOURCE;}
}
extern "C" void _MidaCheckPublicationAffineStatusV1(int32_t status) {
  if(status) throw std::runtime_error("source-affine publication registration failed: "+std::to_string(status));
}
extern "C" int32_t _MidaRegisterPublicationAffineV2(void *owner,const MarcoIDAPublicationAffineV2 *d) {
  if(!owner || !d) return MARCO_IDA_AFFINE_V1_BINDING;
  try {return static_cast<marco::runtime::sundials::ida::IDAInstance *>(owner)->registerPublicationAffineV2(*d);}
  catch(...) {return MARCO_IDA_AFFINE_V1_RESOURCE;}
}
extern "C" int32_t _MidaRegisterPublicationAffineV3(void *owner,const MarcoIDAPublicationAffineV3 *d) {
  if(!owner || !d) return MARCO_IDA_AFFINE_V1_BINDING;
  try {return static_cast<marco::runtime::sundials::ida::IDAInstance *>(owner)->registerPublicationAffineV3(*d);}
  catch(...) {return MARCO_IDA_AFFINE_V1_RESOURCE;}
}
#endif
