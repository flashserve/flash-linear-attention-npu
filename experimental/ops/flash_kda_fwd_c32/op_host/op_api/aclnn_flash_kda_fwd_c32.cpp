// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#include "op_common/log/log.h"
#include "aclnn_flash_kda_fwd_c32.h"
#include "flash_kda_fwd_c32.h"
#include "../flash_kda_fwd_c32_host_validation.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/common_types.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "opdev/tensor_view_utils.h"
#include "acl/acl_rt.h"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <vector>

namespace {
constexpr const char* Api="aclnnFlashKdaFwdC32";
aclnnStatus Invalid(const char* name,const char* actual,const char* expected) {
    OP_LOGE_FOR_INVALID_VALUE(Api,name,actual,expected);return ACLNN_ERR_PARAM_INVALID;
}
struct Range { uintptr_t begin,end; };
bool TensorRange(const aclTensor* t,Range& r) {
    if(t==nullptr || t->GetStorageAddr()==nullptr || t->Numel()<=0)return false;
    const uint64_t count=t->Numel(),width=op::TypeSize(t->GetDataType());
    if(width==0 || count>std::numeric_limits<uint64_t>::max()/width)return false;
    const auto& shape=t->GetStorageShape();uint64_t storage=1;
    for(size_t i=0;i<shape.GetDimNum();++i) {
        const int64_t n=shape.GetDim(i);
        if(n<=0 || uint64_t(n)>std::numeric_limits<uint64_t>::max()/storage)return false;
        storage*=uint64_t(n);
    }
    const int64_t offset=t->GetViewOffset();
    if(offset<0 || uint64_t(offset)>storage || count>storage-uint64_t(offset))return false;
    const uintptr_t base=reinterpret_cast<uintptr_t>(t->GetStorageAddr());
    if(uint64_t(offset)>(std::numeric_limits<uintptr_t>::max()-base)/width)return false;
    const uintptr_t start=base+uint64_t(offset)*width;
    const uint64_t bytes=count*width;
    if(bytes>std::numeric_limits<uintptr_t>::max()-start)return false;
    r={start,start+bytes};return true;
}
bool Overlap(Range a,Range b) {return a.begin<b.end && b.begin<a.end;}
aclnnStatus CheckData(const std::array<const aclTensor*,10>& data,uint32_t& deviceOut) {
    using namespace FlashKdaC32Host;
    for(size_t i=0;i<8;++i) {
        if(data[i]==nullptr) {OP_LOGE_WITH_INVALID_INPUT(Api,Names[i]);return ACLNN_ERR_PARAM_NULLPTR;}
    }
    const auto& q=data[0]->GetViewShape();
    if(!FlashKdaC32Contract::QueryShape(q)) {
        OP_LOGE_FOR_INVALID_SHAPE(Api,"q","unsupported","[1,T,H,128],T=1..131072,H=4/8");return ACLNN_ERR_PARAM_INVALID;
    }
    int32_t device=-1;
    if(aclrtGetDevice(&device)!=ACL_SUCCESS)return Invalid("current device","unavailable","active A2/A3 NPU context");
    for(size_t i=0;i<data.size();++i) {
        const auto* t=data[i];if(t==nullptr)continue;
        const auto expected=i<3 || i==7 ? op::DataType::DT_BF16:op::DataType::DT_FLOAT;
        if(t->GetDataType()!=expected) {
            OP_LOGE_FOR_INVALID_DTYPE(Api,Names[i],"unsupported",i<3 || i==7 ? "BF16":"FP32");return ACLNN_ERR_PARAM_INVALID;
        }
        if((i<8 && !FlashKdaC32Contract::DataShape(t->GetViewShape(),i,q.GetDim(1),q.GetDim(2))) ||
            (i>=8 && (t->GetViewShape().GetDimNum()!=4 || (t->GetViewShape().GetDim(0)<1 || t->GetViewShape().GetDim(0)>q.GetDim(1)) ||
                t->GetViewShape().GetDim(1)!=q.GetDim(2) || t->GetViewShape().GetDim(2)!=128 || t->GetViewShape().GetDim(3)!=128))) {
            OP_LOGE_FOR_INVALID_SHAPE(Api,Names[i],"mismatch","BSND;beta[1,T,H],a_log[H],dt_bias[H*128]");return ACLNN_ERR_PARAM_INVALID;
        }
        const int format=int(t->GetStorageFormat());
        if((format!=0 && format!=2 && format!=30 && format!=47) ||
            t->GetViewFormat()!=t->GetStorageFormat() || t->GetOriginalFormat()!=t->GetStorageFormat()) {
            OP_LOGE_FOR_INVALID_FORMAT(Api,Names[i],"private/mismatched format","public plain format 0/2/30/47");return ACLNN_ERR_PARAM_INVALID;
        }
        if(!op::IsContiguous(t))return Invalid(Names[i],"noncontiguous","contiguous ND, no implicit copy");
        Range range{};
        if(!TensorRange(t,range))return Invalid(Names[i],"null/overflow data range","nonempty addressable device data");
        aclrtPtrAttributes attributes{};
        if(aclrtPointerGetAttributes(t->GetData(),&attributes)!=ACL_SUCCESS ||
            attributes.location.type!=ACL_MEM_LOCATION_TYPE_DEVICE || attributes.location.id!=uint32_t(device))
            return Invalid(Names[i],"wrong placement/device","same active NPU device for all numerical inputs/output");
    }
    Range output{};TensorRange(data[7],output);
    for(size_t i=0;i<7;++i) {Range input{};TensorRange(data[i],input);
        if(Overlap(input,output))return Invalid("attn_out alias","overlaps input","output range disjoint from all inputs");
    }
    for(size_t i=8;i<10;++i)if(data[i]!=nullptr) {
        Range state{};TensorRange(data[i],state);
        for(size_t j=0;j<data.size();++j)if(j!=i && data[j]!=nullptr) {
            Range other{};TensorRange(data[j],other);
            if(Overlap(state,other))return Invalid(Names[i],"overlaps numerical input/output","independent state allocation/range");
        }
    }
    deviceOut=uint32_t(device);return ACLNN_SUCCESS;
}
// Validate descriptor placement and bounds before any Host metadata dereference.
aclnnStatus ReadMetadata(const aclTensor* tensor,const char* name,size_t maximum,std::vector<int64_t>& values) {
    if(tensor==nullptr)return ACLNN_SUCCESS;
    if(tensor->GetDataType()!=op::DataType::DT_INT64 || tensor->GetViewShape().GetDimNum()!=1 ||
        tensor->Numel()<=0 || uint64_t(tensor->Numel())>maximum || !op::IsContiguous(tensor))
        return Invalid(name,"invalid metadata descriptor","nonempty contiguous rank1 Host INT64 within size bounds");
    Range range{};aclrtPtrAttributes attributes{};
    if(!TensorRange(tensor,range) || aclrtPointerGetAttributes(tensor->GetData(),&attributes)!=ACL_SUCCESS ||
        (attributes.location.type!=ACL_MEM_LOCATION_TYPE_HOST &&
         attributes.location.type!=ACL_MEM_LOCATION_TYPE_UNREGISTERED &&
         attributes.location.type!=ACL_MEM_LOCATION_TYPE_HOST_NUMA))
        return Invalid(name,"wrong placement/range","addressable Host INT64 metadata; no implicit D2H");
    const auto* begin=reinterpret_cast<const int64_t*>(range.begin);
    values.assign(begin,begin+tensor->Numel());return ACLNN_SUCCESS;
}
struct IntArrayDeleter {void operator()(aclIntArray* value) const {if(value!=nullptr)aclDestroyIntArray(value);}};
using OwnedIntArray=std::unique_ptr<aclIntArray,IntArrayDeleter>;
aclnnStatus CheckMetadata(const aclTensor* q,const aclIntArray* cu,const aclIntArray* indices) {
    std::vector<int64_t> c,ci;
    if(cu!=nullptr) {
        if(cu->Size()<2 || cu->Size()>uint64_t(q->GetViewShape().GetDim(1))+1)return Invalid("cu_seqlens size","unsupported","2..T+1");
        for(size_t i=0;i<cu->Size();++i)c.push_back((*cu)[i]);
    }
    if(indices!=nullptr) {
        // Positive spans imply sum(ceil(span/32)) <= T.
        if(indices->Size()>2*uint64_t(q->GetViewShape().GetDim(1)))return Invalid("chunk_indices size","too large","canonical C32 sequence-major pairs");
        for(size_t i=0;i<indices->Size();++i)ci.push_back((*indices)[i]);
    }
    FlashKdaC32Contract::Variant variant;
    const auto e=FlashKdaC32Contract::Metadata(q->GetViewShape().GetDim(1),q->GetViewShape().GetDim(2),
        cu==nullptr ? nullptr:c.data(),c.size(),indices==nullptr ? nullptr:ci.data(),ci.size(),indices!=nullptr,variant);
    return e==FlashKdaC32Contract::Error::None ? ACLNN_SUCCESS:
        Invalid("sequence metadata","unsupported",FlashKdaC32Contract::Reason(e));
}
// Per-call, one-shot public preparation record. No global handle table and no
// assumptions about the representation/lifetime of an SDK cached executor.
constexpr uint64_t PreparedMagic=0x464c414b44413332ULL;
struct PreparedCall {
    uint64_t magic=PreparedMagic,required=0;
    aclOpExecutor* sdk=nullptr;
    uint32_t device=0;
    bool cacheHit=false;
    std::array<Range,10> ranges{};
};
aclnnStatus CheckWorkspace(void* workspace,uint64_t size,const PreparedCall& call) {
    if(workspace==nullptr)return Invalid("workspace","null","nonempty C32 workspace from GetWorkspaceSize");
    if(size<call.required)return Invalid("workspace","undersized","allocated bytes >= exact GetWorkspaceSize result");
    const auto start=reinterpret_cast<uintptr_t>(workspace);
    if(size>std::numeric_limits<uintptr_t>::max()-start)return Invalid("workspace","range overflow","addressable allocation");
    const Range range{start,start+size};
    for(const auto& io:call.ranges)if(Overlap(range,io))
        return Invalid("workspace alias","overlaps input/output","workspace allocation disjoint from every numerical input and output");
    aclrtPtrAttributes attributes{};int32_t device=-1;
    if(aclrtGetDevice(&device)!=ACL_SUCCESS || uint32_t(device)!=call.device ||
        aclrtPointerGetAttributes(workspace,&attributes)!=ACL_SUCCESS ||
        attributes.location.type!=ACL_MEM_LOCATION_TYPE_DEVICE || attributes.location.id!=call.device)
        return Invalid("workspace device","wrong placement/context","same active NPU device as prepared inputs/output");
    return ACLNN_SUCCESS;
}
} // namespace
extern "C" {
aclnnStatus aclnnFlashKdaFwdC32GetWorkspaceSize(
    const aclTensor *q,
    const aclTensor *k,
    const aclTensor *v,
    const aclTensor *g,
    const aclTensor *beta,
    const aclTensor *aLogOptional,
    const aclTensor *dtBiasOptional,
    const aclTensor *initialStateOptional,
    const aclTensor *cuSeqlensOptional,
    const aclTensor *chunkIndicesOptional,
    const char *layout,
    double scale,
    bool safeGate,
    double lowerBound,
    bool useGateInKernel,
    bool stateVFirst,
    double epsilon,
    bool useQkL2normInKernel,
    bool useBetaSigmoidInKernel,
    bool allowNegEigval,
    bool useExp2,
    bool outputFinalState,
    bool disableRecompute,
    bool returnIntermediateStates,
    const aclTensor *attnOut,
    const aclTensor *finalStateOut,
    const aclTensor *gkOut,
    const aclTensor *aqkOut,
    const aclTensor *akkOut,
    const aclTensor *wOut,
    const aclTensor *uOut,
    const aclTensor *qgOut,
    const aclTensor *kgOut,
    const aclTensor *vNewOut,
    const aclTensor *hOut,
    const aclTensor *qHatOut,
    const aclTensor *kHatOut,
    const aclTensor *qRstdOut,
    const aclTensor *kRstdOut,
    const aclTensor *betaEffOut,
    uint64_t *workspaceSize,
    aclOpExecutor **executor)
{
    // Validate before DFX: an L2 cache hit must not bypass the contract.
    if(workspaceSize!=nullptr)*workspaceSize=0;
    if(executor!=nullptr)*executor=nullptr;
    if(workspaceSize==nullptr || executor==nullptr || layout==nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(Api,"workspaceSize/executor/layout");return ACLNN_ERR_PARAM_NULLPTR;
    }
    if(disableRecompute || returnIntermediateStates)
        return Invalid("output/recompute flags","unsupported","disable_recompute/return_intermediate_states=false");
    const aclTensor* unsupported[]={gkOut,aqkOut,akkOut,wOut,uOut,qgOut,kgOut,
        vNewOut,hOut,qHatOut,kHatOut,qRstdOut,kRstdOut,betaEffOut};
    for(const auto* t:unsupported)if(t!=nullptr)return Invalid("state/intermediate argument","present","training/intermediate arguments must be null");
    if(outputFinalState!=(finalStateOut!=nullptr))return Invalid("final_state/output_final_state","pointer/flag mismatch","valid final_state iff output_final_state=true");
    if(std::strcmp(layout,"BSND")!=0 || !FlashKdaC32Contract::Scalars(scale,lowerBound,epsilon) ||
        !FlashKdaC32Contract::Flags(safeGate,useGateInKernel,stateVFirst,useQkL2normInKernel,useBetaSigmoidInKernel,allowNegEigval,useExp2))
        return Invalid("attributes","unsupported","BSND; fixed scale/epsilon/flags; finite lower_bound in [-5,0)");
    const std::array<const aclTensor*,10> data={q,k,v,g,beta,aLogOptional,dtBiasOptional,attnOut,initialStateOptional,finalStateOut};
    uint32_t device=0;
    auto status=CheckData(data,device);if(status!=ACLNN_SUCCESS)return status;
    std::vector<int64_t> cuValues,indexValues;
    status=ReadMetadata(cuSeqlensOptional,"cu_seqlens",uint64_t(q->GetViewShape().GetDim(1))+1,cuValues);if(status!=ACLNN_SUCCESS)return status;
    status=ReadMetadata(chunkIndicesOptional,"chunk_indices",2*uint64_t(q->GetViewShape().GetDim(1)),indexValues);if(status!=ACLNN_SUCCESS)return status;
    OwnedIntArray cuArray(cuSeqlensOptional==nullptr ? nullptr:aclCreateIntArray(cuValues.data(),cuValues.size()));
    OwnedIntArray indexArray(chunkIndicesOptional==nullptr ? nullptr:aclCreateIntArray(indexValues.data(),indexValues.size()));
    if((cuSeqlensOptional!=nullptr && !cuArray) || (chunkIndicesOptional!=nullptr && !indexArray))return ACLNN_ERR_INNER_NULLPTR;
    const auto* cu=cuArray.get();const auto* indices=indexArray.get();
    status=CheckMetadata(q,cu,indices);if(status!=ACLNN_SUCCESS)return status;
    const int64_t sequences=cuValues.empty()?1:int64_t(cuValues.size()-1);
    for(size_t i=8;i<10;++i)if(data[i]!=nullptr && data[i]->GetViewShape().GetDim(0)!=sequences)
        return Invalid(FlashKdaC32Host::Names[i],"sequence dimension mismatch","[Nseq,H,128,128] matching actual cu");
    if(op::GetCurrentPlatformInfo().GetCurNpuArch()!=NpuArch::DAV_2201)
        return Invalid("platform","unsupported","A2/A3 DAV_2201");
    auto prepared=std::unique_ptr<PreparedCall>(new(std::nothrow) PreparedCall());
    if(!prepared)return ACLNN_ERR_INNER_CREATE_EXECUTOR;
    prepared->device=device;
    for(size_t i=0;i<data.size();++i)if(data[i]!=nullptr && !TensorRange(data[i],prepared->ranges[i]))
        return Invalid("IO range","changed/invalid","validated addressable numerical inputs/output");
    const int64_t policyIdentity=FlashKdaC32Contract::PolicyIdentity;
    auto* callerExecutor=executor;auto* callerWorkspace=workspaceSize;
    {
        // The DFX/cache layer sees only the real SDK handle. Probe the same SDK
        // cache explicitly so a hit cannot return before creating our bounds record.
        auto* executor=&prepared->sdk;auto* workspaceSize=&prepared->required;
        const auto inputs=[&] {return DFX_IN(q,k,v,g,beta,aLogOptional,dtBiasOptional,initialStateOptional,cu,indices,
            layout,scale,safeGate,lowerBound,useGateInKernel,stateVFirst,epsilon,useQkL2normInKernel,
            useBetaSigmoidInKernel,allowNegEigval,useExp2,outputFinalState,policyIdentity);};
        const auto outputs=[&] {return DFX_OUT(attnOut,finalStateOut);};
        L2_DFX_PHASE_1_WITHOUT_CACHE(aclnnFlashKdaFwdC32,inputs(),outputs());
        prepared->cacheHit=op::internal::GetFromCache(executor,workspaceSize,"aclnnFlashKdaFwdC32",inputs(),outputs());
        if(!prepared->cacheHit) {
            auto unique=CREATE_EXECUTOR();
            if(unique.get()==nullptr)return ACLNN_ERR_INNER_CREATE_EXECUTOR;
            status=l0op::FlashKdaFwdC32(q,k,v,g,beta,aLogOptional,dtBiasOptional,initialStateOptional,cu,indices,attnOut,finalStateOut,stateVFirst,outputFinalState,static_cast<float>(lowerBound),unique.get());
            if(status!=ACLNN_SUCCESS)return status;
            *workspaceSize=unique->GetWorkspaceSize();unique.ReleaseTo(executor);
        }
    }
    const char* audit=std::getenv("FLASH_KDA_C32_AUDIT");
    if(audit!=nullptr && std::strcmp(audit,"1")==0)
        std::fprintf(stderr,"FLASH_KDA_C32_PREPARE T=%lld H=%lld sdk_cache_hit=%u required=%llu device=%u policy=%lld\n",
            (long long)q->GetViewShape().GetDim(1),(long long)q->GetViewShape().GetDim(2),unsigned(prepared->cacheHit),
            (unsigned long long)prepared->required,prepared->device,(long long)policyIdentity);
    *callerWorkspace=prepared->required;
    *callerExecutor=reinterpret_cast<aclOpExecutor*>(prepared.release());
    return ACLNN_SUCCESS;
}
aclnnStatus aclnnFlashKdaFwdC32(void* workspace,uint64_t workspaceSize,aclOpExecutor* executor,aclrtStream stream)
{
    if(executor==nullptr) {OP_LOGE_WITH_INVALID_INPUT(Api,"executor");return ACLNN_ERR_PARAM_NULLPTR;}
    uint64_t magic=0;std::memcpy(&magic,executor,sizeof(magic));
    if(magic!=PreparedMagic)return Invalid("executor","wrong operator/handle","unconsumed FlashKdaFwdC32 preparation");
    auto* call=reinterpret_cast<PreparedCall*>(executor);
    const auto status=CheckWorkspace(workspace,workspaceSize,*call);
    if(status!=ACLNN_SUCCESS)return status; // Validation failure leaves this handle retryable.
    std::unique_ptr<PreparedCall> consumed(call);
    consumed->magic=0;
    {
        auto* executor=consumed->sdk;
        L2_DFX_PHASE_2(aclnnFlashKdaFwdC32);
        return CommonOpExecutorRun(workspace,workspaceSize,executor,stream);
    }
}
} // extern C
