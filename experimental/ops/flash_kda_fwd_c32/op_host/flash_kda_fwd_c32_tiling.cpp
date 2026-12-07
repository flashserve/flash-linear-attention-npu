// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#include "flash_kda_fwd_c32_host_validation.h"
#include "../op_kernel/flash_kda_fwd_c32_tiling_key.h"
#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include "graph/utils/type_utils.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace optiling {
BEGIN_TILING_DATA_DEF(FlashKdaFwdC32TilingData)
TILING_DATA_FIELD_DEF(uint64_t,heads);
TILING_DATA_FIELD_DEF(uint64_t,chunks);
TILING_DATA_FIELD_DEF(uint64_t,dual);
TILING_DATA_FIELD_DEF(uint64_t,hasInitial);
TILING_DATA_FIELD_DEF(uint64_t,exportState);
TILING_DATA_FIELD_DEF(uint64_t,sequences);
TILING_DATA_FIELD_DEF_ARR(int64_t,4,cu);
TILING_DATA_FIELD_DEF(uint64_t,version);
TILING_DATA_FIELD_DEF(uint64_t,family);
TILING_DATA_FIELD_DEF(uint64_t,activeAic);
TILING_DATA_FIELD_DEF(uint64_t,scoreAic);
TILING_DATA_FIELD_DEF(uint64_t,consumerAic);
TILING_DATA_FIELD_DEF(uint64_t,prepareAiv);
TILING_DATA_FIELD_DEF(uint64_t,consumerAiv);
TILING_DATA_FIELD_DEF(uint64_t,valueBands);
TILING_DATA_FIELD_DEF(uint64_t,slots);
TILING_DATA_FIELD_DEF(uint64_t,logicalTasks);
TILING_DATA_FIELD_DEF(uint64_t,layoutId);
TILING_DATA_FIELD_DEF(uint64_t,stateVersion);
TILING_DATA_FIELD_DEF(uint64_t,stateVFirst);
TILING_DATA_FIELD_DEF(uint64_t,stateSeedOffset);
TILING_DATA_FIELD_DEF(uint64_t,stateFinalOffset);
TILING_DATA_FIELD_DEF(uint64_t,lowerBits);
TILING_DATA_FIELD_DEF(uint64_t,roundsOffset);
TILING_DATA_FIELD_DEF(uint64_t,metadataVersion);
TILING_DATA_FIELD_DEF(uint64_t,tokenBegin);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(FlashKdaFwdC32,FlashKdaFwdC32TilingData)
struct FlashKdaFwdC32CompileInfo {};

static ge::graphStatus Tiling(gert::TilingContext* context) {
    using namespace FlashKdaC32Host;
    using namespace FlashKdaFwdC32Sdk;
    if(context==nullptr)return ge::GRAPH_FAILED;
    if(!Attributes(context))return ge::GRAPH_FAILED;
    for(size_t i=0;i<8;++i) {
        const auto* desc=i==7 ? context->GetOutputDesc(0):context->GetInputDesc(i);
        const auto* shape=i==7 ? context->GetOutputShape(0):context->GetInputShape(i);
        if(desc==nullptr || shape==nullptr) {
            OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(),Names[i]);return ge::GRAPH_FAILED;
        }
        const auto expected=i<3 || i==7 ? ge::DT_BF16:ge::DT_FLOAT;
        if(desc->GetDataType()!=expected) {
            OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(),Names[i],
                ge::TypeUtils::DataTypeToSerialString(desc->GetDataType()),i<3 || i==7 ? "BF16":"FP32");
            return ge::GRAPH_FAILED;
        }
        if(desc->GetStorageFormat()!=ge::FORMAT_ND || desc->GetOriginFormat()!=ge::FORMAT_ND) {
            OP_LOGE_FOR_INVALID_FORMAT(context->GetNodeName(),Names[i],"non-ND","ND");return ge::GRAPH_FAILED;
        }
    }
    const auto& q=context->GetInputShape(0)->GetOriginShape();
    if(!FlashKdaC32Contract::QueryShape(q)) {
        OP_LOGE_FOR_INVALID_SHAPE(context->GetNodeName(),"q","unsupported","[1,T,H,128],T=1..131072,H=4/8");
        return ge::GRAPH_FAILED;
    }
    const int64_t tokens=q.GetDim(1),heads=q.GetDim(2);
    for(size_t i=0;i<8;++i) {
        const auto* shape=i==7 ? context->GetOutputShape(0):context->GetInputShape(i);
        if(!FlashKdaC32Contract::DataShape(shape->GetOriginShape(),i,tokens,heads)) {
            OP_LOGE_FOR_INVALID_SHAPE(context->GetNodeName(),Names[i],"mismatch","BSND inputs/output;beta[1,T,H],a_log[H],dt_bias[H*128]");
            return ge::GRAPH_FAILED;
        }
    }
    const int64_t* values[2]={nullptr,nullptr};size_t counts[2]={0,0};
    for(size_t j=0;j<2;++j) {
        const auto* tensor=context->GetOptionalInputTensor(8+j);
        const auto* desc=context->GetOptionalInputDesc(8+j);
        if(desc==nullptr)continue;
        if(tensor==nullptr || desc->GetDataType()!=ge::DT_INT64 || desc->GetStorageFormat()!=ge::FORMAT_ND ||
            tensor->GetStorageShape().GetDimNum()!=1 || tensor->GetStorageShape().GetDim(0)<0) {
            OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(),j==0 ? "cu_seqlens":"chunk_indices","invalid descriptor/host value","rank1 ND INT64 host metadata");
            return ge::GRAPH_FAILED;
        }
        counts[j]=tensor->GetStorageShape().GetDim(0);values[j]=tensor->GetData<int64_t>();
        if(j==0 && (counts[j]<2 || counts[j]>uint64_t(tokens)+1)) {
            OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(),"cu_seqlens size","unsupported","2..T+1");return ge::GRAPH_FAILED;
        }
        if(values[j]==nullptr && counts[j]!=0) {
            OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(),"host metadata data");return ge::GRAPH_FAILED;
        }
    }
    FlashKdaC32Contract::Variant variant;
    const auto error=FlashKdaC32Contract::Metadata(tokens,heads,values[0],counts[0],values[1],counts[1],
        context->GetOptionalInputDesc(9)!=nullptr,variant);
    if(error!=FlashKdaC32Contract::Error::None) {
        OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(),"sequence metadata","unsupported",FlashKdaC32Contract::Reason(error));return ge::GRAPH_FAILED;
    }
    if(context->GetPlatformInfo()==nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(),"platform info");return ge::GRAPH_FAILED;
    }
    auto platform=platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    FlashKdaC32Core::Capabilities caps{};
    caps.arch=platform.GetCurNpuArch()==NpuArch::DAV_2201 ? 2201:0;
    caps.aic=platform.GetCoreNumAic();caps.aiv=platform.GetCoreNumAiv();
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB,caps.ub);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L1,caps.l1);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A,caps.l0a);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B,caps.l0b);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C,caps.l0c);
    FlashKdaC32Core::Packet packet{};FlashKdaC32Plan::Config config{};
    if(!FlashKdaC32Plan::MakeConfig(variant,tokens,heads,values[0],counts[0],config) ||
        !FlashKdaC32Core::Select(caps,FlashKdaC32Contract::Family(variant),0,packet.plan)) {
        OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(),"platform/CorePlan","insufficient/unsupported",
            "DAV_2201,actual>=20AIC/40AIV,UB>=192640,L1>=204800,L0A>=65536,L0B>=57344,L0C>=131072");
        return ge::GRAPH_FAILED;
    }
    const auto* exportState=context->GetAttrs()->GetAttrPointer<bool>(12);
    const auto* stateVFirst=context->GetAttrs()->GetAttrPointer<bool>(5);
    if(exportState==nullptr || stateVFirst==nullptr)return ge::GRAPH_FAILED;
    config.hasInitial=context->GetOptionalInputDesc(7)!=nullptr;
    config.exportState=*exportState;
    const uint64_t sequences=config.sequences;
    for(size_t stateIndex=0;stateIndex<2;++stateIndex) {
        const auto* desc=stateIndex==0 ? context->GetOptionalInputDesc(7):context->GetOutputDesc(1);
        const auto* shape=stateIndex==0 ? context->GetOptionalInputShape(7):context->GetOutputShape(1);
        if((stateIndex==0 && !config.hasInitial) || (stateIndex==1 && !config.exportState))continue;
        if(desc==nullptr || shape==nullptr || desc->GetDataType()!=ge::DT_FLOAT || desc->GetStorageFormat()!=ge::FORMAT_ND) {
            OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(),"state descriptor","unsupported","FP32 ND state");return ge::GRAPH_FAILED;
        }
        const auto& st=shape->GetOriginShape();
        if(st.GetDimNum()!=4 || st.GetDim(0)!=int64_t(sequences) || st.GetDim(1)!=heads || st.GetDim(2)!=128 || st.GetDim(3)!=128) {
            OP_LOGE_FOR_INVALID_SHAPE(context->GetNodeName(),"state","mismatch","[Nseq,H,128,128]");return ge::GRAPH_FAILED;
        }
    }
    std::memcpy(&packet,&config,sizeof(config));
    uint64_t userBytes=FlashKdaC32Plan::WorkspaceBytes(variant);
    packet.state={FlashKdaC32Core::StateIOVersion,uint64_t(*stateVFirst),0,0};
    const float lower=*context->GetAttrs()->GetAttrPointer<float>(3);
    std::memcpy(&packet.lowerBits,&lower,sizeof(lower));
    packet.metadataVersion=1;
    if(variant==FlashKdaC32Plan::Variant::H4General || variant==FlashKdaC32Plan::Variant::H8General) {
        packet.roundsOffset=FlashKdaC32Tail::Align512(userBytes);
        userBytes=packet.roundsOffset+sequences*256;
    }
    if(config.hasInitial){packet.state.seedOffset=userBytes;userBytes+=sequences*uint64_t(heads)*32768;}
    if(config.exportState && *stateVFirst){packet.state.finalOffset=userBytes;userBytes+=sequences*uint64_t(heads)*65536;}

    auto* raw=context->GetRawTilingData();auto* workspace=context->GetWorkspaceSizes(1);
    if(raw==nullptr || raw->GetCapacity()<sizeof(packet) || workspace==nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(),"tiling/workspace capacity");return ge::GRAPH_FAILED;
    }
    const uint64_t key=GET_TPL_TILING_KEY(uint64_t(variant),packet.plan.activeAic);
    context->SetTilingKey(key);context->SetBlockDim(packet.plan.activeAic);
    workspace[0]=platform.GetLibApiWorkSpaceSize()+userBytes;
    std::memcpy(raw->GetData(),&packet,sizeof(packet));raw->SetDataSize(sizeof(packet));
    const char* audit=std::getenv("FLASH_KDA_C32_AUDIT");
    if(audit!=nullptr && std::strcmp(audit,"1")==0)
        std::fprintf(stderr,"FLASH_KDA_C32_PLAN policy=%llu T=%lld H=%lld variant=%u key=%llu block=%llu mix=%llu "
            "actual_aic=%llu actual_aiv=%llu ub=%llu l1=%llu l0a=%llu l0b=%llu l0c=%llu "
            "P=%llu C=%llu Vp=%llu Vc=%llu bands=%llu slots=%llu tasks=%llu workspace=%llu packet=%zu\n",
            (unsigned long long)FlashKdaC32Contract::PolicyIdentity,(long long)tokens,(long long)heads,unsigned(variant),
            (unsigned long long)key,(unsigned long long)packet.plan.activeAic,(unsigned long long)(2*packet.plan.activeAic),
            (unsigned long long)caps.aic,(unsigned long long)caps.aiv,(unsigned long long)caps.ub,(unsigned long long)caps.l1,
            (unsigned long long)caps.l0a,(unsigned long long)caps.l0b,(unsigned long long)caps.l0c,
            (unsigned long long)packet.plan.scoreAic,(unsigned long long)packet.plan.consumerAic,
            (unsigned long long)packet.plan.prepareAiv,(unsigned long long)packet.plan.consumerAiv,
            (unsigned long long)packet.plan.valueBands,(unsigned long long)packet.plan.slots,
            (unsigned long long)packet.plan.logicalTasks,(unsigned long long)workspace[0],sizeof(packet));
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus Parse(gert::TilingParseContext*) {return ge::GRAPH_SUCCESS;}
IMPL_OP_OPTILING(FlashKdaFwdC32).Tiling(Tiling).TilingParse<FlashKdaFwdC32CompileInfo>(Parse);
} // namespace optiling
