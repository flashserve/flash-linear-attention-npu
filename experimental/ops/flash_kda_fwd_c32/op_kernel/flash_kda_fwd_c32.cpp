// A2/A3 complete forward; named route configurations share arch22 components.
#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "flash_kda_fwd_c32_tiling_key.h"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201
#include "arch22/flash_kda_fwd_c32/flash_kda_fwd_c32.h"
#endif

template<uint32_t NATIVE_VARIANT,uint32_t ACTIVE_AIC>
__global__ __aicore__ void flash_kda_fwd_c32(
    GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,GM_ADDR alog,
    GM_ADDR dt,GM_ADDR initial,GM_ADDR cu,GM_ADDR chunkIndices,GM_ADDR output,GM_ADDR final,GM_ADDR workspace,GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    static_assert(NATIVE_VARIANT>=1 && NATIVE_VARIANT<=16);
    static_assert(ACTIVE_AIC==20 || ACTIVE_AIC==24);
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201
    (void)chunkIndices;
    GM_ADDR userWorkspace=AscendC::GetUserWorkspace(workspace);
    const auto* packet=reinterpret_cast<const __gm__ FlashKdaC32Core::Packet*>(tiling);
    if(packet->state.version!=FlashKdaC32Core::StateIOVersion || packet->metadataVersion!=1)return;
    const float lower=*reinterpret_cast<const __gm__ float*>(tiling+200);
    const uint32_t states=uint32_t(packet->sequences*packet->heads);
    GM_ADDR seed=initial;
    if(packet->hasInitial) {
        seed=userWorkspace+packet->state.seedOffset;
#if defined(__DAV_C220_VEC__)
        FlashKdaC32StateIO::PrepareSeed<ACTIVE_AIC>(initial,seed,states,packet->state.valueFirst!=0);
#endif
    }
    GM_ADDR stateOutput=packet->exportState && packet->state.valueFirst ? userWorkspace+packet->state.finalOffset:final;

    if constexpr(NATIVE_VARIANT>=15) {
#if defined(__DAV_C220_VEC__)
        FlashKdaC32StateIO::PrepareRounds<ACTIVE_AIC>(cu,tiling,userWorkspace+packet->roundsOffset,uint32_t(packet->sequences));
#endif
        AscendC::SyncAll<false>();
        FlashKdaC32::GeneralRun<NATIVE_VARIANT==15 ? 4:8,ACTIVE_AIC>(
            q,k,v,g,beta,alog,dt,seed,userWorkspace,output,stateOutput,tiling,lower);
    }
    else if constexpr(NATIVE_VARIANT==1) {
        FlashKdaC32::H4DenseShort::Run<ACTIVE_AIC>(
            q,k,v,g,beta,alog,dt,seed,userWorkspace,output,stateOutput,tiling,tiling+48,lower);
    }
    else if constexpr(NATIVE_VARIANT==2) {
        FlashKdaC32::H4DenseLong::Run<ACTIVE_AIC>(
            q,k,v,g,beta,alog,dt,seed,userWorkspace,output,stateOutput,tiling,tiling+48,lower);
    }
    else if constexpr(NATIVE_VARIANT==3) {
        FlashKdaC32::H4VarlenShort::Run<ACTIVE_AIC>(
            q,k,v,g,beta,alog,dt,seed,userWorkspace,output,stateOutput,tiling,tiling+48,lower);
    }
    else if constexpr(NATIVE_VARIANT==4) {
        FlashKdaC32::H4VarlenLong::Run<ACTIVE_AIC>(
            q,k,v,g,beta,alog,dt,seed,userWorkspace,output,stateOutput,tiling,tiling+48,lower);
    }
    else if constexpr(NATIVE_VARIANT==5) {
        FlashKdaC32::H8Dense::Run<ACTIVE_AIC>(
            q,k,v,g,beta,alog,dt,seed,userWorkspace,output,stateOutput,tiling,tiling+48,lower);
    }
    else if constexpr(NATIVE_VARIANT==6) {
        FlashKdaC32::H8VarlenShort::Run<ACTIVE_AIC>(
            q,k,v,g,beta,alog,dt,seed,userWorkspace,output,stateOutput,tiling,tiling+48,lower);
    }
    else if constexpr(NATIVE_VARIANT==7) {
        FlashKdaC32::H8VarlenLong::Run<ACTIVE_AIC>(
            q,k,v,g,beta,alog,dt,seed,userWorkspace,output,stateOutput,tiling,tiling+48,lower);
    }
    else if constexpr(NATIVE_VARIANT==8) {
        FlashKdaC32::H4DenseShortTail::Run<ACTIVE_AIC>(
            q,k,v,g,beta,alog,dt,seed,userWorkspace,output,stateOutput,tiling,tiling+48,lower);
    }
    else if constexpr(NATIVE_VARIANT==9) {
        FlashKdaC32::H4DenseLongTail::Run<ACTIVE_AIC>(
            q,k,v,g,beta,alog,dt,seed,userWorkspace,output,stateOutput,tiling,tiling+48,lower);
    }
    else if constexpr(NATIVE_VARIANT==10) {
        FlashKdaC32::H4VarlenShortTail::Run<ACTIVE_AIC>(
            q,k,v,g,beta,alog,dt,seed,userWorkspace,output,stateOutput,tiling,tiling+48,lower);
    }
    else if constexpr(NATIVE_VARIANT==11) {
        FlashKdaC32::H4VarlenLongTail::Run<ACTIVE_AIC>(
            q,k,v,g,beta,alog,dt,seed,userWorkspace,output,stateOutput,tiling,tiling+48,lower);
    }
    else if constexpr(NATIVE_VARIANT==12) {
        FlashKdaC32::H8DenseTail::Run<ACTIVE_AIC>(
            q,k,v,g,beta,alog,dt,seed,userWorkspace,output,stateOutput,tiling,tiling+48,lower);
    }
    else if constexpr(NATIVE_VARIANT==13) {
        FlashKdaC32::H8VarlenShortTail::Run<ACTIVE_AIC>(
            q,k,v,g,beta,alog,dt,seed,userWorkspace,output,stateOutput,tiling,tiling+48,lower);
    }
    else if constexpr(NATIVE_VARIANT==14) {
        FlashKdaC32::H8VarlenLongTail::Run<ACTIVE_AIC>(
            q,k,v,g,beta,alog,dt,seed,userWorkspace,output,stateOutput,tiling,tiling+48,lower);
    }
    if(packet->exportState && packet->state.valueFirst) {
        // Run's endpoint writers have retired MTE3. Join the entire gang
        // before any worker transposes a different head's final matrix.
        AscendC::SyncAll<false>();
#if defined(__DAV_C220_VEC__)
        FlashKdaC32StateIO::TransposeFinal<ACTIVE_AIC>(stateOutput,final,states);
#endif
    }
#endif
}
