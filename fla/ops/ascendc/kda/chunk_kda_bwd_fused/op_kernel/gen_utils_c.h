
// Implement Init for set/wait flag mechanism in Cube
// Implement Cube-side set/wait_intra_block with the "pseudo-set method"

#define FIXtoMTE3_L1Release  0
#define FIXtoMTE3_UBReady  2
#define FIXtoV_UBReady 3
#define MTE1toV_UBReady 5
#define VtoFIX_UBRelease 6
#define VtoMTE1_UBRelease 8
#define MTE3toMTE1_L1Ready 9
#define MTE3toMTE1_UBRelease 11
#define MTE1toMTE3_L1Release 12
#define MTE3toFIX_UBRelease 14

class SyncCV
{
public:
    uint32_t vecSetState[16] = {};
    uint32_t vecSetQue1[16][30] = {};
    uint32_t hSQ[16] = {};
    uint32_t tSQ[16] = {};
    uint32_t cnt[16] = {};
    //uint32_t vecSetQue2[16][8] = {};

    __aicore__ inline void Init() {
        for(int i = 0; i < 8; i ++) {
            set_flag(PIPE_M, PIPE_MTE1, i);
            set_flag(PIPE_FIX, PIPE_M, i);
            set_flag(PIPE_MTE1, PIPE_MTE2, i);
        }
    }

    template <uint32_t type>
    __aicore__ inline void SetIntraBlock(uint32_t buffid) {
#ifdef KDA_TRACE_SYNC
        AscendC::printf("SET_C type=%d buff=%d cnt=%d h=%d t=%d state=%x\n",
                        type, buffid, cnt[type], hSQ[type], tSQ[type], vecSetState[type]);
#endif
        if constexpr (type == FIXtoMTE3_L1Release || type == FIXtoV_UBReady) {
            set_intra_block(PIPE_FIX, type + ((cnt[type]/15)&1));
            set_intra_block(PIPE_FIX, type + ((cnt[type]/15)&1) + 16);
            cnt[type] ++;
        }
        else if constexpr (type == FIXtoMTE3_UBReady) {
            set_intra_block(PIPE_FIX, type);
            set_intra_block(PIPE_FIX, type + 16);
        }
        else if constexpr (type == MTE1toMTE3_L1Release) {
            set_intra_block(PIPE_MTE1, type + ((cnt[type]/15)&1));
            set_intra_block(PIPE_MTE1, type + ((cnt[type]/15)&1) + 16);
            cnt[type] ++;
        }
        else if constexpr (type == MTE1toV_UBReady) {
            set_intra_block(PIPE_MTE1, type);
            set_intra_block(PIPE_MTE1, type + 16);
        }
        else {
            vecSetState[type] = (vecSetState[type]) | ((uint32_t)1 << buffid);
            vecSetQue1[type][hSQ[type]] = buffid;
            // uint32_t t = vecSetQue2[type][(pSQ[type]) /4];
            // uint32_t slot = (pSQ[type]) & ((uint32_t)3);
            // uint32_t mask = ((uint32_t)0xFF) << (slot*8);
            // mask = ~mask;
            // t = t & mask;
            // t += buffid << (slot*8);
            // vecSetQue2[type][(pSQ[type]) /4] = t;
            //vecSetQue2[type][(hSQ[type]) >> 2] = ((vecSetQue2[type][(hSQ[type]) >> 2]) & (~(((uint32_t)255) << (((hSQ[type]) & (uint32_t)3) << (uint32_t)3)))) | (buffid << (((hSQ[type]) & (uint32_t)3) << (uint32_t)3));
            hSQ[type] ++;
            hSQ[type] -= 30*(hSQ[type] >= 30);
        }
    }

    template <uint32_t type>
    __aicore__ inline void WaitIntraBlock(uint32_t buffid) {
#ifdef KDA_TRACE_SYNC
        AscendC::printf("WAIT_C type=%d buff=%d cnt=%d h=%d t=%d state=%x\n",
                        type, buffid, cnt[type], hSQ[type], tSQ[type], vecSetState[type]);
#endif
        while(((vecSetState[type]) & ((uint32_t)1 << buffid))) {
            //uint32_t id2 = ((vecSetQue2[type][(tSQ[type]) >> 2]) >> (((tSQ[type]) & (uint32_t)3) << (uint32_t)3)) & ((uint32_t)255);
            uint32_t id1 = vecSetQue1[type][tSQ[type]];
            tSQ[type] ++;
            tSQ[type] -= 30*(tSQ[type] >= 30);
            vecSetState[type] = (vecSetState[type]) & (~((uint32_t)1 << id1));
            // uint32_t t = vecSetQue2[type][(pSQ[type]) /4];
            // uint32_t slot = (pSQ[type]) & ((uint32_t)3);
            // t = t >> (slot*8);
            // uint32_t id2 = t & (uint32_t)0xFF;
            // if(id1 == id2) vecSetState[type] = (vecSetState[type]) & (~((uint32_t)1 << id1));
            // if(id1 != id2) vecSetState[type] = (vecSetState[type]) & (~((uint32_t)1 << id2));
            if constexpr (type == VtoFIX_UBRelease || type == MTE3toFIX_UBRelease) {
                wait_intra_block(PIPE_FIX, type + ((cnt[type]/15)&1));
                wait_intra_block(PIPE_FIX, type + ((cnt[type]/15)&1) + 16);
                cnt[type] ++;
            }
            if constexpr (type == MTE3toMTE1_L1Ready) {
                wait_intra_block(PIPE_MTE1, type + ((cnt[type]/15)&1));
                wait_intra_block(PIPE_MTE1, type + ((cnt[type]/15)&1) + 16);
                cnt[type] ++;
            }
            if constexpr (type == VtoMTE1_UBRelease || type == MTE3toMTE1_UBRelease) {
                wait_intra_block(PIPE_MTE1, type);
                wait_intra_block(PIPE_MTE1, type + 16);
            }
        }
    }

    __aicore__ inline void Finalize() {
#ifdef KDA_TRACE_SYNC
        AscendC::printf("FINALIZE_C\n");
#endif
        for(int i = 0; i < 8; i ++) {
            wait_flag(PIPE_M, PIPE_MTE1, i);
            wait_flag(PIPE_FIX, PIPE_M, i);
            wait_flag(PIPE_MTE1, PIPE_MTE2, i);
        }
    }
};

#ifdef KDA_TRACE_SYNC_DETAIL
#define TRACE_SET_FLAG(src, dst, buff) do { \
    AscendC::printf("SET_FLAG src=%d dst=%d buff=%d\n", src, dst, buff); \
    set_flag(src, dst, buff); \
} while (0)
#define TRACE_WAIT_FLAG(src, dst, buff) do { \
    AscendC::printf("WAIT_FLAG src=%d dst=%d buff=%d\n", src, dst, buff); \
    wait_flag(src, dst, buff); \
} while (0)
#define TRACE_GET_BUF(pipe, buff, offset) do { \
    AscendC::printf("GET_BUF pipe=%d buff=%d line=%d\n", pipe, buff, __LINE__); \
    get_buf(pipe, buff, offset); \
} while (0)
#define TRACE_RLS_BUF(pipe, buff, offset) do { \
    AscendC::printf("RLS_BUF pipe=%d buff=%d line=%d\n", pipe, buff, __LINE__); \
    rls_buf(pipe, buff, offset); \
} while (0)
#endif
