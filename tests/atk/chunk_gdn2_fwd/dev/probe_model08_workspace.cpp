// Descriptor-only workspace query: never launches kernels or dereferences the
// shared tiny backing pointer. This is not a correctness/device execution test.
#include "acl/acl.h"
#include "aclnn_chunk_gdn2_fwd.h"
#include "aclnn_chunk_kda_fwd_v2.h"
#include <dlfcn.h>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

struct Desc {
    aclTensor *ptr;
    Desc(std::vector<int64_t> shape, aclDataType dtype, void *backing) {
        std::vector<int64_t> strides(shape.size()); int64_t count=1;
        for(int i=static_cast<int>(shape.size())-1;i>=0;--i){strides[i]=count;count*=shape[i];}
        ptr=aclCreateTensor(shape.data(),shape.size(),dtype,strides.data(),0,
                            ACL_FORMAT_ND,shape.data(),shape.size(),backing);
        if(!ptr)throw std::runtime_error("aclCreateTensor failed");
    }
    ~Desc(){aclDestroyTensor(ptr);}
};
int main(int argc,char **argv) {
    if(argc!=5){std::cerr<<"usage: probe LIB OPERATOR LAYOUT DEVICE\n";return 2;}
    auto check=[](int rc){if(rc)throw std::runtime_error("ACL status "+std::to_string(rc));};
    try {
        check(aclInit(nullptr));check(aclrtSetDevice(std::stoi(argv[4])));
        void *backing=nullptr;check(aclrtMalloc(&backing,512,ACL_MEM_MALLOC_NORMAL_ONLY));
        void *lib=dlopen(argv[1],RTLD_NOW|RTLD_GLOBAL);if(!lib)throw std::runtime_error(dlerror());
        const std::string op=argv[2],layout=argv[3];
        const std::vector<int64_t> shape=layout=="BSND"?std::vector<int64_t>{16,16384,32,128}:std::vector<int64_t>{16,32,16384,128};
        Desc q(shape,ACL_BF16,backing),k(shape,ACL_BF16,backing),v(shape,ACL_BF16,backing),g(op=="kda"?shape:std::vector<int64_t>{16,16384,32,128},ACL_FLOAT,backing);
        Desc b(op=="kda"?(layout=="BSND"?std::vector<int64_t>{16,16384,32}:std::vector<int64_t>{16,32,16384}):std::vector<int64_t>{16,16384,32,128},ACL_FLOAT,backing);
        Desc w({16,16384,32,128},ACL_FLOAT,backing),a({32},ACL_FLOAT,backing),dt({4096},ACL_FLOAT,backing);
        Desc out({16,16384,32,128},ACL_BF16,backing),state({16,32,128,128},ACL_FLOAT,backing);
        Desc aqk({16,32,16384,64},ACL_BF16,backing),akk({16,32,16384,64},ACL_BF16,backing);
        uint64_t bytes=0;aclOpExecutor *exec=nullptr;int rc;
        if(op=="kda") {
            auto get=reinterpret_cast<decltype(&aclnnChunkKdaFwdV2GetWorkspaceSize)>(dlsym(lib,"aclnnChunkKdaFwdV2GetWorkspaceSize"));
            if(!get)throw std::runtime_error("KDA symbol missing");
            rc=get(q.ptr,k.ptr,v.ptr,g.ptr,b.ptr,a.ptr,dt.ptr,nullptr,nullptr,nullptr,layout.c_str(),
                0.08838834764831845,64,true,-5.0,true,true,1e-6,false,false,false,true,
                out.ptr,state.ptr,nullptr,aqk.ptr,akk.ptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,
                nullptr,nullptr,nullptr,nullptr,nullptr,&bytes,&exec);
        } else {
            auto get=reinterpret_cast<decltype(&aclnnChunkGdn2FwdGetWorkspaceSize)>(dlsym(lib,"aclnnChunkGdn2FwdGetWorkspaceSize"));
            if(!get)throw std::runtime_error("GDN2 symbol missing");
            rc=get(q.ptr,k.ptr,v.ptr,g.ptr,b.ptr,w.ptr,a.ptr,dt.ptr,nullptr,nullptr,nullptr,layout.c_str(),
                0.08838834764831845,64,true,-5.0,true,true,1e-6,false,true,
                out.ptr,state.ptr,nullptr,aqk.ptr,akk.ptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,
                nullptr,nullptr,nullptr,nullptr,&bytes,&exec);
        }
        std::cout<<"{\"operator\":\""<<op<<"\",\"layout\":\""<<layout<<"\",\"status\":"<<rc<<",\"workspace_bytes\":"<<bytes<<"}"<<std::endl;
        // Process exit releases the query-only executor and tiny dummy allocation.
        std::_Exit(rc?1:0);
    } catch(const std::exception &e){std::cerr<<e.what()<<std::endl;return 1;}
}
