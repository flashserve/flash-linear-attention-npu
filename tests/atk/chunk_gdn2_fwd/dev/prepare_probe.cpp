// Development-only C++ ACLNN runner. No Python/ctypes operator bridge.
#include "acl/acl.h"
#include "aclnn_chunk_gdn2_fwd_prepare.h"
#include <dlfcn.h>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>
#include <string>
#include <chrono>
#include <cmath>

static void Check(int code, const char *what) {
    if (code) throw std::runtime_error(std::string(what)+": "+std::to_string(code));
}
struct Tensor {
    aclTensor *desc=nullptr; void *device=nullptr; size_t bytes=0;
    Tensor(const std::vector<int64_t> &shape, aclDataType dtype,
           const std::string &input="") {
        int64_t count=1;std::vector<int64_t> strides(shape.size());
        for(int i=shape.size()-1;i>=0;--i){strides[i]=count;count*=shape[i];}
        bytes=count*(dtype==ACL_BF16||dtype==ACL_FLOAT16?2:4);
        Check(aclrtMalloc(&device,bytes,ACL_MEM_MALLOC_NORMAL_ONLY),"malloc tensor");
        Check(aclrtMemset(device,bytes,0,bytes),"zero tensor");
        if(!input.empty()){
            std::ifstream f(input,std::ios::binary);std::vector<char> host(bytes);
            if(!f.read(host.data(),bytes) || f.peek()!=EOF) throw std::runtime_error("Invalid input "+input);
            Check(aclrtMemcpy(device,bytes,host.data(),bytes,ACL_MEMCPY_HOST_TO_DEVICE),"copy input");
        }
        desc=aclCreateTensor(shape.data(),shape.size(),dtype,strides.data(),0,
                             ACL_FORMAT_ND,shape.data(),shape.size(),device);
        if(!desc)throw std::runtime_error("aclCreateTensor failed");
    }
    void Save(const std::string &path){
        std::vector<char> host(bytes);Check(aclrtMemcpy(host.data(),bytes,device,bytes,ACL_MEMCPY_DEVICE_TO_HOST),"copy output");
        std::ofstream f(path,std::ios::binary);f.write(host.data(),bytes);
        if(!f)throw std::runtime_error("Save failed "+path);
    }
    ~Tensor(){if(desc)aclDestroyTensor(desc);if(device)aclrtFree(device);}
};
int main(int argc,char **argv){
    if(argc!=4){std::cerr<<"usage: prepare_probe LIBCUST_OPAPI CASE_DIR DEVICE\n";return 2;}
    try{
        void *lib=dlopen(argv[1],RTLD_NOW|RTLD_GLOBAL);
        if(!lib)throw std::runtime_error(dlerror());
        auto get=reinterpret_cast<decltype(&aclnnChunkGdn2FwdPrepareGetWorkspaceSize)>(dlsym(lib,"aclnnChunkGdn2FwdPrepareGetWorkspaceSize"));
        auto run=reinterpret_cast<decltype(&aclnnChunkGdn2FwdPrepare)>(dlsym(lib,"aclnnChunkGdn2FwdPrepare"));
        if(!get||!run)throw std::runtime_error("GDN2 Prepare symbols missing");
        const std::string dir=argv[2];int64_t B,H,N,S,norm,gate,safe,exp,stop,ncu;
        std::ifstream meta(dir+"/meta.txt");
        if(!(meta>>B>>H>>N>>S>>norm>>gate>>safe>>exp>>stop>>ncu))throw std::runtime_error("Invalid metadata");
        std::vector<int64_t> bounds(ncu);for(auto &x:bounds)if(!(meta>>x))throw std::runtime_error("Invalid cu");
        Check(aclInit(nullptr),"aclInit");const int dev=std::stoi(argv[3]);
        Check(aclrtSetDevice(dev),"set device");aclrtStream stream;Check(aclrtCreateStream(&stream),"create stream");
        {
            std::string storage="bfloat16";std::ifstream storageFile(dir+"/storage_dtype.txt");storageFile>>storage;
            const auto dtype=storage=="float16"?ACL_FLOAT16:ACL_BF16;
            int64_t D=128;std::ifstream dimFile(dir+"/head_dim.txt");dimFile>>D;
            Tensor q({B,H,S,D},dtype,dir+"/q.bin"), k({B,H,S,D},dtype,dir+"/k.bin"),v({B,N,S,D},dtype,dir+"/v.bin");
            Tensor g({B,N,S,D},ACL_FLOAT,dir+"/g.bin"), b({B,N,S,D},ACL_FLOAT,dir+"/b_gate.bin"),w({B,N,S,D},ACL_FLOAT,dir+"/w_gate.bin");
            Tensor a({N},ACL_FLOAT,dir+"/A_log.bin"),dt({N*D},ACL_FLOAT,dir+"/dt_bias.bin");
            std::vector<std::unique_ptr<Tensor>> out;
            const char *names[]={"gk","aqk","akk","w","u","qg","kg","qg_scaled","q_hat","k_hat","q_rstd","k_rstd"};
            for(int i=0;i<12;++i){
                auto shape=i<8?std::vector<int64_t>{B,N,S,i==1||i==2?64:D}:i<10?std::vector<int64_t>{B,H,S,D}:std::vector<int64_t>{B,H,S};
                out.emplace_back(new Tensor(shape,i==0||i>=10?ACL_FLOAT:dtype));
            }
            aclIntArray *cu=ncu?aclCreateIntArray(bounds.data(),bounds.size()):nullptr;
            aclOpExecutor *executor=nullptr;uint64_t ws=0;
            Check(get(q.desc,k.desc,v.desc,g.desc,b.desc,w.desc,gate?a.desc:nullptr,gate?dt.desc:nullptr,cu,nullptr,
                      "BNSD",1.0/std::sqrt(static_cast<double>(D)),64,1e-6,norm,gate,safe,-5.,exp,
                      out[0]->desc,out[1]->desc,out[2]->desc,out[3]->desc,out[4]->desc,out[5]->desc,
                      out[6]->desc,out[7]->desc,out[8]->desc,out[9]->desc,out[10]->desc,out[11]->desc,
                      stop,&ws,&executor),"get workspace");
            void *workspace=nullptr;if(ws){Check(aclrtMalloc(&workspace,ws,ACL_MEM_MALLOC_NORMAL_ONLY),"malloc workspace");Check(aclrtMemset(workspace,ws,0,ws),"zero workspace");}
            std::cout<<"KERNEL_BEGIN stage="<<stop<<" workspace="<<ws<<std::endl;
            const auto start=std::chrono::steady_clock::now();
            Check(run(workspace,ws,executor,stream),"launch");Check(aclrtSynchronizeStream(stream),"synchronize");
            auto ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
            std::cout<<"KERNEL_DONE elapsed_ms="<<ms<<std::endl;
            for(int i=0;i<12;++i)out[i]->Save(dir+"/"+names[i]+"_dut.bin");
            if(workspace){
                // Keep the actual ACL workspace, including the framework prefix.
                // The decoder verifies the independently addressed trace records.
                std::vector<char> host(ws);
                Check(aclrtMemcpy(host.data(),ws,workspace,ws,ACL_MEMCPY_DEVICE_TO_HOST),"copy workspace");
                std::ofstream f(dir+"/workspace_dut.bin",std::ios::binary);f.write(host.data(),ws);
                aclrtFree(workspace);
            }
            if(cu)aclDestroyIntArray(cu);
        }
        aclrtDestroyStream(stream);aclrtResetDevice(dev);aclFinalize();dlclose(lib);return 0;
    }catch(const std::exception &e){std::cerr<<"ERROR: "<<e.what()<<std::endl;return 1;}
}
