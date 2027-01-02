// Development-only C++ ACLNN runner. No Python/ctypes operator bridge.
#include "acl/acl.h"
#include "aclnn_chunk_gdn2_fwd.h"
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
int main(int argc,char **argv) {
 if(argc!=4){std::cerr<<"usage: forward_probe LIBCUST_OPAPI CASE_DIR DEVICE\n";return 2;}
 try {
  void *lib=dlopen(argv[1],RTLD_NOW|RTLD_GLOBAL);if(!lib)throw std::runtime_error(dlerror());
  auto get=reinterpret_cast<decltype(&aclnnChunkGdn2FwdGetWorkspaceSize)>(dlsym(lib,"aclnnChunkGdn2FwdGetWorkspaceSize"));
  auto run=reinterpret_cast<decltype(&aclnnChunkGdn2Fwd)>(dlsym(lib,"aclnnChunkGdn2Fwd"));
  if(!get||!run)throw std::runtime_error("GDN2 full forward symbols missing");
  const std::string dir=argv[2];int64_t code,B,H,N,S,norm,gate,safe,exp,vfirst,ncu,gtype,btype,wtype;
  std::ifstream meta(dir+"/full_meta.txt");
  if(!(meta>>code>>B>>H>>N>>S>>norm>>gate>>safe>>exp>>vfirst>>ncu>>gtype>>btype>>wtype))throw std::runtime_error("Invalid metadata");
  std::vector<int64_t> bounds(ncu);for(auto &x:bounds)if(!(meta>>x))throw std::runtime_error("Invalid cu");
  const bool packed=code>=2;const int64_t seq=ncu?ncu-1:B;
  int64_t chunks=(S+63)/64;if(ncu){chunks=0;for(size_t i=1;i<bounds.size();++i)chunks+=(bounds[i]-bounds[i-1]+63)/64;}
  Check(aclInit(nullptr),"aclInit");int dev=std::stoi(argv[3]);Check(aclrtSetDevice(dev),"device");
  aclrtStream stream;Check(aclrtCreateStream(&stream),"stream");
  {
   int64_t D=128;std::ifstream dimFile(dir+"/head_dim.txt");dimFile>>D;
   auto qshape=[&](int64_t h){return code==0?std::vector<int64_t>{B,S,h,D}:code==1?std::vector<int64_t>{B,h,S,D}:code==2?std::vector<int64_t>{S,h,D}:std::vector<int64_t>{h,S,D};};
   auto hshape=[&](int64_t h,int64_t d){return packed?std::vector<int64_t>{h,S,d}:std::vector<int64_t>{B,h,S,d};};
   auto gshape=ncu?std::vector<int64_t>{S,N,D}:std::vector<int64_t>{B,S,N,D};
   std::string storage="bfloat16";std::ifstream storageFile(dir+"/storage_dtype.txt");storageFile>>storage;
   const auto dtype=storage=="float16"?ACL_FLOAT16:ACL_BF16;
   Tensor q(qshape(H),dtype,dir+"/q.bin"),k(qshape(H),dtype,dir+"/k.bin"),v(qshape(N),dtype,dir+"/v.bin");
   Tensor g(gshape,gtype?ACL_BF16:ACL_FLOAT,dir+"/g.bin"),b(gshape,btype?ACL_BF16:ACL_FLOAT,dir+"/b_gate.bin"),write(gshape,wtype?ACL_BF16:ACL_FLOAT,dir+"/w_gate.bin");
   Tensor initial({seq,N,D,D},ACL_FLOAT,dir+"/initial_state.bin"),a({N},ACL_FLOAT,dir+"/A_log.bin"),dt({N*D},ACL_FLOAT,dir+"/dt_bias.bin");
   std::vector<std::unique_ptr<Tensor>> out;
   const char *names[]={"attn_out","final_state","gk","Aqk","Akk","w","u","qg","kg","v_new","h","q_hat","k_hat","q_rstd","k_rstd"};
   for(int i=0;i<15;++i){
    auto shape=i==0?(packed?std::vector<int64_t>{S,N,D}:std::vector<int64_t>{B,S,N,D}):i==1?std::vector<int64_t>{seq,N,D,D}:i==10?(packed?std::vector<int64_t>{chunks,N,D,D}:std::vector<int64_t>{B,chunks,N,D,D}):i>=13?(packed?std::vector<int64_t>{H,S}:std::vector<int64_t>{B,H,S}):hshape(i>=11?H:N,i==3||i==4?64:D);
    out.emplace_back(new Tensor(shape,i==1||i==2||i>=13?ACL_FLOAT:dtype));
   }
   aclIntArray *cu=ncu?aclCreateIntArray(bounds.data(),bounds.size()):nullptr;
   const char *layouts[]={"BSND","BNSD","TND","NTD"};aclOpExecutor *executor=nullptr;uint64_t ws=0;
   Check(get(q.desc,k.desc,v.desc,g.desc,b.desc,write.desc,gate?a.desc:nullptr,gate?dt.desc:nullptr,initial.desc,cu,nullptr,
    layouts[code],1.0/std::sqrt(static_cast<double>(D)),64,safe,-5.,gate,vfirst,1e-6,norm,exp,
    out[0]->desc,out[1]->desc,out[2]->desc,out[3]->desc,out[4]->desc,out[5]->desc,out[6]->desc,out[7]->desc,
    out[8]->desc,out[9]->desc,out[10]->desc,out[11]->desc,out[12]->desc,out[13]->desc,out[14]->desc,&ws,&executor),"get workspace");
   void *workspace=nullptr;if(ws){Check(aclrtMalloc(&workspace,ws,ACL_MEM_MALLOC_NORMAL_ONLY),"workspace");Check(aclrtMemset(workspace,ws,0,ws),"clear workspace");}
   std::cout<<"KERNEL_BEGIN full_forward workspace="<<ws<<std::endl;
   Check(run(workspace,ws,executor,stream),"launch");Check(aclrtSynchronizeStream(stream),"sync");std::cout<<"KERNEL_DONE"<<std::endl;
   for(int i=0;i<15;++i)out[i]->Save(dir+"/"+names[i]+"_dut.bin");initial.Save(dir+"/initial_state_after.bin");
   if(workspace)aclrtFree(workspace);if(cu)aclDestroyIntArray(cu);
  }
  aclrtDestroyStream(stream);aclrtResetDevice(dev);aclFinalize();dlclose(lib);return 0;
 } catch(const std::exception &e){std::cerr<<"ERROR: "<<e.what()<<std::endl;return 1;}
}
