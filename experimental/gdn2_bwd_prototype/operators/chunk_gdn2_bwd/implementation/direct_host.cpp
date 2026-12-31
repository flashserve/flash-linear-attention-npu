// Standalone ACL direct invocation. No PyTorch or alternative operator golden.
#include "gdn2_types.h"
#include "gdn2_workspace.h"
#include <acl/acl.h>
#include <tiling/platform/platform_ascendc.h>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <utility>
extern "C" int rtGetC2cCtrlAddr(uint64_t *,uint32_t *);
extern "C" void gdn2_a3_launch(Gdn2::Params const *,aclrtStream,uint64_t);
namespace fs=std::filesystem;
using namespace Gdn2;
static char const* inNames[]={"q","k","v","b","wg","g","do","A","Aqk","initial_state","dht","q_rstd","k_rstd","a_log","dt_bias","w_wy","v_new","h"};
static char const* outNames[]={"dq","dk","dv","db","dwg","dg","dh0","dA_log","ddt_bias"};
void check(int code,char const *what){if(code)throw std::runtime_error(std::string(what)+" rc="+std::to_string(code));}
#define CK(x) check(x,#x)
struct Desc {Tensor t;uint64_t dims[4]={},bytes=0;bool present=false;};
struct Device {
 std::vector<void*> allocations;aclrtStream stream=nullptr;bool initialized=false,set=false;int id;
 explicit Device(int n):id(n){CK(aclInit(nullptr));initialized=true;CK(aclrtSetDevice(id));set=true;CK(aclrtCreateStream(&stream));}
 ~Device(){if(stream)aclrtDestroyStream(stream);for(auto p:allocations)aclrtFree(p);if(set)aclrtResetDevice(id);if(initialized)aclFinalize();}
 void* alloc(uint64_t bytes){void *p=nullptr;CK(aclrtMalloc(&p,std::max<uint64_t>(bytes,512),ACL_MEM_MALLOC_HUGE_FIRST));allocations.push_back(p);return p;}
 void put(void *p,void const* data,uint64_t bytes){if(bytes)CK(aclrtMemcpy(p,bytes,data,bytes,ACL_MEMCPY_HOST_TO_DEVICE));}
 void get(void *p,void const* data,uint64_t bytes){if(bytes)CK(aclrtMemcpy(p,bytes,data,bytes,ACL_MEMCPY_DEVICE_TO_HOST));}
};
std::vector<char> read(fs::path path,uint64_t n){
 if(!fs::is_regular_file(path)||fs::file_size(path)!=n)throw std::runtime_error("file size mismatch: "+path.string());
 std::vector<char> b(n);std::ifstream f(path,std::ios::binary);if(n&&!f.read(b.data(),n))throw std::runtime_error("read failed");return b;
}
void write(fs::path path,std::vector<char> const& b){std::ofstream f(path,std::ios::binary);if(!f||(!b.empty()&&!f.write(b.data(),b.size())))throw std::runtime_error("write failed");}
void validDesc(Desc const& d){
 if(!d.present){if(d.bytes||d.t.rank)throw std::runtime_error("absent tensor has storage");return;}
 if(d.t.dtype>2||!d.t.rank||d.t.rank>4||d.t.strides[d.t.rank-1]!=1)throw std::runtime_error("dtype/rank/last stride");
 bool empty=false;uint64_t span=1;std::vector<std::pair<uint64_t,uint64_t>> axes;
 for(uint32_t i=0;i<d.t.rank;++i){if(!d.t.strides[i])throw std::runtime_error("nonpositive stride");empty|=!d.dims[i];if(d.dims[i]>1)axes.push_back({d.t.strides[i],d.dims[i]});}
 std::sort(axes.begin(),axes.end());uint64_t occupied=1;bool regular=true;
 for(auto a:axes){if(a.first<occupied)regular=false;occupied=plus(occupied,times(a.second-1,a.first));}
 // A sorted-stride bound is sufficient, not necessary. Interleaved positive
 // views can be nonoverlapping as well; verify their contiguous row intervals.
 if(!regular&&!empty){
  uint64_t rows=1;for(uint32_t i=0;i+1<d.t.rank;++i)rows=times(rows,d.dims[i]);
  std::vector<uint64_t> starts(rows);
  for(uint64_t i=0;i<rows;++i){uint64_t rest=i,offset=0;for(int axis=int(d.t.rank)-2;axis>=0;--axis){offset=plus(offset,times(rest%d.dims[axis],d.t.strides[axis]));rest/=d.dims[axis];}starts[i]=offset;}
  std::sort(starts.begin(),starts.end());for(uint64_t i=1;i<rows;++i)if(starts[i]-starts[i-1]<d.dims[d.t.rank-1])throw std::runtime_error("overlapping tensor");
 }
 if(!empty)for(uint32_t i=0;i<d.t.rank;++i)span=plus(span,times(d.dims[i]-1,d.t.strides[i]));
 uint64_t required=empty?0:times(span,d.t.dtype?2:4);
 if(d.bytes!=required)throw std::runtime_error("storage span mismatch");
}
bool sameShape(Desc const& d,std::vector<uint64_t> const& dims){if(d.t.rank!=dims.size())return false;for(size_t i=0;i<dims.size();++i)if(d.dims[i]!=dims[i])return false;return true;}
Desc output(std::vector<uint64_t> dims,uint32_t dtype){Desc d;d.present=true;d.t.rank=dims.size();d.t.dtype=dtype;uint64_t n=1;
 for(int i=int(dims.size())-1;i>=0;--i){d.dims[i]=dims[i];d.t.strides[i]=n;n=times(n,std::max<uint64_t>(dims[i],1));}
 for(auto a:dims)if(!a)n=0;d.bytes=times(n,dtype?2:4);return d;
}
int main(int argc,char **argv){try{
 if(argc<3)throw std::runtime_error("usage: gdn2_a3_direct CASE_DIR OUTPUT_DIR [--device 14] [--clusters 24] [--strategy auto|phase|seq] [--dump-workspace]");
 fs::path root=argv[1],out=argv[2];if(fs::exists(out))throw std::runtime_error("output directory already exists");
 int deviceId=14;std::string strategy="auto";bool dump=false;Params p;p.clusters=24;p.chunkSize=C;
 for(int i=3;i<argc;++i){std::string a=argv[i];if(a=="--dump-workspace")dump=true;
  else if(i+1<argc){std::string v=argv[++i];if(a=="--device")deviceId=std::stoi(v);else if(a=="--clusters")p.clusters=std::stoul(v);else if(a=="--strategy")strategy=v;else throw std::runtime_error("unknown option");}
  else throw std::runtime_error("missing option argument");}
 if(strategy!="auto"&&strategy!="phase"&&strategy!="seq")throw std::runtime_error("bad strategy");
 std::ifstream f(root/"case.txt");std::string magic;f>>magic;const bool extended=magic=="GDN2_DIRECT_V2";if(!extended&&magic!="GDN2_DIRECT_V1")throw std::runtime_error("bad fixture header");
 f>>p.sequences>>p.heads>>p.packed>>p.gateMode>>p.safe>>p.scale>>p.lowerBound;if(!f)throw std::runtime_error("invalid fixture configuration");
 if(!p.sequences||!p.heads||p.packed>1||p.gateMode>2||p.safe>2||!std::isfinite(p.scale)||!std::isfinite(p.lowerBound)||(p.safe&&p.gateMode!=2)||(p.safe==1&&(p.lowerBound < -5.0f || p.lowerBound>=0)))throw std::runtime_error("bad configuration");
 std::vector<uint64_t> lengths(p.sequences),meta(times(p.sequences,4));uint64_t tokens=0,works=0;
 for(uint32_t seq=0;seq<p.sequences;++seq){f>>lengths[seq];if(!f)throw std::runtime_error("invalid sequence metadata");uint64_t n=plus(lengths[seq],63)/64;
  if(n>UINT32_MAX)throw std::runtime_error("too many chunks per sequence");
  if(!p.packed&&lengths[seq]!=lengths[0])throw std::runtime_error("dense lengths differ");
  meta[seq*4]=tokens;meta[seq*4+1]=lengths[seq];meta[seq*4+2]=works;meta[seq*4+3]=n;
  tokens=plus(tokens,lengths[seq]);works=plus(works,times(n,p.heads));}
 p.tokens=tokens;p.works=works;std::vector<Desc> inputs(INPUT_COUNT),outputs(OUTPUT_COUNT);
 const unsigned descriptors=extended?INPUT_COUNT:SAVED_W;
 for(unsigned idx=0;idx<descriptors;++idx){auto &d=inputs[idx];unsigned present=0;f>>present>>d.t.dtype>>d.t.rank>>d.bytes;d.present=present==1;if(present>1)throw std::runtime_error("bad presence flag");for(auto &n:d.dims)f>>n;for(auto &n:d.t.strides)f>>n;if(!f)throw std::runtime_error("truncated fixture header");validDesc(d);}
 const auto width=[&](int input){
  const auto &d=inputs[input];
  if(!d.present||d.t.rank!=(p.packed?3u:4u))throw std::runtime_error("token tensor rank");
  const uint64_t n=d.dims[d.t.rank-1];
  if(n==0||n>256)throw std::runtime_error("unsupported channel width");
  return uint32_t(n);
 };
 p.keyDim=width(Q);p.valueDim=width(V);
 const uint32_t largest=std::max(p.keyDim,p.valueDim);
 p.paddedDim=largest<=64?64:largest<=128?128:256;
 const uint64_t capacity=p.packed?inputs[Q].dims[0]:tokens;
 if(capacity<tokens)throw std::runtime_error("sequence lengths exceed token capacity");
 std::vector<uint64_t> tokenShape=p.packed?std::vector<uint64_t>{capacity,p.heads,p.keyDim}:std::vector<uint64_t>{p.sequences,lengths[0],p.heads,p.keyDim};
 auto valueShape=tokenShape;valueShape.back()=p.valueDim;
 std::vector<uint64_t> stateShape={p.sequences,p.heads,p.keyDim,p.valueDim};
 for(int i=Q;i<=DO;++i)if(!inputs[i].present||!sameShape(inputs[i],(i==V||i==WG||i==DO)?valueShape:tokenShape))throw std::runtime_error("token tensor contract");
 const bool useSaved=inputs[SAVED_W].present;
 if(inputs[SAVED_R].present!=useSaved||inputs[SAVED_H].present!=useSaved)throw std::runtime_error("provide all of w_wy, v_new and h");
 if(useSaved&&(!sameShape(inputs[SAVED_W],tokenShape)||!sameShape(inputs[SAVED_R],valueShape)||!sameShape(inputs[SAVED_H],{works,p.keyDim,p.valueDim})))throw std::runtime_error("saved state contract");
 for(int i:{K,V,DO})if(inputs[i].t.dtype!=inputs[Q].t.dtype)throw std::runtime_error("q/k/v/do dtype mismatch");
 for(int i:{A,AQK})if(!inputs[i].present||!sameShape(inputs[i],{works,64,64}))throw std::runtime_error("cache tensor contract");
 for(int i:{H0,DHT})if(inputs[i].present&&(!sameShape(inputs[i],stateShape)||inputs[i].t.dtype))throw std::runtime_error("state tensor contract");
 auto normShape=tokenShape;normShape.back()=1;
 for(int i:{QRSTD,KRSTD})if(inputs[i].present&&(!sameShape(inputs[i],normShape)||inputs[i].t.dtype))throw std::runtime_error("norm tensor contract");
 if(p.gateMode==2){
  const auto &a=inputs[ALOG];
  if((!p.safe&&!a.present)||(a.present&&(a.t.dtype||!(sameShape(a,{p.heads})||sameShape(a,{p.heads,1})))))throw std::runtime_error("raw a_log contract");
 }
 else if(inputs[ALOG].present||inputs[BIAS].present)throw std::runtime_error("raw parameters in nonraw mode");
 if(inputs[BIAS].present&&(inputs[BIAS].t.dtype||!(sameShape(inputs[BIAS],{p.heads,p.keyDim})||sameShape(inputs[BIAS],{uint64_t(p.heads)*p.keyDim}))))throw std::runtime_error("raw bias contract");
 for(int i=0;i<5;++i)outputs[i]=output(i==DV||i==DWG?valueShape:tokenShape,inputs[i].t.dtype);outputs[DG]=output(tokenShape,inputs[G].t.dtype);outputs[DH0]=output(stateShape,0);
 for(auto pair:{std::make_pair(ALOG,DALOG),std::make_pair(BIAS,DBIAS)}) {
  const auto &d=inputs[pair.first];
  if(d.present)outputs[pair.second]=output(std::vector<uint64_t>(d.dims,d.dims+d.t.rank),0);
 }
 Device dev(deviceId);auto *platform=platform_ascendc::PlatformAscendCManager::GetInstance();
 if(!platform||!p.clusters||p.clusters>platform->GetCoreNumAic())throw std::runtime_error("invalid resident cluster count");
 // Allocate API tensors first, then choose workspace against actual remaining HBM.
 for(int i=0;i<INPUT_COUNT;++i)if(inputs[i].present){auto data=read(root/(std::string(inNames[i])+".bin"),inputs[i].bytes);void *ptr=dev.alloc(inputs[i].bytes);dev.put(ptr,data.data(),data.size());inputs[i].t.address=reinterpret_cast<uint64_t>(ptr);p.input[i]=inputs[i].t;}
 for(int i=0;i<OUTPUT_COUNT;++i)if(outputs[i].present){auto &d=outputs[i];void *ptr=dev.alloc(d.bytes);d.t.address=reinterpret_cast<uint64_t>(ptr);p.output[i]=d.t;
  // Sentinel catches unwritten finite-looking output regions in precision tests.
  std::vector<char> sentinel(d.bytes,char(0xff));dev.put(ptr,sentinel.data(),sentinel.size());
  if(i<=DG && p.packed && capacity>tokens){
   const uint64_t valid=times(times(tokens,d.t.strides[0]),d.t.dtype?2:4);
   CK(aclrtMemset(static_cast<char*>(ptr)+valid,d.bytes-valid,0,d.bytes-valid));
  }
 }
 void *metadata=dev.alloc(times(meta.size(),8));dev.put(metadata,meta.data(),times(meta.size(),8));p.metadata=reinterpret_cast<uint64_t>(metadata);
 size_t freeBytes=0,totalBytes=0;CK(aclrtGetMemInfo(ACL_HBM_MEM,&freeBytes,&totalBytes));
 uint64_t bytes=workspace(p,strategy=="seq"?1:0);if(strategy=="auto"&&bytes>freeBytes)bytes=workspace(p,1);
 if(bytes>freeBytes)throw std::runtime_error("workspace exceeds current free HBM");
 if(dump&&bytes>256ull*1024*1024)throw std::runtime_error("diagnostic workspace dump limited to 256 MiB");
 p.workspace=reinterpret_cast<uint64_t>(dev.alloc(bytes));CK(aclrtMemset(reinterpret_cast<void*>(p.workspace),bytes,0,bytes));
 // Runtime dispatch identity: strategy/layout/gates/dtypes/optionals/P.
 // All keys currently share the native FP32 Cube binary; no hidden cast launch.
 uint64_t tilingKey=p.strategy|(uint64_t(p.packed)<<1)|(uint64_t(p.gateMode)<<2)|
  (uint64_t(p.safe!=0)<<4)|(uint64_t(p.input[Q].dtype==1)<<5)|(uint64_t(p.input[B].dtype==1)<<6)|
  (uint64_t(p.input[WG].dtype==1)<<7)|(uint64_t(p.input[A].dtype==1)<<8)|(uint64_t(p.input[AQK].dtype==1)<<9)|
  (uint64_t(inputs[H0].present)<<10)|(uint64_t(inputs[DHT].present)<<11)|(uint64_t(inputs[QRSTD].present)<<12)|
  (uint64_t(inputs[KRSTD].present)<<13)|(uint64_t(inputs[BIAS].present)<<14)|(uint64_t(works==0)<<15)|(uint64_t(p.clusters)<<16);
 // Preserve existing keys while distinguishing new half, gate and parameter variants.
 for(unsigned idx=0;idx<5;++idx){const int ids[]={Q,B,WG,A,AQK};tilingKey|=uint64_t(p.input[ids[idx]].dtype==2)<<(48+idx);}
 tilingKey|=(uint64_t(p.input[G].dtype)<<53)|(uint64_t(p.safe==2)<<55)|(uint64_t(p.gateMode==2&&!inputs[ALOG].present)<<56);
 uint64_t ffts=0;uint32_t fftsLen=0;CK(rtGetC2cCtrlAddr(&ffts,&fftsLen));
 gdn2_a3_launch(&p,dev.stream,ffts);CK(aclrtSynchronizeStream(dev.stream));
 fs::create_directories(out);
 for(int i=0;i<OUTPUT_COUNT;++i)if(outputs[i].present){std::vector<char> b(outputs[i].bytes);dev.get(b.data(),reinterpret_cast<void*>(p.output[i].address),b.size());write(out/(std::string(outNames[i])+".bin"),b);}
 if(dump){std::vector<char>b(bytes);dev.get(b.data(),reinterpret_cast<void*>(p.workspace),bytes);write(out/"workspace.bin",b);}
 std::ofstream info(out/"run.json");info<<"{\n\"schema_version\":1,\"device\":"<<deviceId<<",\"clusters\":"<<p.clusters<<",\"works\":"<<works<<",\"strategy\":\""<<(p.strategy?"SEQ":"PHASE")<<"\",\"tiling_key\":"<<tilingKey<<",\"workspace_bytes\":"<<bytes<<",\"free_hbm_before_workspace\":"<<freeBytes<<",\"total_hbm_runtime\":"<<totalBytes<<",\"offsets_float\":{";
 char const* regionNames[]={"Y","R","S","X","Q0","dR","dSnext","banks","raw"};uint64_t offsets[]={p.y,p.r,p.s,p.x,p.q0,p.dr,p.ds,p.banks,p.raw};
 for(int i=0;i<9;++i)info<<(i?",":"")<<"\""<<regionNames[i]<<"\":"<<offsets[i];info<<"},\"outputs\":{\n";
 for(int i=0;i<OUTPUT_COUNT;++i){auto &d=outputs[i];info<<(i?",\n":"")<<"\""<<outNames[i]<<"\":";if(!d.present){info<<"null";continue;}info<<"{\"dtype\":\""<<(d.t.dtype==2?"float16":d.t.dtype==1?"bfloat16":"float32")<<"\",\"shape\":[";for(uint32_t j=0;j<d.t.rank;++j)info<<(j?",":"")<<d.dims[j];info<<"],\"bytes\":"<<d.bytes<<"}";}
 info<<"\n}}\n";info.close();std::cout<<"PASS launch device="<<deviceId<<" clusters="<<p.clusters<<" works="<<works<<" strategy="<<(p.strategy?"SEQ":"PHASE")<<" until="<<4<<" workspace_bytes="<<bytes<<std::endl;
 return 0;
 }catch(std::exception const&e){std::cerr<<"FAIL "<<e.what()<<std::endl;return 2;}}
