#include <acl/acl.h>
#include "gdn2_kernel.h"
#include "catlass/detail/kernel_adapter.hpp"

extern "C" void gdn2_a3_launch(Gdn2::Params const *p,aclrtStream stream,uint64_t ffts){
 if(p->paddedDim==64)Catlass::KernelAdapter<Gdn2::Kernel<64>><<<p->clusters,nullptr,stream>>>(*p,ffts);
 else if(p->paddedDim==128)Catlass::KernelAdapter<Gdn2::Kernel<128>><<<p->clusters,nullptr,stream>>>(*p,ffts);
 else Catlass::KernelAdapter<Gdn2::Kernel<256>><<<p->clusters,nullptr,stream>>>(*p,ffts);
}
