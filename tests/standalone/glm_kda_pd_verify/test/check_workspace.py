"""Query and execute the public ACLNN ABI with independently lowered tensor views."""
import ctypes as c
import json
from pathlib import Path
import site
import torch
import torch_npu
from cases import make_case
from compare import check
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'reference'))
from reference import reference

def run(dtype,batch,capacity,*,reject=False,h64=False):
    import fla_npu.ops.ascendc
    libraries=list(Path(site.getsitepackages()[0]).glob('fla_npu/opp/wheel_layers/*/fla_npu/opp/vendors/*/op_api/lib/libcust_opapi.so'))
    assert len(libraries)==1,libraries
    library=c.CDLL(str(libraries[0]),mode=c.RTLD_GLOBAL)
    meta=c.CDLL('libnnopbase.so')
    meta.aclCreateTensor.argtypes=[c.POINTER(c.c_int64),c.c_uint64,c.c_int,c.POINTER(c.c_int64),c.c_int64,c.c_int,c.POINTER(c.c_int64),c.c_uint64,c.c_void_p]
    meta.aclCreateTensor.restype=c.c_void_p
    meta.aclDestroyTensor.argtypes=[c.c_void_p]
    query=library.aclnnGlmKdaPdVerifyGetWorkspaceSize
    query.argtypes=[c.c_void_p]*17+[c.c_int64]*5+[c.c_double]*2+[c.c_void_p,c.POINTER(c.c_uint64),c.POINTER(c.c_void_p)]
    query.restype=c.c_int
    launch=library.aclnnGlmKdaPdVerify
    launch.argtypes=[c.c_void_p,c.c_uint64,c.c_void_p,c.c_void_p]
    launch.restype=c.c_int
    lengths=(0,)*batch if capacity==0 else (min(6,capacity//max(batch,1)),)*batch
    origin=make_case(lengths,capacity=capacity,state_dtype=dtype,padded=True)
    expected,actual=origin.clone(),origin.clone('npu:0')
    want=reference(*expected.arguments(),**expected.attributes)
    values=actual.arguments()
    history,state=values[5],values[9]
    p=state.shape[0]
    hp,hr,_=history.stride()
    sp,sh,_,_=state.stride()
    values[1]=values[1].squeeze(0)
    values[2]=values[2].squeeze(0)
    values[5]=history.as_strided(((p-1)*hp+7*hr+36864,),(1,))
    values[9]=state.as_strided(((p-1)*sp+95*sh+16384,),(1,))
    values[8]=values[8].float().contiguous()
    values[11]=values[11].contiguous()
    if h64:
        values[0]=values[0][:,:24576].contiguous()
    out=torch.empty_like(values[3])
    handles=[]
    for tensor in values+[out]:
        dims=(c.c_int64*tensor.ndim)(*tensor.shape)
        strides=(c.c_int64*tensor.ndim)(*tensor.stride())
        handle=meta.aclCreateTensor(dims,tensor.ndim,{torch.float32:0,torch.int32:3,torch.bfloat16:27}[tensor.dtype],strides,0,2,dims,tensor.ndim,c.c_void_p(tensor.data_ptr()))
        assert handle
        handles.append(handle)
    workspace,executor=c.c_uint64(),c.c_void_p()
    status=query(*handles[:17],p,hp,hr,sp,sh,-5.,1e-6,handles[17],c.byref(workspace),c.byref(executor))
    if reject:
        assert status!=0,(batch,capacity,h64,status)
        assert not executor.value
        for handle in handles: assert meta.aclDestroyTensor(handle)==0
        return dict(dtype=str(dtype),batch=batch,capacity=capacity,h64=h64,rejected=True,status=status,passed=True)
    assert status==0,status
    work=batch*48
    rounds=(work+31)//32
    blocks=(work+rounds-1)//rounds
    user=blocks*2*17408 if capacity else 0
    assert workspace.value>=user,(workspace.value,user)
    memory=torch.empty(workspace.value,dtype=torch.uint8,device='npu:0')
    status=launch(memory.data_ptr(),workspace.value,executor,torch.npu.current_stream().npu_stream)
    assert status==0,status
    torch.npu.synchronize()
    measurements=check(origin,actual,out,expected,want)
    for handle in handles: assert meta.aclDestroyTensor(handle)==0
    return dict(dtype=str(dtype),batch=batch,capacity=capacity,aclnn_total_workspace_B=workspace.value,
                user_workspace_B=user,system_workspace_B=workspace.value-user,measurements=measurements,passed=True)

if __name__=='__main__':
    torch.npu.set_device(0)
    results=[]
    for dtype in (torch.float32,torch.bfloat16):
        for batch,capacity in ((1,6),(12,72),(16,96),(1,0),(16,0)):
            item=run(dtype,batch,capacity)
            results.append(item)
            print(json.dumps({k:v for k,v in item.items() if k!='measurements'}),flush=True)
        for batch,capacity,h64 in ((0,0,False),(0,5,False),(17,17,False),(1,6,True)):
            item=run(dtype,batch,capacity,reject=True,h64=h64)
            results.append(item)
            print(json.dumps(item),flush=True)
    (ROOT/'test/evidence/native-workspace.json').write_text(json.dumps(results,indent=2)+'\n')
