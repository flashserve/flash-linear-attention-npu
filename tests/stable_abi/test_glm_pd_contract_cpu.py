"""Run the real public wrapper's descriptor checks without torch or an NPU.

Tensor stubs contain metadata only; these tests do not claim device precision.
"""
import ast
import math
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
DEVICE=SimpleNamespace(type='npu',index=0)

class Tensor:
    def __init__(self,shape,dtype='bf16',strides=None):
        self.shape=tuple(shape)
        self.dtype=dtype
        self.device=DEVICE
        self.ndim=len(shape)
        self.strides=tuple(math.prod(shape[i+1:]) for i in range(len(shape))) if strides is None else tuple(strides)
    def size(self,axis): return self.shape[axis]
    def numel(self): return math.prod(self.shape)
    def stride(self,axis=None): return self.strides if axis is None else self.strides[axis]
    def is_contiguous(self): return True
    def element_size(self): return 4 if self.dtype in ('fp32','i32') else 2
    def as_strided(self,shape,strides): return Tensor(shape,self.dtype,strides)
    def squeeze(self,axis):
        assert self.shape[axis]==1
        return Tensor(self.shape[:axis]+self.shape[axis+1:],self.dtype)
    def float(self): return Tensor(self.shape,'fp32')
    def contiguous(self): return self

def inputs(batch,heads=96,capacity=None,dtype='fp32'):
    c=6*batch if capacity is None else capacity
    p,r=2,max(1,batch)
    return [Tensor((c,3*heads*128)),Tensor((1,c,heads,128)),Tensor((1,c,heads)),
            Tensor((c,heads,128)),Tensor((4,3*heads*128)),Tensor((p,8,3*heads*128)),
            Tensor((heads,),'fp32'),Tensor((heads*128,),'fp32'),Tensor((128,),'fp32'),
            Tensor((p,heads,128,128),dtype),Tensor((batch+1,),'i32'),Tensor((batch,),'i32'),
            Tensor((batch,),'i32'),Tensor((r,heads,6,128),'fp32'),Tensor((r,heads,6,256)),
            Tensor((r,heads,6,128)),Tensor((r,heads,6,128))]

class GlmPdContractTests(unittest.TestCase):
    def setUp(self):
        source=ROOT/'torch_custom/fla_npu/fla_npu/ops/ascendc/_stable.py'
        tree=ast.parse(source.read_text(encoding='utf-8'))
        function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='npu_glm_kda_pd_verify')
        self.calls=[]
        def dispatch(name):
            self.assertEqual(name,'npu_glm_kda_pd_verify')
            def call(*args):
                self.calls.append(args)
                return Tensor(args[3].shape)
            return call
        namespace={'_op':dispatch,'_current_stream_ptr':lambda:123}
        exec(compile(ast.Module([function],type_ignores=[]),str(source),'exec'),namespace)
        self.operator=namespace[function.name]
        torch=ModuleType('torch')
        torch.bfloat16,torch.float32,torch.int32='bf16','fp32','i32'
        torch.zeros_like=lambda value:Tensor(value.shape,value.dtype)
        self.modules=patch.dict(sys.modules,{'torch':torch})
        self.modules.start()
        self.addCleanup(self.modules.stop)

    def test_all_batches_and_both_checkpoints_reach_backend(self):
        for batch in range(1,17):
            for dtype in ('fp32','bf16'):
                with self.subTest(batch=batch,dtype=dtype):
                    out=self.operator(*inputs(batch,dtype=dtype))
                    self.assertEqual(out.shape,(6*batch,96,128))
                    args=self.calls[-1]
                    self.assertEqual(len(args),25)
                    self.assertEqual(args[11].shape,(batch,))
                    self.assertEqual(args[9].dtype,dtype)
        self.assertEqual(len(self.calls),32)

    def test_out_of_range_batches_rejected_before_empty_fast_path(self):
        for batch in (0,17,33):
            for capacity in (0,max(1,batch)):
                with self.subTest(batch=batch,capacity=capacity):
                    with self.assertRaisesRegex(ValueError,r'batch in \[1, 16\]'):
                        self.operator(*inputs(batch,capacity=capacity))
        self.assertEqual(self.calls,[])

    def test_h64_and_h128_rejected(self):
        for heads in (64,128):
            with self.subTest(heads=heads):
                with self.assertRaisesRegex(ValueError,r'qkv \[C,36864\]'):
                    self.operator(*inputs(1,heads=heads))
        self.assertEqual(self.calls,[])

    def test_empty_capacity_with_valid_batch_preserves_output_shape(self):
        for batch in (1,12,16):
            out=self.operator(*inputs(batch,capacity=0))
            self.assertEqual(out.shape,(0,96,128))
        self.assertEqual(self.calls,[])

    def test_h96_qkv_does_not_allow_h64_state(self):
        args=inputs(1)
        args[9]=Tensor((2,64,128,128),'fp32')
        with self.assertRaises(ValueError): self.operator(*args)
        self.assertEqual(self.calls,[])

if __name__=='__main__': unittest.main()
