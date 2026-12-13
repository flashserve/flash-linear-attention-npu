"""CPU checks for the additive public API and the full BF16 weight layout."""
import ast
import importlib.util
import pathlib
import os
import unittest
import numpy as np
import torch

REPOSITORY=pathlib.Path(os.environ.get("FLA_TEST_REPO", pathlib.Path(__file__).resolve().parents[2]))
ROOT=REPOSITORY/"torch_custom/fla_npu"
spec=importlib.util.spec_from_file_location("glm_prepared",ROOT/"fla_npu/ops/ascendc/glm_prepared.py")
helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
SHAPES=((24896,4096),(4096,8192))

class PreparedPublicTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
    def meta_weights(self,**kwargs):
        return [torch.empty(s,dtype=torch.bfloat16,device="meta",**kwargs) for s in SHAPES]
    def test_full_bitwise_layout_and_independent_storage(self):
        rng=np.random.default_rng(981)
        raw=[rng.integers(0,65536,size=s,dtype=np.uint16) for s in SHAPES]
        weights=[torch.from_numpy(a).view(torch.bfloat16) for a in raw]
        packed=helper.prepare_glm_kda_weights(*weights)
        for source,bits,value,shape in zip(weights,raw,packed,SHAPES):
            n,k=shape
            self.assertEqual(tuple(value.shape),(k//16,n//16,16,16))
            self.assertEqual(tuple(value.stride()),(n*16,256,16,1))
            self.assertTrue(value.is_contiguous())
            self.assertNotEqual(value.data_ptr(),source.data_ptr())
            restored=value.permute(1,2,0,3).reshape(n,k).view(torch.uint16)
            self.assertTrue(torch.equal(restored,torch.from_numpy(bits)))
            self.assertTrue(torch.equal(source.view(torch.uint16),torch.from_numpy(bits)))
            for row,col in [(0,0),(15,15),(16,16),(n-1,k-1),(n//2,k//2)]:
                self.assertEqual(int(value.view(torch.uint16)[col//16,row//16,row%16,col%16]),int(bits[row,col]))
    def test_dtype_shape_type_and_grad_rejection(self):
        wi,wo=self.meta_weights()
        with self.assertRaises(TypeError):helper.prepare_glm_kda_weights(None,wo)
        with self.assertRaises(TypeError):helper.prepare_glm_kda_weights(wi.float(),wo)
        with self.assertRaises(ValueError):helper.prepare_glm_kda_weights(wi[:1],wo)
        with self.assertRaises(ValueError):helper.prepare_glm_kda_weights(*self.meta_weights(requires_grad=True))
    def test_noncontiguous_rejection(self):
        _,wo=self.meta_weights()
        wi=torch.empty((24896,8192),dtype=torch.bfloat16,device="meta")[:,::2]
        self.assertEqual(tuple(wi.shape),SHAPES[0])
        with self.assertRaises(ValueError):helper.prepare_glm_kda_weights(wi,wo)
    def test_device_rejection(self):
        wi,_=self.meta_weights()
        wo=torch.empty(SHAPES[1],dtype=torch.bfloat16)
        with self.assertRaises(ValueError):helper.prepare_glm_kda_weights(wi,wo)
    def test_wrapper_preserves_arguments_and_explicit_symbol(self):
        text=(ROOT/"fla_npu/ops/ascendc/_stable.py").read_text(encoding="utf-8")
        tree=ast.parse(text)
        fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="npu_glm_kda_recover_ssm_prepared")
        seen=[]
        context={"_op":lambda name: lambda *args:seen.append((name,args)) or args[-2],"_current_stream_ptr":lambda:123}
        exec(compile(ast.Module(body=[fn],type_ignores=[]),"<wrapper>","exec"),context)
        arguments=[object() for _ in range(15)]
        output=object();decay=object();keys=object();count=object()
        result=context[fn.name](*arguments,conv_num_accepted=count,lower_bound=-5.,norm_eps=1e-6,
                              out=output,decay_cache=decay,normalized_key_cache=keys)
        self.assertIs(result,output)
        self.assertEqual(seen[0][0],fn.name)
        self.assertEqual(seen[0][1],tuple(arguments)+(count,None,None,-5.,1e-6,decay,keys,False,output,123))
    def test_original_api_dependency_is_separate(self):
        original=(ROOT/"csrc/src/stable_glm_kda_recover_ssm.cpp")
        if original.exists():
            self.assertNotIn("PreparedV2",original.read_text(encoding="utf-8"))
        prepared=(ROOT/"csrc/src/stable_glm_kda_recover_ssm_prepared.cpp").read_text(encoding="utf-8")
        self.assertIn('FLA_STABLE_EXEC("aclnnGlmKdaRecoverSsmPreparedV2"',prepared)
        self.assertNotIn('"aclnnGlmKdaRecoverSsmV2"',prepared)

    def test_public_header_contract_preserves_v2_and_original(self):
        spec=importlib.util.spec_from_file_location('standalone_op_abi',ROOT/'fla_npu/_op_abi.py')
        abi=importlib.util.module_from_spec(spec);spec.loader.exec_module(abi)
        include=REPOSITORY/'fla/ops/ascendc/kda/glm_kda_recover_ssm/op_host/op_api'
        signatures=abi.public_prototypes(include)
        original='aclnnGlmKdaRecoverSsm'
        v2=original+'V2';prepared=original+'PreparedV2'
        self.assertEqual(signatures[prepared+'GetWorkspaceSize'],signatures[v2+'GetWorkspaceSize'])
        self.assertEqual(signatures[prepared],signatures[v2])
        self.assertEqual(signatures[v2],signatures[original])
        old=signatures[original+'GetWorkspaceSize'];new=signatures[v2+'GetWorkspaceSize']
        self.assertEqual(old, new[:20]+new[23:])
        self.assertEqual(new[20:23],('tensor','tensor','bool'))
    def test_each_weight_is_checked_before_packing(self):
        wi,wo=self.meta_weights()
        bad=[(wi,wo.float(),TypeError),(wi,wo[:1],ValueError),
             (wi,torch.empty((4096,16384),device='meta',dtype=torch.bfloat16)[:,::2],ValueError)]
        for left,right,error in bad:
            with self.subTest(dtype=right.dtype,shape=right.shape),self.assertRaises(error):
                helper.prepare_glm_kda_weights(left,right)
    def test_native_rank_four_weights_use_explicit_nd_descriptors(self):
        # Prepared storage is already explicitly packed. Rank-based fallback
        # selects NCHW for rank four, so both weights must override it to ND.
        source=(ROOT/'csrc/src/stable_glm_kda_recover_ssm_prepared.cpp').read_text(encoding='utf-8')
        call=source[source.index('    FLA_STABLE_EXEC('):source.index('    return out;')]
        self.assertIn('nd_tensor(in_weight)',call)
        self.assertIn('nd_tensor(out_weight)',call)
        self.assertNotIn(', tensor(in_weight)',call)
        self.assertNotIn(', tensor(out_weight)',call)
        descriptor=(ROOT/'csrc/include/stable/acl_meta.h').read_text(encoding='utf-8')
        import re
        self.assertRegex(descriptor,r'case 4:\s*return kAclFormatNchw;')
        helper=(ROOT/'csrc/include/stable/exec.h').read_text(encoding='utf-8')
        match=re.search(r'inline TensorArg nd_tensor\(const torch::stable::Tensor& value\)\s*\{(.*?)\}',helper,re.S)
        self.assertIsNotNone(match)
        self.assertIn('kAclFormatNd',match.group(1))
        self.assertIn('/*logical_storage=*/true',match.group(1))

if __name__=="__main__":unittest.main()
