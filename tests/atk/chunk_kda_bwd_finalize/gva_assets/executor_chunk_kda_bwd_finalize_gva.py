"""GVA ATK executor: frozen inputs and public Stable-ABI DUT only."""
import json
import os
from pathlib import Path
import torch
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from reference import build_inputs, reference


def capture(outputs, data, spec, role):
    directory=os.environ.get('GVA_CAPTURE')
    if directory:
        path=Path(directory)
        path.mkdir(parents=True,exist_ok=True)
        torch.save(dict(outputs=tuple(x.detach().cpu() for x in outputs),data=data,spec=spec),
            path/f"case_{spec['case_id']}_{role}.pt")
    return outputs


def device_inputs(data, spec, device):
    result = {}
    for name, tensor in data.items():
        if name not in ('a_log', 'dt_bias'):
            if spec['lengths'] is not None and spec['rank'] == 4:
                tensor = tensor.unsqueeze(0)
            elif spec['lengths'] is None and spec['rank'] == 3:
                tensor = tensor.squeeze(0)
        result[name] = tensor.contiguous().to(device)
    result['d_aqk'] = result.pop('dAqk')
    return result


@register('executor_chunk_kda_bwd_finalize_gva')
class FunctionApi(BaseApi):
    def __call__(self, input_data, with_output=False):
        torch.set_num_threads(1)
        spec = input_data.kwargs.get('case_spec')
        if spec is None:
            # ATK excludes non_param attrs from runtime kwargs.
            config = self.task_result.case_config
            name = config.get('name') if isinstance(config, dict) else config.name
            root = Path(__file__).resolve().parent
            matches = []
            for filename in ('atk_finalize_equal_head_control.json',
                             'atk_finalize_gva_smoke.json',
                             'atk_chunk_kda_bwd_finalize_gva.json',
                             'atk_chunk_kda_bwd_finalize_gva_perf.json',
                             'atk_chunk_kda_bwd_finalize_gva_mss.json',
                             'atk_finalize_gva_negative.json',
                             'atk_finalize_gva_extra.json'):
                path = root / filename
                if path.exists():
                    matches.extend(row for row in json.loads(path.read_text()) if row['name'] == name)
            if not matches:
                raise ValueError(f'No frozen spec found for {name}')
            spec = next(item['range_values'] for item in matches[0]['inputs'] if item['name'] == 'case_spec')
        if isinstance(spec, str):
            spec = json.loads(spec)
        seed = spec['seed'] + 10000 * int(os.environ.get('KDA_SEED_ROUND', '0'))
        cache_key=(json.dumps(spec,sort_keys=True),seed,str(input_data.kwargs['marker'].device))
        cached=getattr(self,'_gva_input_cache',None)
        if cached is not None and cached[0]==cache_key:
            _,data,cu,chunks,tensors=cached
        else:
            data,cu,chunks=build_inputs(spec,seed)
            tensors=None
        if self.device == 'cpu':
            high=bool(self.task_result.is_benchmark_task)
            return capture(reference(data, spec, chunks, high),data,spec,'golden' if high else 'benchmark')
        if self.device != 'npu':
            raise RuntimeError(f'Unsupported backend {self.device}')
        from fla_npu.ops.ascendc import npu_chunk_kda_bwd_finalize
        if tensors is None:
            tensors=device_inputs(data,spec,input_data.kwargs['marker'].device)
            self._gva_input_cache=(cache_key,data,cu,chunks,tensors)
        negative=spec.get('negative')
        if negative=='qk_mismatch':
            tensors['k']=tensors['k'].narrow(-3,0,1).contiguous()
        elif negative=='v_rank':
            tensors['v']=tensors['v'].unsqueeze(0)
        elif negative=='single_rstd':
            tensors.pop('k_rstd',None)
        def invoke():
            return npu_chunk_kda_bwd_finalize(
            **tensors, scale=spec['scale'], lower_bound=spec['lower_bound'],
            output_layout=spec['output_layout'],
            cu_seqlens=cu or None,
            chunk_indices=[x for chunk in chunks for x in chunk[:2]] if cu else None,
            use_beta_sigmoid_in_kernel=bool(spec['beta_mode']),
            allow_neg_eigval=spec['beta_mode'] == 2,
            )
        if negative:
            try:
                outputs=invoke()
                torch.npu.synchronize()
            except (RuntimeError,ValueError) as error:
                message=str(error)
                expected = {
                    'ratio17': 'GVA_RATIO_OUT_OF_RANGE',
                    'not_divisible': 'GVA_HEAD_NOT_DIVISIBLE',
                    'qk_mismatch': 'GVA_QK_HEAD_MISMATCH',
                    'single_rstd': 'q_rstd and k_rstd must appear together',
                    'v_rank': 'dense/varlen rank does not match KernelC contract',
                }[negative]
                if expected not in message:
                    raise AssertionError(f'{negative}: expected {expected}, actual={message}') from error
                print(f'EXPECTED_HOST_REJECTION {negative}: {message}',flush=True)
                return (torch.ones(1,device=input_data.kwargs['marker'].device),)
            raise AssertionError(f'Invalid GVA input was accepted: {negative}')
        if os.environ.get('GVA_PROFILE'):
            for _ in range(5):
                output=invoke()
                torch.npu.synchronize()
                del output
            for iteration in range(20):
                output=invoke()
                torch.npu.synchronize()
                if iteration != 19: del output
            print(f'GVA_PROFILE case={spec["case_id"]} warmup=5 samples=20 key=103',flush=True)
            return output
        if not os.environ.get('GVA_MEASURE_MEMORY'):
            return capture(invoke(),data,spec,'actual')
        import gc
        torch.npu.synchronize()
        warm = invoke()
        torch.npu.synchronize()
        del warm
        gc.collect()
        torch.npu.reset_peak_memory_stats()
        before = torch.npu.memory_allocated()
        reserved_before = torch.npu.memory_reserved()
        outputs = invoke()
        torch.npu.synchronize()
        output_bytes = sum(x.numel()*x.element_size() for x in outputs)
        peak = torch.npu.max_memory_allocated()
        stats = dict(case_id=spec['case_id'],name=name if 'name' in locals() else None,
            input_baseline_bytes=before, output_bytes=output_bytes,
            peak_allocated_bytes=peak, transient_bytes=max(0,peak-before-output_bytes),
            reserved_before_bytes=reserved_before,peak_reserved_bytes=torch.npu.max_memory_reserved(),
            budget_bytes=200000000)
        with open(os.environ['GVA_MEASURE_MEMORY'],'a') as f:
            f.write(json.dumps(stats)+'\n')
        if stats['transient_bytes']>200000000:
            raise RuntimeError(f'GVA extra-memory budget exceeded: {stats}')
        return outputs
