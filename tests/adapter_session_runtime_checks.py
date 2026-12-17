"""Explicit native CPU reset check with tiny random models, no checkpoint downloads.

Run with the optional inference Python. This verifies job isolation/numerics,
not the production 14B model, GPU throughput or VFX quality.
"""
from pathlib import Path
import json
import sys

import torch
from PIL import Image
from diffusers import UniPCMultistepScheduler

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from conditioning_runtime_checks import make_pipeline
from models.vace_skyreels.adapter import LocalModelFiles, VaceSkyreelsAdapter
from models.vace_skyreels.conditioning_cache import ConditioningCache


def main():
    torch.set_num_threads(2)
    pipeline = make_pipeline()
    pipeline.set_progress_bar_config(disable=True)
    pipeline.scheduler = UniPCMultistepScheduler(prediction_type='flow_prediction',
        use_flow_sigmas=True,flow_shift=3.0)
    args = dict(prompt='blue video',video=[Image.new('RGB',(32,32),(40,90,140))]*5,
        mask=[Image.new('RGB',(32,32),(255,255,255))]*5,
        reference_images=[Image.new('RGB',(16,32),(80,190,30))],height=32,width=32,
        num_frames=5,num_inference_steps=2,guidance_scale=1.0,max_sequence_length=16,
        output_type='pt')
    def run(**changes):
        return pipeline(**dict(args,**changes),generator=torch.Generator('cpu').manual_seed(99)).frames
    with torch.inference_mode():
        baseline = run()
        cache = ConditioningCache(pipeline,'TEST-only-tiny-random-model').install()
        model = pipeline.transformer
        parameter = next(model.parameters())
        address = parameter.data_ptr()
        run(prompt='red video',video=[Image.new('RGB',(32,32),(150,30,90))]*5)
        assert cache.store.entries and cache._prepared is not None
        assert pipeline.scheduler.last_sample is not None
        adapter = VaceSkyreelsAdapter(LocalModelFiles(Path('NOT-WEIGHTS'),Path('NOT-COMPONENTS')))
        adapter._pipeline,adapter._conditioning_cache = pipeline,cache
        adapter._workload = adapter._checkpoint_context = object()
        restored_wrappers = len(cache._restores)
        adapter.reset_request_state()
        assert pipeline.transformer is model and parameter.data_ptr() == address
        assert not cache.store.entries and cache._prepared is None and cache._last_inputs is None
        assert pipeline.scheduler.last_sample is None
        assert adapter._workload is None and adapter._checkpoint_context is None
        assert len(cache._restores) == restored_wrappers
        actual = run()
        assert torch.equal(actual,baseline),f'Unexpected reset numeric difference {(actual-baseline).abs().max().item()}'
        cache.close()
    print(json.dumps({'status':'passed','scope':'Native tiny random Diffusers CPU models; no 14B/GPU benchmark',
        'checks':{'model_parameter_storage_retained':True,'user_conditioning_cleared':True,
            'unipc_history_cleared':True,'conditioning_wrappers_retained':True,
            'different_prior_job_does_not_change_next_output_bitexact':True},
        'torch':str(torch.__version__),'frames':5,'steps':2,'size':[32,32]}))


if __name__ == '__main__':
    main()
