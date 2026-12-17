"""Run the real adapter and record stages and CUDA peaks even on failure."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback

def process_memory():
    if os.name != 'nt': return {}
    import ctypes
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_ = [('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)] + [
            (name,ctypes.c_size_t) for name in ('PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage',
            'QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage',
            'PagefileUsage','PeakPagefileUsage','PrivateUsage')]
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    current = ctypes.windll.kernel32.GetCurrentProcess
    current.restype = wintypes.HANDLE
    read = ctypes.windll.psapi.GetProcessMemoryInfo
    read.argtypes = [wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD]
    if not read(current(),ctypes.byref(counters),counters.cb): return {}
    return {'ram_working_set':counters.WorkingSetSize,'ram_peak_working_set':counters.PeakWorkingSetSize,
            'private_commit':counters.PrivateUsage,'peak_private_commit':counters.PeakPagefileUsage}

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--source', type=Path)
    p.add_argument('--end-frame', type=Path)
    p.add_argument('--reference', type=Path, action='append', default=[])
    p.add_argument('--match-source', action='store_true')
    p.add_argument('--chunk-frames', type=int)
    p.add_argument('--frames', type=int, default=1)
    p.add_argument('--steps', type=int, default=1)
    p.add_argument('--config', type=Path, default=Path(__file__).resolve().parents[1]/'config/desktop.json')
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    import torch
    from core.configuration import EngineConfig, save_json
    from composition import create_registry
    from core.engine import VFXEngine
    torch.set_num_threads(4)
    torch.cuda.reset_peak_memory_stats()
    report = {'started': time.time(), 'status': 'running', 'events': [], 'gpu': torch.cuda.get_device_name(),
        'torch': torch.__version__, 'requested_frames': args.frames, 'match_source':args.match_source,
        'chunk_frames':args.chunk_frames, 'steps': args.steps}
    def record(event):
        if event.get('type')=='resolution':
            report['timeline'] = {key:event[key] for key in ('width','height','frames','fps')}
        free, total = torch.cuda.mem_get_info()
        event = dict(event, elapsed=time.time()-report['started'],
            allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(),
            peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved(),
            cuda_free=free, cuda_total=total, **process_memory())
        report['events'].append(event)
        save_json(args.output_dir/'report.json', report)
        print(json.dumps(event, ensure_ascii=False), flush=True)
    config = EngineConfig.read(args.config)
    backend = config.backends[config.default_backend]
    if args.chunk_frames:
        backend = dict(backend,config=dict(backend['config'],chunk_frames=args.chunk_frames))
    spec = {'backend': config.default_backend, 'prompt': 'A still forest in soft daylight',
        'width': 270, 'height': 480, 'frames': args.frames, 'fps': 16, 'steps': args.steps, 'guidance': 1., 'seed': 42,
        'match_source':args.match_source,
        'options': {'dtype': 'float16'}, 'inputs': {'source': str(args.source) if args.source else None,
            'end_frame':str(args.end_frame) if args.end_frame else None,
            'references':[str(path) for path in args.reference]}}
    try:
        record({'type': 'start'})
        VFXEngine(create_registry()).generate(spec, backend, args.output_dir/'result.mp4', record)
        report['status'] = 'completed'
    except Exception as exc:
        report.update(status='failed', error=str(exc), exception=type(exc).__name__, traceback=traceback.format_exc())
        record({'type': 'error', 'message': str(exc)})
    finally:
        record({'type': 'finished'})
    return 0 if report['status'] == 'completed' else 1

if __name__ == '__main__': sys.exit(main())
