"""Process isolation is an execution policy, independent of the selected model."""
import asyncio
import json
import os
import re
from pathlib import Path
import subprocess
import time
from .configuration import save_json
from .resource_limits import resource_environment


def execution_environment(payload, environment):
    """A GPU assignment belongs to this child, never to the server environment.

    Indices refer to the parent CUDA-visible list when present. Pinning makes
    the selected GPU device 0 inside the child. Model/checkpoint config stays
    unchanged, so scheduling another slot does not change request identity.
    """
    result = dict(environment)
    execution = payload.get('execution', {})
    if not isinstance(execution, dict):
        raise ValueError('Invalid worker execution settings')
    device = execution.get('cuda_device')
    devices = execution.get('cuda_devices')
    if devices is not None:
        if (not isinstance(devices, list) or not devices or
                any(type(item) is not int or item < 0 for item in devices) or
                len(set(devices)) != len(devices) or device != devices[0]):
            raise ValueError('Invalid worker CUDA device group')
    if 'execution' in payload:
        for key in ('VFX_PARALLEL_ATTENTION', 'VFX_ATTENTION_DEVICES', 'VFX_PARALLEL_MIN_TOKENS'):
            result.pop(key, None)
    if device is not None:
        if type(device) is not int or device < 0:
            raise ValueError('Invalid worker CUDA device')
        configured_device = payload.get('backend', {}).get('config', {}).get('cuda_device', 'auto')
        if not (configured_device == 'auto' or (type(configured_device) is int and configured_device == 0)):
            raise ValueError('A pinned worker requires backend cuda_device auto or 0')
        visible = result.get('CUDA_VISIBLE_DEVICES')
        if visible is not None:
            if not isinstance(visible,str):
                raise ValueError('CUDA_VISIBLE_DEVICES must be a string')
            choices = [item.strip() for item in visible.split(',')]
            if (not choices or any(not re.fullmatch(r'(?:\d+|GPU-[A-Za-z0-9-]+|MIG-[A-Za-z0-9/-]+)',item) for item in choices)
                    or len(set(choices)) != len(choices) or device >= len(choices)):
                raise ValueError('Worker device is outside CUDA_VISIBLE_DEVICES')
            selected = devices or [device]
            if any(index >= len(choices) for index in selected):
                raise ValueError('Worker device group is outside CUDA_VISIBLE_DEVICES')
            result['CUDA_VISIBLE_DEVICES'] = ','.join(choices[index] for index in selected)
        else:
            result['CUDA_VISIBLE_DEVICES'] = ','.join(map(str, devices or [device]))
    if devices and len(devices) > 1:
        minimum = execution.get('parallel_min_tokens', 1024)
        if type(minimum) is not int or not 1 <= minimum <= 1000000:
            raise ValueError('Invalid parallel attention threshold')
        result.update(VFX_PARALLEL_ATTENTION='1',
            VFX_ATTENTION_DEVICES=','.join(map(str, range(len(devices)))),
            VFX_PARALLEL_MIN_TOKENS=str(minimum))
    return result


class LocalProcessExecutor:
    def __init__(self, python: Path, worker: Path, environment: dict):
        self.python, self.worker, self.environment = python, worker, environment

    async def run(self, payload: dict, folder: Path, on_event):
        environment = execution_environment(payload, {**os.environ, **self.environment,
            **resource_environment(payload.get('resources')),
            'PYTHONIOENCODING': 'utf-8', 'PYTHONUNBUFFERED': '1'})
        save_json(folder / 'request.json', payload)
        process = None
        backend_error = None
        try:
            with (folder / 'engine.log').open('ab') as log:
                log.write(f'\n--- Attempt {time.time():.3f}; resume={bool(payload.get("resume"))} ---\n'.encode())
                log.flush()
                process = await asyncio.create_subprocess_exec(str(self.python), str(self.worker),
                    '--request', str(folder / 'request.json'), stdout=asyncio.subprocess.PIPE, stderr=log,
                    limit=2*1024*1024,
                    env=environment,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
                if 'execution' in payload:
                    on_event({'type':'worker_process', 'pid':process.pid})
                while line := await process.stdout.readline():
                    try:
                        event = json.loads(line)
                    except (ValueError, UnicodeError):
                        log.write(line)
                        continue
                    if isinstance(event, dict):
                        if event.get('type') == 'error': backend_error = str(event.get('message', 'Worker error'))
                        on_event(event)
                code = await process.wait()
            if code:
                # Read only the tail, even if a dependency produces a huge log.
                with (folder / 'engine.log').open('rb') as log:
                    log.seek(max(0, log.seek(0, 2) - 5000))
                    detail = log.read().decode('utf-8', errors='replace')
                raise RuntimeError(backend_error or detail or f'Worker exited with code {code}')
            result = folder / 'result.mp4'
            if not result.is_file() or result.stat().st_size == 0:
                raise RuntimeError('Worker exited without a video result')
        finally:
            if process is not None and process.returncode is None:
                try: process.terminate()
                except ProcessLookupError: pass
                try: await asyncio.wait_for(process.wait(), timeout=10)
                except asyncio.TimeoutError:
                    process.kill()
                    await process.wait()
            (folder / 'result.partial.mp4').unlink(missing_ok=True)
