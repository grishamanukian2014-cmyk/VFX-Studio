"""Real CLI entry point. No downloads or automatic package installation."""
import argparse
import secrets
import threading
from pathlib import Path
from composition import create_registry
from core.configuration import EngineConfig
from core.engine import VFXEngine
from core.resource_policy import ResourcePolicy
from core.resource_limits import ResourceLimiter, configure_native_threads
from core.turbo import TurboGovernor


def main():
    p = argparse.ArgumentParser(description='VFX Studio AI: standalone local inference')
    p.add_argument('--config', type=Path, default=Path(__file__).resolve().parents[1]/'config/desktop.json')
    p.add_argument('--backend')
    p.add_argument('--prompt', required=True)
    p.add_argument('--negative-prompt', default='')
    p.add_argument('--source', type=Path)
    p.add_argument('--mask', type=Path)
    p.add_argument('--black-generates', action='store_true')
    p.add_argument('--control', type=Path)
    p.add_argument('--control-type', default='depth')
    p.add_argument('--reference', type=Path, action='append', default=[])
    p.add_argument('--end-frame', type=Path)
    p.add_argument('--match-source', action=argparse.BooleanOptionalAction, default=True,
                   help='Use source/control video frame count and FPS (default)')
    p.add_argument('--width', type=int, default=832)
    p.add_argument('--height', type=int, default=480)
    p.add_argument('--frames', type=int, default=81)
    p.add_argument('--fps', type=float, default=16)
    p.add_argument('--steps', type=int, default=50)
    p.add_argument('--guidance', type=float, default=5)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--dtype', choices=['float16','bfloat16','float32'], default='bfloat16')
    p.add_argument('--cpu-offload', action=argparse.BooleanOptionalAction, default=None,
                   help='GPU to CPU model offloading; disabling it requires substantially more VRAM')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--ram-limit-gb', type=float, help='Resident RAM limit; 0 disables it')
    p.add_argument('--cpu-percent', type=int, help='Maximum CPU percentage (1..100)')
    p.add_argument('--cpu-threads', type=int, help='Numerical CPU threads; 0 uses all available cores')
    p.add_argument('--turbo', dest='turbo_enabled', action=argparse.BooleanOptionalAction,
                   default=None, help='Adapt worker CPU and resident RAM budgets to system pressure (Windows)')
    p.add_argument('--turbo-reserve-gb', type=float, help='RAM and commit headroom in GiB (at least 0.5)')
    p.add_argument('--turbo-cpu-target', type=int, help='Target ceiling for total machine CPU (10..99)')
    a = p.parse_args()
    config = EngineConfig.read(a.config)
    ident = a.backend or config.default_backend
    if ident not in config.backends: p.error('Backend is not configured')
    spec = {key: getattr(a, key) for key in ('prompt', 'negative_prompt', 'width', 'height', 'frames', 'fps', 'steps', 'guidance', 'seed', 'black_generates')}
    spec.update(backend=ident, options={'dtype': a.dtype}, match_source=a.match_source, inputs={
        'source': str(a.source) if a.source else None, 'mask': str(a.mask) if a.mask else None,
        'references': [str(p) for p in a.reference],
        'end_frame': str(a.end_frame) if a.end_frame else None,
        'controls': {a.control_type: str(a.control)} if a.control else {}})
    if a.cpu_offload is not None:
        spec['options']['cpu_offload'] = a.cpu_offload
    if spec['seed'] == -1: spec['seed'] = secrets.randbelow(2**53)
    for key, value in config.environment.items():
        import os
        os.environ[key] = value
    resources = ResourcePolicy(config.data_dir, config.resources).get()
    for key in resources:
        if getattr(a, key) is not None:
            resources[key] = getattr(a, key)
    output_lock = threading.Lock()
    def emit(event):
        with output_lock:
            print(event, flush=True)
    with ResourceLimiter(resources) as limits:
        configure_native_threads(resources)
        emit({'type': 'resources', 'effective': limits.policy(), 'usage': limits.snapshot()})
        with TurboGovernor(limits, emit) as turbo:
            turbo.boundary()
            def inference_event(event):
                emit(event)
                if event.get('type') in ('progress', 'checkpoint'):
                    turbo.boundary()
            try:
                VFXEngine(create_registry()).generate(spec, config.backends[ident], a.output, inference_event)
            finally:
                if not limits.settings.turbo_enabled:
                    emit({'type': 'resources', 'effective': limits.policy(), 'usage': limits.snapshot()})
    print(a.output.resolve())


if __name__ == '__main__':
    main()
