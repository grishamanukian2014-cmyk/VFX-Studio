"""Internal JSON worker protocol. Only invoked with a trusted engine-generated file."""
import argparse
from contextlib import contextmanager, redirect_stdout
import json
from pathlib import Path
import sys
import threading
import os
import re
import traceback
from core.resource_limits import ResourceLimiter, configure_native_threads, system_resources
from core.turbo import TurboGovernor
from core.benchmark import BenchmarkRecorder


def run_request(payload, send, *, adapter_session=None):
    if payload.get('version') != 1: raise ValueError('Unsupported worker protocol')
    benchmark = None
    def emit(event):
        if benchmark is not None and event.get('type') == 'resources': benchmark.observe_event(event)
        send(event)
    with redirect_stdout(sys.stderr):
        try:
            with ResourceLimiter(payload.get('resources')) as limits:
                os.environ['VFX_RAM_LIMIT_BYTES'] = str(round(limits.settings.ram_limit_gb*1024**3))
                os.environ.setdefault('VFX_CACHE_DIR', str(Path(payload['output']).parent.parent.parent / 'cache'))
                configure_native_threads(payload.get('resources'))
                from core.generation_checkpoint import _fingerprints
                benchmark = BenchmarkRecorder({'spec': payload['spec'], 'backend': payload['backend'],
                    'fingerprints':_fingerprints(payload['spec'], payload['backend']),
                    'resume': payload.get('resume', False)})
                benchmark.annotate('resource_policy', limits.policy())
                benchmark.annotate('hardware', system_resources())
                emit({'type': 'resources', 'effective': limits.policy(), 'usage': limits.snapshot()})
                outcome = 'failed'
                try:
                    with TurboGovernor(limits, emit) as turbo:
                        turbo.boundary()
                        # Apply process/thread policy before importing inference components.
                        from composition import create_registry
                        from core.engine import VFXEngine
                        def inference_event(event):
                            if event.get('type') == 'benchmark':
                                benchmark.annotate('last_native_runtime', event['report'].get('runtime'))
                            emit(event)
                            if event.get('type') in ('progress', 'checkpoint'):
                                turbo.boundary()
                        def resource_snapshot():
                            snapshot = system_resources()
                            policy = limits.policy()
                            import psutil
                            ceiling = policy.get('current_resident_ceiling_gb') or limits.settings.ram_limit_gb
                            snapshot.update(resident_limit_bytes=round(ceiling*1024**3),
                                resident_bytes=psutil.Process().memory_info().rss,
                                reserve_bytes=round(limits.settings.turbo_reserve_gb*1024**3))
                            return snapshot
                        options = {'adapter_session': adapter_session} if adapter_session is not None else {}
                        VFXEngine(create_registry(),resource_snapshot=resource_snapshot,**options).generate(
                            payload['spec'], payload['backend'], Path(payload['output']),
                            inference_event, resume=payload.get('resume', False))
                    outcome = 'completed'
                finally:
                    # Include shutdown/export peaks and the final worker sample.
                    emit({'type':'resources','effective':limits.policy(),'usage':limits.snapshot()})
                    emit({'type':'benchmark_summary','report':benchmark.finish(outcome)})
        except Exception as exc:
            emit({'type': 'error', 'message': str(exc)})
            raise


@contextmanager
def _request_stderr(folder):
    """Capture both Python and native fd2 diagnostics in this job's log.

    Persistent stderr outside a request remains in the executor's worker log.
    Restoring fd2 before acknowledging completion prevents the next request
    from inheriting a previous job's destination.
    """
    sys.stderr.flush()
    original = os.dup(2)
    try:
        with (folder / 'engine.log').open('ab', buffering=0) as log:
            os.dup2(log.fileno(), 2)
            try:
                yield
            finally:
                sys.stderr.flush()
                os.dup2(original, 2)
    finally:
        os.close(original)


def _read_request(path):
    if not path.is_absolute() or path.stat().st_size > 16*1024*1024:
        raise ValueError('Invalid internal request file')
    payload = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(payload, dict) or payload.get('version') != 1:
        raise ValueError('Unsupported worker protocol')
    return payload


def serve(send):
    from core.adapter_session import AdapterSession
    session = AdapterSession()
    try:
        while True:
            line = sys.stdin.buffer.readline(2*1024*1024+1)
            if not line:
                return
            if len(line)>2*1024*1024 or not line.endswith(b'\n'):
                raise ValueError('Persistent worker request exceeds line limit')
            envelope = json.loads(line)
            if (not isinstance(envelope, dict) or envelope.get('version') != 1
                    or not isinstance(envelope.get('id'), str)
                    or not re.fullmatch('[0-9a-f]{32}', envelope['id'])
                    or not isinstance(envelope.get('request'), str)):
                raise ValueError('Invalid persistent worker envelope')
            ident = envelope['id']
            def emit(event):
                send({'version':1,'id':ident,'event':event})
            try:
                path = Path(envelope['request'])
                with _request_stderr(path.parent):
                    try:
                        payload = _read_request(path)
                        if Path(payload.get('output', '')).resolve() != (path.parent/'result.mp4').resolve():
                            raise ValueError('Invalid internal request output')
                        run_request(payload, emit, adapter_session=session)
                    except Exception:
                        traceback.print_exc()
                        raise
            except Exception as exc:
                send({'version':1,'id':ident,'done':True,'ok':False,'error':str(exc)})
                # A failed request may leave native state damaged. Parent also
                # evicts this process; do not accept another user's request.
                return
            send({'version':1,'id':ident,'done':True,'ok':True})
    finally:
        with redirect_stdout(sys.stderr):
            session.close()


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--request', type=Path)
    mode.add_argument('--serve', action='store_true')
    args = parser.parse_args()
    stdout = sys.stdout
    output_lock = threading.Lock()
    def send(event):
        with output_lock:
            stdout.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + '\n')
            stdout.flush()
    if args.serve:
        serve(send)
    else:
        payload = json.loads(args.request.read_text(encoding='utf-8'))
        run_request(payload, send)


if __name__ == '__main__':
    main()
