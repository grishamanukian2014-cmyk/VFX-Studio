"""Repeatable native benchmarks through the same isolated worker as the app.

Example: python src/benchmark_cli.py --config config/desktop.json
 --request D:/checks/request.json --output D:/checks/after --baseline D:/checks/before
The request is an exported worker request or a spec with already resolved local
media paths. No model is downloaded. The output directory must be new.
"""
import argparse
import asyncio
from copy import deepcopy
import json
from pathlib import Path
from core.benchmark import write_benchmark, compare_benchmarks, compare_rgb_frames
from core.configuration import EngineConfig, read_json
from core.execution import LocalProcessExecutor


def raw_frames(folder):
    """Stream final committed RGB one frame at a time, excluding window overlap."""
    folder = Path(folder) / 'result.checkpoint'
    manifest = read_json(folder / 'manifest.json')
    if not manifest or manifest['completed_frames'] != manifest['timeline']['total_frames']:
        raise ValueError('Quality comparison requires a fully committed RGB result')
    size = manifest['timeline']['width']*manifest['timeline']['height']*3
    import hashlib
    for ordinal, item in enumerate(manifest['chunks'], 1):
        path = folder / item['file']
        # Validate the whole committed chunk without retaining it in memory.
        digest = hashlib.sha256()
        count = 0
        with path.open('rb') as stream:
            for block in iter(lambda:stream.read(1024**2), b''):
                digest.update(block); count += len(block)
        if digest.hexdigest() != item['sha256'] or count != item['bytes']:
            raise ValueError('Committed RGB checksum mismatch')
        with path.open('rb') as stream:
            index = 0
            while value := stream.read(size):
                if len(value) != size: raise ValueError('Truncated RGB frame')
                if ordinal == 1 or index > 0: yield value
                index += 1


async def benchmark(config, request, output, baseline=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    spec = deepcopy(request.get('spec', request))
    backend = deepcopy(request.get('backend') or config.backends[spec.get('backend') or config.default_backend])
    payload = {'version':1, 'spec':spec, 'backend':backend,
               'output':str(output / 'result.mp4'), 'resources':config.resources}
    windows = []
    total = None
    def event(value):
        nonlocal total
        if value.get('type') == 'benchmark':
            ordinal = value.get('chunk',len(windows)+1)
            report = value['report']
            write_benchmark(output / 'benchmarks' / f'window-{ordinal:06d}.json', report)
            windows.append(ordinal)
        elif value.get('type') == 'benchmark_summary':
            total = value['report']
            write_benchmark(output / 'benchmark.json', total)
        elif value.get('type') == 'stage':
            print(value.get('stage',''), flush=True)
    await LocalProcessExecutor(config.python, Path(__file__).with_name('worker.py'), config.environment).run(
        payload, output, event)
    if total is None: raise RuntimeError('Worker returned no final benchmark')
    comparison = None
    if baseline:
        baseline = Path(baseline)
        # Native workload includes model and exact conditioning content identity.
        pairs = [compare_benchmarks(read_json(baseline/'benchmarks'/f'window-{i:06d}.json'),
                                   read_json(output/'benchmarks'/f'window-{i:06d}.json')) for i in windows]
        quality = compare_rgb_frames(raw_frames(baseline), raw_frames(output))
        previous = read_json(baseline/'benchmark.json')
        comparison = {'windows':pairs, 'quality':quality,
            'total_before_seconds': previous.get('wall_seconds') if previous else None,
            'total_after_seconds':total['wall_seconds'],
            'scope':'same native workloads; exact RGB measures numerical drift, visual quality UNKNOWN'}
        write_benchmark(output/'comparison.json', comparison)
    return {'output':str(output.resolve()), 'seconds':total['wall_seconds'], 'comparison':comparison}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--request', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--baseline', type=Path)
    args = parser.parse_args()
    result = asyncio.run(benchmark(EngineConfig.read(args.config),
        json.loads(args.request.read_text(encoding='utf-8-sig')), args.output, args.baseline))
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__ == '__main__': main()
