"""Durable model-independent RGB windows. Checkpoints never contain model tensors."""
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile

from .model_adapter import Frame
from .timeline import windows, window_count, window_capacity


def checkpoint_directory(output: Path) -> Path:
    return Path(output).with_name(Path(output).stem + '.checkpoint')


def _json_bytes(value):
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'),
                          allow_nan=False).encode('utf-8')
    except (TypeError, ValueError) as exc:
        raise ValueError('Generation checkpoint requires a finite JSON request') from exc


def _sync_directory(directory):
    # Windows does not permit opening a directory with os.open; file fsync still applies.
    if os.name == 'nt':
        return
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _atomic_json(path, value):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(prefix=path.name + '.', suffix='.tmp',
                                         dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(_json_bytes(value))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        _sync_directory(path.parent)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _path_fingerprint(value):
    """Use full paths and stat identity without reading multi-GB model weights."""
    path = Path(value).expanduser().resolve()
    if not path.exists():
        raise ValueError(f'Generation checkpoint input/model file is missing: {path}')
    if not path.is_file() and not path.is_dir():
        raise ValueError(f'Generation checkpoint requires a regular file/directory: {path}')
    stat = path.stat()
    item = {'path': str(path), 'kind': 'directory' if path.is_dir() else 'file',
            'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns}
    if path.is_dir():
        item['files'] = []
        # Track component configurations as well as every shard, using bounded stat reads.
        for child in sorted(path.rglob('*'), key=lambda item: str(item).casefold()):
            if child.is_file():
                child_stat = child.stat()
                item['files'].append({'path': str(child.resolve()), 'size': child_stat.st_size,
                                      'mtime_ns': child_stat.st_mtime_ns})
    return item


def _fingerprints(spec, backend):
    inputs = spec.get('inputs', {})
    input_paths = [inputs.get('source'), inputs.get('mask'), inputs.get('end_frame')]
    input_paths.extend(inputs.get('references', []))
    input_paths.extend(inputs.get('controls', {}).values())
    input_records = [_path_fingerprint(path) for path in sorted(set(filter(None, input_paths)))]
    model_paths = set()
    path_keys = {'checkpoint', 'components', 'model', 'model_path', 'weights', 'weights_path',
                 'model_dir', 'checkpoint_path', 'components_path'}
    def collect(value, key=''):
        # Mutable execution caches are not model checkpoints or conditioning.
        # Tracking their contents would invalidate recovery after every cache hit.
        if key in ('cache_dir', 'offload_folder', 'profiling_dir'):
            return
        if isinstance(value, dict):
            for name, item in value.items():
                collect(item, name)
        elif isinstance(value, (list, tuple)):
            for item in value:
                collect(item, key)
        elif isinstance(value, str) and value:
            path = Path(value).expanduser()
            if key in path_keys or path.is_file() or path.is_dir():
                model_paths.add(value)
    collect(backend.get('config', {}))
    return {'inputs': input_records,
            'model': [_path_fingerprint(path) for path in sorted(model_paths)]}


def _timeline(spec, backend, capabilities):
    capacity = window_capacity(spec, backend, capabilities)
    multiple = capabilities.get('frame_multiple', 1)
    offset = capabilities.get('frame_offset', 1)
    plan = [{'ordinal': ordinal, 'start': part.start, 'count': part.count,
             'padded': part.padded, 'final': part.final,
             'seed': (spec['seed'] + ordinal - 1) % (2**63)}
            for ordinal, part in enumerate(windows(spec['frames'], capacity, multiple, offset), 1)]
    return {'width': spec['width'], 'height': spec['height'], 'fps': spec['fps'],
            'seed': spec['seed'], 'total_frames': spec['frames'], 'total_chunks': len(plan),
            'chunk_frames': capacity, 'frame_multiple': multiple, 'frame_offset': offset,
            'overlap': 1, 'windows': plan}


def _identity(manifest):
    payload = {key: manifest[key] for key in ('normalized_spec', 'backend', 'fingerprints', 'timeline')}
    return hashlib.sha256(_json_bytes(payload)).hexdigest()


def _new_manifest(spec, backend, capabilities):
    value = {'version': 1, 'normalized_spec': deepcopy(spec), 'backend': deepcopy(backend),
             'fingerprints': _fingerprints(spec, backend), 'timeline': _timeline(spec, backend, capabilities),
             'completed_chunks': 0, 'completed_frames': 0, 'chunks': [], 'backend_id': None}
    value['request_identity'] = _identity(value)
    return value


def _integer(value, minimum=0):
    return type(value) is int and value >= minimum


def _validate_manifest(value):
    try:
        if not isinstance(value, dict) or type(value['version']) is not int or value['version'] != 1:
            raise ValueError('unsupported manifest version')
        spec, backend, timeline = value['normalized_spec'], value['backend'], value['timeline']
        if not all(isinstance(item, dict) for item in (spec, backend, timeline, value['fingerprints'])):
            raise ValueError('invalid request identity')
        if not isinstance(backend.get('config'), dict):
            raise ValueError('invalid backend configuration')
        if not all(isinstance(value['fingerprints'].get(key), list) for key in ('inputs', 'model')):
            raise ValueError('invalid input/model fingerprint records')
        for key in ('width', 'height', 'total_frames', 'total_chunks', 'chunk_frames', 'frame_multiple', 'frame_offset'):
            if not _integer(timeline[key], 1):
                raise ValueError(f'invalid {key}')
        if type(timeline['fps']) not in (int, float) or not math.isfinite(timeline['fps']) or timeline['fps'] <= 0:
            raise ValueError('invalid FPS')
        if type(timeline['seed']) is not int or type(timeline['overlap']) is not int or timeline['overlap'] != 1:
            raise ValueError('invalid seed/overlap')
        if not _integer(value['completed_chunks']) or not _integer(value['completed_frames']):
            raise ValueError('invalid completed count')
        if value['request_identity'] != _identity(value):
            raise ValueError('request identity checksum mismatch')
        if (not isinstance(timeline.get('windows'), list)
                or len(timeline['windows']) != timeline['total_chunks']
                or timeline['chunk_frames'] < 2
                or timeline['total_chunks'] != window_count(timeline['total_frames'], timeline['chunk_frames'])):
            raise ValueError('invalid bounded window plan')
        expected_timeline = _timeline(spec, backend, {'default_chunk_frames': timeline['chunk_frames'],
            'frame_multiple': timeline['frame_multiple'], 'frame_offset': timeline['frame_offset']})
        if timeline != expected_timeline:
            raise ValueError('timeline does not match its request')
        if not isinstance(value['chunks'], list) or len(value['chunks']) != value['completed_chunks']:
            raise ValueError('committed chunk count mismatch')
        if value['completed_chunks'] > timeline['total_chunks']:
            raise ValueError('too many committed chunks')
        completed_frames = 0
        for ordinal, chunk in enumerate(value['chunks'], 1):
            if 'audio' in chunk and not isinstance(chunk['audio'],dict):
                raise ValueError('invalid audio chunk')
            part = timeline['windows'][ordinal - 1]
            expected_bytes = part['count'] * timeline['width'] * timeline['height'] * 3
            if not isinstance(chunk, dict) or chunk.get('ordinal') != ordinal:
                raise ValueError('committed chunks must form a contiguous prefix')
            if chunk.get('file') != f'chunk-{ordinal:06d}.rgb' or chunk.get('bytes') != expected_bytes:
                raise ValueError(f'invalid RGB chunk {ordinal}')
            if not isinstance(chunk.get('sha256'), str) or not re.fullmatch('[0-9a-f]{64}', chunk['sha256']):
                raise ValueError(f'invalid checksum for chunk {ordinal}')
            completed_frames += part['count'] - (ordinal > 1)
        if value['completed_frames'] != completed_frames:
            raise ValueError('committed frame count mismatch')
        if value['completed_chunks'] and (not isinstance(value.get('backend_id'), str) or not value['backend_id']):
            raise ValueError('missing result backend identity')
        return value
    except (KeyError, TypeError, IndexError, ValueError, OverflowError) as exc:
        raise ValueError(f'Generation checkpoint manifest is corrupt: {exc}') from exc


def _read_manifest(output):
    directory = checkpoint_directory(output)
    if not directory.exists():
        return None
    manifest = directory / 'manifest.json'
    try:
        if manifest.stat().st_size > 16 * 1024 * 1024:
            raise ValueError('manifest is too large')
        value = json.loads(manifest.read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        raise ValueError(f'Generation checkpoint manifest cannot be read: {exc}') from exc
    return _validate_manifest(value)


def _summary(manifest):
    return {'completed_frames': manifest['completed_frames'], 'completed_chunks': manifest['completed_chunks'],
            'total_frames': manifest['timeline']['total_frames'], 'total_chunks': manifest['timeline']['total_chunks']}


def _verify_files(output, manifest, *, checksums):
    directory = checkpoint_directory(output)
    for chunk in manifest['chunks']:
        from .audio import validate_chunk_audio
        validate_chunk_audio(directory,chunk,checksums=checksums)
        path = directory / chunk['file']
        try:
            if path.stat().st_size != chunk['bytes']:
                raise ValueError('RGB byte length mismatch')
            if checksums:
                digest = hashlib.sha256()
                with path.open('rb') as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b''):
                        digest.update(block)
                if digest.hexdigest() != chunk['sha256']:
                    raise ValueError('RGB checksum mismatch')
        except (OSError, ValueError) as exc:
            raise ValueError(f'Generation checkpoint chunk {chunk["ordinal"]} is corrupt: {exc}') from exc


def read_checkpoint_summary(output: Path):
    """Read bounded metadata and stat lengths; do not decode RGB or load models."""
    value = _read_manifest(output)
    if value is None:
        return None
    _verify_files(output, value, checksums=False)
    return _summary(value)


def validate_resume(output: Path, spec: dict, backend: dict, capabilities=None, *, verify_chunks=True):
    """Validate identity and every committed byte before scheduling/model loading."""
    value = _read_manifest(output)
    if value is None:
        raise ValueError('No generation checkpoint exists for this output')
    if capabilities is not None:
        from .resolution import normalize
        spec = normalize(spec, capabilities)
    else:
        timeline = value['timeline']
        capabilities = {'default_chunk_frames': timeline['chunk_frames'],
                        'frame_multiple': timeline['frame_multiple'], 'frame_offset': timeline['frame_offset']}
    expected = _new_manifest(spec, backend, capabilities)
    if value['request_identity'] != expected['request_identity']:
        raise ValueError('Generation checkpoint does not match the request, backend, or input/model files')
    _verify_files(output, value, checksums=verify_chunks)
    return _summary(value)


class GenerationCheckpoint:
    def __init__(self, output, spec, backend, capabilities, *, resume=False):
        self.output = Path(output)
        self.directory = checkpoint_directory(output)
        if resume:
            validate_resume(output, spec, backend, capabilities)
            self.manifest = _read_manifest(output)
        else:
            if self.directory.exists():
                raise ValueError('A generation checkpoint already exists; resume it or choose a new output')
            self.manifest = _new_manifest(spec, backend, capabilities)
            self.directory.parent.mkdir(parents=True, exist_ok=True)
            self.directory.mkdir(exist_ok=False)
            _atomic_json(self.directory / 'manifest.json', self.manifest)

    @property
    def summary(self):
        return _summary(self.manifest)

    def commit(self, ordinal, frames, backend_id, audio=None):
        if ordinal != self.manifest['completed_chunks'] + 1:
            raise ValueError('Generation checkpoint windows must be committed in order')
        timeline = self.manifest['timeline']
        part = timeline['windows'][ordinal - 1]
        expected_bytes = part['count'] * timeline['width'] * timeline['height'] * 3
        target = self.directory / f'chunk-{ordinal:06d}.rgb'
        temporary = None
        digest = hashlib.sha256()
        count = 0
        try:
            with tempfile.NamedTemporaryFile(prefix=target.name + '.', suffix='.tmp',
                                             dir=self.directory, delete=False) as stream:
                temporary = Path(stream.name)
                for frame in frames:
                    if (frame.width, frame.height, frame.mode) != (timeline['width'], timeline['height'], 'RGB'):
                        raise ValueError('Unexpected generation checkpoint frame format')
                    stream.write(frame.pixels)
                    digest.update(frame.pixels)
                    count += 1
                if count != part['count'] or stream.tell() != expected_bytes:
                    raise ValueError('Unexpected generation checkpoint frame count')
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, target)
            _sync_directory(self.directory)
            candidate = deepcopy(self.manifest)
            candidate['chunks'].append({'ordinal': ordinal, 'file': target.name,
                                        'bytes': expected_bytes, 'sha256': digest.hexdigest()})
            if audio is not None:
                from .model_adapter import Audio
                if not isinstance(audio,Audio): raise ValueError('Invalid checkpoint audio')
                sample_count = round(part['count']/timeline['fps']*audio.sample_rate)
                data = audio.pcm16[:sample_count*audio.channels*2]
                if len(data)!=sample_count*audio.channels*2: raise ValueError('Generated audio is truncated')
                audio_name = f'chunk-{ordinal:06d}.pcm'
                audio_path = self.directory/audio_name
                with tempfile.NamedTemporaryFile(dir=self.directory,delete=False,suffix='.tmp') as stream:
                    temporary = Path(stream.name)
                    stream.write(data)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary,audio_path)
                candidate['chunks'][-1]['audio'] = {'file':audio_name,'bytes':len(data),
                    'sha256':hashlib.sha256(data).hexdigest(),'sample_rate':audio.sample_rate,
                    'channels':audio.channels}
            candidate['completed_chunks'] = ordinal
            candidate['completed_frames'] += part['count'] - (ordinal > 1)
            candidate['backend_id'] = backend_id
            _atomic_json(self.directory / 'manifest.json', candidate)
            self.manifest = candidate
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def frames(self, ordinal):
        """Stream one committed full window, including its overlap anchor."""
        chunk = self.manifest['chunks'][ordinal - 1]
        timeline = self.manifest['timeline']
        size = timeline['width'] * timeline['height'] * 3
        with (self.directory / chunk['file']).open('rb') as stream:
            for _ in range(timeline['windows'][ordinal - 1]['count']):
                pixels = stream.read(size)
                if len(pixels) != size:
                    raise ValueError(f'Generation checkpoint chunk {ordinal} is truncated')
                yield Frame(timeline['width'], timeline['height'], pixels)
            if stream.read(1):
                raise ValueError(f'Generation checkpoint chunk {ordinal} has extra RGB bytes')

    def last_frame(self):
        ordinal = self.manifest['completed_chunks']
        if not ordinal:
            return None
        chunk = self.manifest['chunks'][ordinal - 1]
        timeline = self.manifest['timeline']
        size = timeline['width'] * timeline['height'] * 3
        with (self.directory / chunk['file']).open('rb') as stream:
            stream.seek(chunk['bytes'] - size)
            pixels = stream.read(size)
        if len(pixels) != size:
            raise ValueError(f'Generation checkpoint chunk {ordinal} is truncated')
        return Frame(timeline['width'], timeline['height'], pixels)
