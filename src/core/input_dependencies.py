"""Content identities and an explicit backend-neutral preprocessing dependency DAG.

These keys identify immutable inputs. They do not permit editing a tensor already
being used by an inference step: a changed key belongs to a new coherent request.
No torch, GPU, decoder or model imports are needed to compute this graph.
"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path


def content_key(value, *, namespace='vfx-input-v1'):
    """Hash finite, canonical JSON; changing precision/model/layout changes the key."""
    try:
        encoded = json.dumps(value, ensure_ascii=False, sort_keys=True,
                             separators=(',', ':'), allow_nan=False).encode('utf-8')
    except (ValueError, TypeError) as exc:
        raise ValueError('Input identities require finite JSON values') from exc
    return hashlib.sha256(namespace.encode('utf-8') + b'\0' + encoded).hexdigest()


def file_fingerprint(path, *, block_bytes=1024 * 1024, should_stop=None):
    """Stream input content on CPU; reject a file modified while it is being read.

    Paths and mtimes deliberately are not the content identity, so equal uploaded
    media can reuse preprocessing. Model checkpoint files should use the existing
    lightweight model identity instead of being repeatedly read by this helper.
    """
    path = Path(path)
    if block_bytes < 1:
        raise ValueError('Fingerprint block size must be positive')
    before = path.stat()
    digest = hashlib.sha256()
    count = 0
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(block_bytes), b''):
            if should_stop is not None and should_stop():
                raise InterruptedError('Input content verification stopped')
            digest.update(block)
            count += len(block)
    after = path.stat()
    if stat_identity(before) != stat_identity(after) or count != after.st_size:
        raise ValueError('Input changed while its content fingerprint was being read')
    return {'sha256': digest.hexdigest(), 'bytes': count}


def stat_identity(value):
    return (value.st_size, value.st_mtime_ns, value.st_ctime_ns,
            getattr(value, 'st_ino', 0), getattr(value, 'st_dev', 0))


def frame_fingerprint(frame):
    return {'width': frame.width, 'height': frame.height, 'mode': frame.mode,
            'sha256': hashlib.sha256(frame.pixels).hexdigest()}


def video_fingerprint(video):
    if video is None:
        return None
    return {'fps': video.fps, 'frames': [frame_fingerprint(frame) for frame in video.frames]}


@dataclass(frozen=True)
class DependencySnapshot:
    keys: dict[str, str]
    dependencies: dict[str, tuple[str, ...]]

    def changed(self, previous):
        """All changed derived nodes, not just the directly edited root input."""
        old = previous.keys if isinstance(previous, DependencySnapshot) else previous or {}
        return tuple(sorted(name for name in set(self.keys) | set(old)
                            if self.keys.get(name) != old.get(name)))

    def invalidated(self, roots):
        affected = set(roots)
        unknown = affected.difference(self.keys)
        if unknown:
            raise ValueError('Unknown dependency nodes: ' + ', '.join(sorted(unknown)))
        for name, parents in self.dependencies.items():
            if any(parent in affected for parent in parents):
                affected.add(name)
        return tuple(name for name in self.keys if name in affected)

    def as_dict(self):
        return {'version': 1, 'keys': dict(self.keys),
                'dependencies': {name: list(parents) for name, parents in self.dependencies.items()}}


class DependencyGraph:
    """Nodes must be inserted after their parents; cycles/unknown parents fail early."""
    def __init__(self):
        self._keys, self._dependencies = {}, {}

    def add(self, name, value=None, *, depends_on=()):
        if not isinstance(name, str) or not name or name in self._keys:
            raise ValueError('Dependency node names must be unique nonempty strings')
        parents = tuple(depends_on)
        if any(parent not in self._keys for parent in parents):
            raise ValueError('Dependency nodes must follow their parents')
        self._dependencies[name] = parents
        self._keys[name] = content_key({'node': name, 'value': value,
            'parents': {parent: self._keys[parent] for parent in parents}})
        return self

    def snapshot(self):
        return DependencySnapshot(dict(self._keys), dict(self._dependencies))


def generation_dependencies(spec, input_fingerprints=None, *, model_identity=None,
                            tensor_context=None):
    """Describe preprocessing invalidation for a normalized generation request.

    ``input_fingerprints`` mirrors inputs (source/mask/references/end_frame/
    controls). Values are content hashes, never arbitrary client paths. The
    adapter supplies model/runtime/dtype/encoder settings through tensor_context.
    Source and reference encodings survive a depth-only edit; conditioning,
    denoising and decoding cannot, because the video model couples all pixels.
    """
    inputs = input_fingerprints or {}
    context = tensor_context or {}
    graph = DependencyGraph()
    graph.add('model', model_identity)
    graph.add('tensor_context', context)
    graph.add('layout', {key: spec.get(key) for key in
        ('width', 'height', 'frames', 'fps', 'start_frame', 'padded_frames')})
    graph.add('prompt', spec.get('prompt', ''))
    graph.add('negative_prompt', spec.get('negative_prompt', ''))
    graph.add('source', inputs.get('source'))
    graph.add('mask', {'content': inputs.get('mask'), 'black_generates': spec.get('black_generates', False)})
    graph.add('references', inputs.get('references', []))
    graph.add('anchors', {'end_frame': inputs.get('end_frame'), 'anchors': inputs.get('anchors', [])})
    controls = inputs.get('controls', {})
    if not isinstance(controls, dict):
        raise ValueError('Control content identities must be an object')
    # Fixed standard nodes make adding/removing depth or edges a targeted change.
    kinds = sorted(set(controls) | {'depth', 'edges'})
    for kind in kinds:
        graph.add('control:' + kind, controls.get(kind))
    for name in ('source', 'mask', 'references', 'anchors'):
        graph.add('prepared:' + name, depends_on=(name, 'layout', 'tensor_context'))
    for kind in kinds:
        graph.add('prepared:control:' + kind,
                  depends_on=('control:' + kind, 'layout', 'tensor_context'))
    graph.add('prompt_embeddings', depends_on=('prompt', 'model', 'tensor_context'))
    graph.add('negative_embeddings', depends_on=('negative_prompt', 'model', 'tensor_context'))
    graph.add('source_features', depends_on=('prepared:source', 'model', 'tensor_context'))
    graph.add('reference_features', depends_on=('prepared:references', 'model', 'tensor_context'))
    graph.add('conditioning', spec.get('conditioning_options', {}), depends_on=(
        'source_features', 'reference_features', 'prepared:mask', 'prepared:anchors',
        *(('prepared:control:' + kind) for kind in kinds), 'model', 'tensor_context'))
    graph.add('sampling', {key: spec.get(key) for key in ('seed', 'steps', 'guidance', 'options')})
    graph.add('denoise', depends_on=('conditioning', 'prompt_embeddings',
        'negative_embeddings', 'sampling', 'layout', 'model', 'tensor_context'))
    graph.add('decode', depends_on=('denoise', 'model', 'tensor_context'))
    graph.add('final_frames', depends_on=('decode', 'layout'))
    return graph.snapshot()
