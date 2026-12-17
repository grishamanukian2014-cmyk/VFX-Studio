"""Read actual committed final RGB frames while the remaining video is generated.

No intermediate noise/latents are presented as a result. Existing atomic,
lossless generation checkpoints are the single source of truth for both the
progressive display and the final MP4 export.
"""
from collections import OrderedDict
import hashlib
from pathlib import Path
import re
import struct
import threading
import zlib

from .generation_checkpoint import _read_manifest, checkpoint_directory
from .input_dependencies import stat_identity
from .model_adapter import Frame


def frame_png(frame):
    """Lossless RGB/L PNG using only stdlib; these are the final decoded pixels."""
    if frame.mode not in ('RGB', 'L'):
        raise ValueError('Progressive output requires RGB or grayscale frames')
    channels = 3 if frame.mode == 'RGB' else 1
    stride = frame.width * channels
    compressor = zlib.compressobj(level=3)
    blocks = []
    for row in range(frame.height):
        encoded = compressor.compress(b'\0' + frame.pixels[row * stride:(row + 1) * stride])
        if encoded:
            blocks.append(encoded)
    blocks.append(compressor.flush())
    def chunk(name, content):
        return (struct.pack('>I', len(content)) + name + content +
                struct.pack('>I', zlib.crc32(name + content) & 0xffffffff))
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB',
        frame.width, frame.height, 8, 2 if channels == 3 else 0, 0, 0, 0)) +
        chunk(b'IDAT', b''.join(blocks)) + chunk(b'IEND', b''))


class ProgressiveResult:
    def manifest(self):
        return _read_manifest(self.output)

    def __init__(self, output, *, max_frame_bytes=32 * 1024 * 1024):
        self.output = Path(output)
        self.directory = checkpoint_directory(self.output)
        self.max_frame_bytes = max_frame_bytes
        self._verified = {}
        self._lock = threading.RLock()

    def status(self):
        manifest = _read_manifest(self.output)
        if manifest is None:
            return {'version': 1, 'available': False, 'completed_frames': 0,
                    'completed_chunks': 0, 'latest_frame': None, 'kind': 'final_committed_frames'}
        timeline = manifest['timeline']
        completed = manifest['completed_frames']
        self._validate_lengths(manifest)
        return {'version': 1, 'available': completed > 0,
            'completed_frames': completed, 'completed_chunks': manifest['completed_chunks'],
            'total_frames': timeline['total_frames'], 'total_chunks': timeline['total_chunks'],
            'width': timeline['width'], 'height': timeline['height'], 'fps': timeline['fps'],
            'latest_frame': completed - 1 if completed else None,
            'request_identity': manifest['request_identity'], 'kind': 'final_committed_frames',
            'chunks': [{'ordinal': item['ordinal'],
                'first_frame': part['start'] + (item['ordinal'] > 1),
                'last_frame': part['start'] + part['count'] - 1,
                'frame_count': part['count'] - (item['ordinal'] > 1)}
                for item, part in zip(manifest['chunks'], timeline['windows'])]}

    def _validate_lengths(self, manifest):
        for item in manifest['chunks']:
            path = self.directory / item['file']
            if path.resolve().parent != self.directory.resolve():
                raise ValueError('Progressive frame cannot leave its checkpoint directory')
            if path.stat().st_size != item['bytes']:
                raise ValueError('Committed progressive RGB chunk has an invalid length')

    def _verify(self, path, item):
        identity = (stat_identity(path.stat()), item['sha256'])
        with self._lock:
            if self._verified.get(path.name) == identity:
                return
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
        if digest.hexdigest() != item['sha256'] or stat_identity(path.stat()) != identity[0]:
            raise ValueError('Committed progressive RGB chunk checksum mismatch')
        with self._lock:
            self._verified[path.name] = identity

    def frame(self, index):
        if type(index) is not int or index < 0:
            raise ValueError('Progressive frame index must be a nonnegative integer')
        manifest = _read_manifest(self.output)
        if manifest is None or index >= manifest['completed_frames']:
            raise KeyError(index)  # A future frame must never read an uncommitted file.
        timeline = manifest['timeline']
        size = timeline['width'] * timeline['height'] * 3
        if size > self.max_frame_bytes:
            raise ValueError('Progressive frame exceeds the configured CPU read budget')
        for item, part in zip(manifest['chunks'], timeline['windows']):
            first = part['start'] + (item['ordinal'] > 1)
            if first <= index < part['start'] + part['count']:
                path = self.directory / item['file']
                if path.resolve().parent != self.directory.resolve():
                    raise ValueError('Progressive frame cannot leave its checkpoint directory')
                if path.stat().st_size != item['bytes']:
                    raise ValueError('Committed progressive RGB chunk has an invalid length')
                self._verify(path, item)
                before = stat_identity(path.stat())
                with path.open('rb') as stream:
                    stream.seek((index - part['start']) * size)
                    pixels = stream.read(size)
                if len(pixels) != size or stat_identity(path.stat()) != before:
                    raise ValueError('Committed progressive frame changed during read')
                return Frame(timeline['width'], timeline['height'], pixels)
        raise ValueError('Committed progressive timeline has a missing frame')


class ProgressiveStore:
    """Bounded reader/checksum cache rooted in the server-owned jobs directory."""
    def __init__(self, jobs_folder, *, capacity=32):
        if capacity < 1:
            raise ValueError('Progressive reader capacity must be positive')
        self.folder, self.capacity = Path(jobs_folder), capacity
        self._readers, self._lock = OrderedDict(), threading.RLock()

    def reader(self, ident):
        if not isinstance(ident, str) or not re.fullmatch(r'[0-9a-f]{32}', ident):
            raise KeyError(ident)
        folder = self.folder / ident
        if folder.resolve().parent != self.folder.resolve():
            raise ValueError('Progressive result cannot leave managed job storage')
        with self._lock:
            reader = self._readers.pop(ident, None) or ProgressiveResult(folder / 'result.mp4')
            self._readers[ident] = reader
            while len(self._readers) > self.capacity:
                self._readers.popitem(last=False)
            return reader
