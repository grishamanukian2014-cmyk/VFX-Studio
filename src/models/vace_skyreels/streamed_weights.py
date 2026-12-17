"""Bounded CPU reads for Accelerate's weights_map; never modify the checkpoint."""
from collections.abc import Mapping
import json
import math
import struct
import threading
import time


class StreamedSafetensors(Mapping):
    def __init__(self, path, converter):
        self.path = path
        stat = path.stat()
        self._identity = (stat.st_size, stat.st_mtime_ns)
        self._lock = threading.Lock()
        self._reads = self._read_bytes = 0
        self._read_seconds = 0.0
        with path.open('rb') as stream:
            raw = stream.read(8)
            if len(raw) != 8: raise ValueError('Truncated safetensors')
            size = struct.unpack('<Q', raw)[0]
            if not 1 <= size <= 16*1024**2: raise ValueError('Invalid header size')
            header = json.loads(stream.read(size))
        self.offset = 8+size
        original = {k:v for k,v in header.items() if k != '__metadata__'}
        self.entries = converter(original)
        maximum = path.stat().st_size-self.offset
        intervals = []
        sizes = {'F16':2, 'BF16':2, 'F32':4, 'F8_E4M3':1, 'F8_E5M2':1}
        for entry in self.entries.values():
            start, end = entry['data_offsets']
            if entry['dtype'] not in sizes or not 0 <= start <= end <= maximum:
                raise ValueError('Invalid checkpoint tensor')
            if end-start != math.prod(entry['shape'])*sizes[entry['dtype']]:
                raise ValueError('Invalid tensor byte count')
            intervals.append((start,end))
        ordered = sorted(intervals)
        if not ordered or ordered[0][0] != 0 or ordered[-1][1] != maximum or any(a[1] != b[0] for a,b in zip(ordered,ordered[1:])):
            raise ValueError('Overlapping, missing or truncated tensor payloads')

    def __len__(self): return len(self.entries)
    def __iter__(self): return iter(self.entries)
    def __contains__(self, key): return key in self.entries

    def validate_identity(self):
        stat = self.path.stat()
        if (stat.st_size, stat.st_mtime_ns) != self._identity:
            raise ValueError('Checkpoint changed while inference was using it; reload the model')

    def snapshot(self):
        with self._lock:
            return {'disk_reads': self._reads, 'disk_read_bytes': self._read_bytes,
                    'disk_read_seconds': self._read_seconds}

    def __getitem__(self, key):
        import torch
        self.validate_identity()
        clock = time.perf_counter()
        entry = self.entries[key]
        types = {'F16':torch.float16, 'BF16':torch.bfloat16, 'F32':torch.float32,
                 'F8_E4M3':torch.float8_e4m3fn, 'F8_E5M2':torch.float8_e5m2}
        start,end = entry['data_offsets']
        data = bytearray(end-start)
        with self.path.open('rb', buffering=0) as stream:
            stream.seek(self.offset+start)
            view = memoryview(data)
            read = 0
            while read < len(data):
                count = stream.readinto(view[read:])
                if not count: raise ValueError('Truncated tensor payload')
                read += count
        self.validate_identity()
        with self._lock:
            self._reads += 1
            self._read_bytes += len(data)
            self._read_seconds += time.perf_counter()-clock
        if not data:
            return torch.empty(entry['shape'], dtype=types[entry['dtype']])
        return torch.frombuffer(data, dtype=types[entry['dtype']]).reshape(entry['shape'])
