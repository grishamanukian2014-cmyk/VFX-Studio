"""Metadata-only local inspection. This does not prove checkpoint identity or inference quality."""
import json
import struct
from pathlib import Path


def inspect_header(path: Path) -> dict:
    with path.open('rb') as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError('Truncated safetensors header')
        size = struct.unpack('<Q', prefix)[0]
        if not 1 <= size <= 16 * 1024 * 1024:
            raise ValueError('Invalid safetensors header size')
        header = json.loads(stream.read(size))
    expected = {
        'model.diffusion_model.patch_embedding.weight': [5120, 16, 1, 2, 2],
        'model.diffusion_model.vace_patch_embedding.weight': [5120, 96, 1, 2, 2],
    }
    for key, shape in expected.items():
        if header.get(key, {}).get('shape') != shape:
            raise ValueError('Checkpoint is not the inspected merge layout: ' + key)
    return {'tensor_count': len(header) - int('__metadata__' in header),
            'shapes': {key: item['shape'] for key, item in header.items() if key != '__metadata__'},
            'validation': 'STRUCTURE ONLY; identity and complete tensor compatibility UNKNOWN'}
