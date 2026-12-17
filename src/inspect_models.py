"""Verify local checkpoint file layout without loading tensor payloads or downloading anything."""
import argparse
import json
import struct
from pathlib import Path
from models.vace_skyreels.checkpoint import inspect_header


def inspect(path):
    metadata = inspect_header(path)
    with path.open('rb') as f:
        length = struct.unpack('<Q', f.read(8))[0]
        header = json.loads(f.read(length))
    total = 8 + length + max(v['data_offsets'][1] for k,v in header.items() if k != '__metadata__')
    if total != path.stat().st_size:
        raise ValueError(f'Incomplete or invalid file: expected {total}, found {path.stat().st_size}')
    return {'file':str(path), 'bytes':total, 'tensor_count':metadata['tensor_count'],
            'status':'complete safetensors layout; numerical/GPU validation still required'}


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--directory',type=Path,default=Path(r'D:\AI\Models\VACE_Skyreels_V3_R2V_Merge'))
    args=parser.parse_args()
    files=list(args.directory.glob('*.safetensors'))
    if not files:
        parser.exit(2,'No completed checkpoints yet. Download may still be running.\n')
    for path in files:
        print(json.dumps(inspect(path),ensure_ascii=True))
