"""Read pinned Hub metadata and check disk space; never downloads weights."""
from fnmatch import fnmatch
from pathlib import Path
import json
import shutil

MODEL = 'MiniMaxAI/MiniMax-H3'
MODEL_REVISION = '12253298adb81e36757eabebb81d2ba1c0cc70cc'
CONTROL = 'alibaba-pai/MiniMax-H3-Fun-Controlnet-Union-2.0'
CONTROL_REVISION = '7d2c95de2e351ed6a0b360af45f62daa04c26f88'
MODEL_PATTERNS = ('model_index.json','transformer_ref/*','vae/*','audio_vae/*',
                  'text_encoder/*','tokenizer/*','processor/*','scheduler/*','audio_scheduler/*','LICENSE')
CONTROL_FILE = 'MiniMax-H3-Fun-Controlnet-Union-2.0.safetensors'


def storage_plan(model_dir, control_dir, api=None):
    if api is None:
        from huggingface_hub import HfApi
        api = HfApi()
    drives = {}
    components = []
    for repo,revision,directory,patterns in (
        (MODEL,MODEL_REVISION,Path(model_dir),MODEL_PATTERNS),
        (CONTROL,CONTROL_REVISION,Path(control_dir),(CONTROL_FILE,'README.md','LICENSE'))):
        info = api.model_info(repo,revision=revision,files_metadata=True)
        total = missing = 0
        count = 0
        for item in info.siblings:
            if not any(fnmatch(item.rfilename,pattern) for pattern in patterns): continue
            if type(item.size) is not int or item.size<0:
                raise RuntimeError('Hub did not return a file size: '+item.rfilename)
            total += item.size
            count += 1
            path = directory/item.rfilename
            if not path.is_file() or path.stat().st_size != item.size: missing += item.size
        if not count: raise RuntimeError('Pinned model snapshot is empty: '+repo)
        parent = directory.resolve()
        while not parent.exists(): parent = parent.parent
        drive = parent.anchor
        budget = drives.setdefault(drive,{'missing_bytes':0,'free_bytes':shutil.disk_usage(parent).free})
        budget['missing_bytes'] += missing
        components.append({'repo':repo,'revision':revision,'bytes':total,'missing_bytes':missing,'files':count})
    for value in drives.values():
        # Reserve for Hub bookkeeping and future job output, not a RAM estimate.
        value['reserve_bytes'] = 5*1024**3
        value['sufficient'] = value['free_bytes'] >= value['missing_bytes']+value['reserve_bytes']
    return {'components':components,'drives':drives,'sufficient':all(d['sufficient'] for d in drives.values())}


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir',required=True)
    parser.add_argument('--control-dir',required=True)
    parser.add_argument('--report',type=Path)
    args = parser.parse_args()
    plan = storage_plan(args.model_dir,args.control_dir)
    encoded = json.dumps(plan,indent=2)
    print(encoded)
    if args.report:
        args.report.parent.mkdir(parents=True,exist_ok=True)
        args.report.write_text(encoded,encoding='utf-8')
    if not plan['sufficient']:
        raise SystemExit('Not enough disk space for the pinned native H3 files plus 5 GiB reserve. No weights downloaded.')
