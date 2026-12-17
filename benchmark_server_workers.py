"""Operator-only native benchmark. No downloads; --run explicitly starts inference."""
import argparse
import asyncio
from copy import deepcopy
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))


async def measure(args, config, spec, backend):
    from core.persistent_execution import PersistentProcessExecutor
    from core.configuration import save_json
    output=args.output.resolve()
    output.mkdir(parents=True,exist_ok=False)
    report={'version':1,'scope':'native model runs; visual quality requires review',
            'spec':spec,'backend':backend,'runs':[],'quality':'not_evaluated'}
    try:
        for label,devices in [('single',[args.devices[0]])]+(
                [('attention',args.devices)] if len(args.devices)>1 else []):
            executor=PersistentProcessExecutor(config.python,ROOT/'src/worker.py',config.environment)
            try:
                for attempt in range(2):
                    folder=output/f'{label}-{attempt+1}';folder.mkdir()
                    execution={'worker_id':1,'cuda_device':devices[0]}
                    if len(devices)>1:
                        execution.update(cuda_devices=devices,reserved_workers=list(range(1,len(devices)+1)),
                                         parallel_min_tokens=args.min_tokens)
                    payload={'version':1,'spec':deepcopy(spec),'backend':backend,
                             'resources':config.resources,'output':str(folder/'result.mp4'),'execution':execution}
                    item={'mode':label,'attempt':attempt+1,'devices':devices,'status':'running'}
                    report['runs'].append(item)
                    def event(value):
                        if value.get('type')=='worker_process':
                            item.update(pid=value.get('pid'),worker_reused=value.get('reused',False))
                        elif value.get('type')=='stage' and value.get('model_reused'):
                            item['model_reused']=True
                        elif value.get('type') in ('benchmark','benchmark_summary'):
                            filename='total.json' if value['type']=='benchmark_summary' else f'window-{value.get("chunk",1)}.json'
                            save_json(folder/filename,value['report'])
                    started=time.perf_counter()
                    try:
                        await executor.run(payload,folder,event)
                        item.update(status='completed',video=str(folder/'result.mp4'))
                    except BaseException as error:
                        item.update(status='failed',error=str(error))
                        raise
                    finally:
                        item['wall_seconds']=time.perf_counter()-started
            finally:
                await executor.close()
        report['status']='completed'
    except BaseException:
        report['status']='failed'
        raise
    finally:
        save_json(output/'report.json',report)
    return report


def main():
    from core.configuration import EngineConfig
    from composition import create_registry
    from core.resolution import normalize
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True,help='New benchmark folder')
    parser.add_argument('--devices',default='0',help='Visible logical GPU indices; 0,1 compares single vs attention')
    parser.add_argument('--prompt',default='A cinematic shot of a sandstone arch beside shallow water, natural light.')
    parser.add_argument('--source',type=Path)
    parser.add_argument('--mask',type=Path)
    parser.add_argument('--width',type=int,default=768)
    parser.add_argument('--height',type=int,default=432)
    parser.add_argument('--frames',type=int,default=81)
    parser.add_argument('--fps',type=float,default=16)
    parser.add_argument('--steps',type=int,default=20)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--min-tokens',type=int,default=1024)
    parser.add_argument('--run',action='store_true',help='Actually load local model and generate videos')
    args=parser.parse_args()
    try:
        args.devices=[int(item.strip()) for item in args.devices.split(',')]
        if len(args.devices) not in (1,2,4,8) or min(args.devices)<0 or len(set(args.devices))!=len(args.devices):
            raise ValueError('Use 1, 2, 4 or 8 unique GPU indices')
        if not 1<=args.min_tokens<=1000000:raise ValueError('Invalid attention threshold')
        config=EngineConfig.read(args.config)
        backend=config.backends[config.default_backend]
        plugin=create_registry().get(backend['provider'])
        inputs={}
        for name in ('source','mask'):
            path=getattr(args,name)
            if path:
                if not path.is_file():raise ValueError('Input does not exist: '+str(path))
                inputs[name]=str(path.resolve())
        spec=normalize({'prompt':args.prompt,'negative_prompt':'','width':args.width,'height':args.height,
            'frames':args.frames,'fps':args.fps,'steps':args.steps,'seed':args.seed,'guidance':5.0,
            'match_source':False,'inputs':inputs,'options':{}},plugin.describe())
        plugin.validate(spec,backend['config'])
        if len(args.devices)>1 and len(args.devices) not in plugin.describe().get('parallel_attention_group_sizes',[]):
            raise ValueError('Backend does not support this attention GPU group')
        if args.output.exists():raise ValueError('Choose a new output directory')
        if not args.run:
            print(json.dumps({'status':'dry_run','inference_started':False,'devices':args.devices,
                'spec':spec,'runs':2 if len(args.devices)==1 else 4,
                'note':'Add --run on the target GPU server; weights are never downloaded.'},ensure_ascii=False,indent=2))
            return
        print(json.dumps(asyncio.run(measure(args,config,spec,backend)),ensure_ascii=False,indent=2))
    except (ValueError,OSError) as error:
        parser.error(str(error))


if __name__=='__main__':main()
