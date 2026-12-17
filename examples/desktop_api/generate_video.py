"""Submit a real desktop job using your file. No model imports in this process."""
import argparse
import os
from vfx_studio import VFXClient, APIError, JobFailed, JobTimeout


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video')
    parser.add_argument('prompt')
    parser.add_argument('--url',default='http://127.0.0.1:7866')
    parser.add_argument('--output',default='result.mp4')
    parser.add_argument('--steps',type=int,default=30)
    parser.add_argument('--wait-seconds',type=float,default=7200)
    args=parser.parse_args()
    client=VFXClient(args.url,token=os.environ.get('VFX_API_TOKEN'))
    print('Engine:',client.health())
    source=client.upload(args.video,role='source')
    job=client.generate(args.prompt,source=source,steps=args.steps)
    print('Generation ID:',job.id)
    try:
        finished=client.wait(job,timeout=args.wait_seconds,
            on_progress=lambda state:print(state.status,state.stage,state.progress))
        print('Saved:',client.download(finished,args.output))
    except JobTimeout as error:
        print('Job continues in the engine. Save this ID:',error.job.id)
        raise SystemExit(2)
    except JobFailed as error:
        print('Generation failed:',error.job.error)
        raise SystemExit(3)
    except APIError as error:
        print('API rejected request:',error.status,error.code,str(error))
        raise SystemExit(4)


if __name__=='__main__':main()
