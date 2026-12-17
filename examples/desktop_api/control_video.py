"""Use a prepared edge/depth video; it is not estimated by this example."""
import argparse
from vfx_studio import VFXClient


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('control_video')
    parser.add_argument('prompt')
    parser.add_argument('--kind',choices=('edges','depth'),default='edges')
    parser.add_argument('--reference',help='Optional reference image')
    parser.add_argument('--url',default='http://127.0.0.1:7866')
    parser.add_argument('--output',default='controlled-result.mp4')
    args=parser.parse_args()
    client=VFXClient(args.url)
    control=client.upload(args.control_video,role=args.kind)
    references=[client.upload(args.reference,role='reference')] if args.reference else []
    job=client.generate(args.prompt,**{args.kind:control},references=references)
    finished=client.wait(job,on_progress=lambda state:print(state.stage))
    print(client.download(finished,args.output))


if __name__=='__main__':main()
