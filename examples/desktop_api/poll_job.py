"""Reconnect to an existing job from a separate custom program."""
import argparse
from vfx_studio import VFXClient


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job_id')
    parser.add_argument('--url',default='http://127.0.0.1:7866')
    parser.add_argument('--cancel',action='store_true')
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    if args.cancel and args.resume:parser.error('Select cancel or resume')
    client=VFXClient(args.url)
    job=client.cancel(args.job_id) if args.cancel else client.resume(args.job_id) if args.resume else client.get_job(args.job_id)
    print(job.to_dict())


if __name__=='__main__':main()
