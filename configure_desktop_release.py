"""Pin a reviewed Desktop ZIP to your HTTPS site/public key without rebuilding EXE."""
import argparse
import base64
import hashlib
import json
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit
import zipfile


def configure(source, output, server_url, public_key):
    parsed = urlsplit(server_url)
    if (parsed.scheme != 'https' or not parsed.hostname or parsed.path not in ('','/')
            or parsed.username or parsed.password or parsed.query or parsed.fragment):
        raise ValueError('Use the exact HTTPS origin of your public website')
    key = base64.b64decode(public_key.rstrip('=')+'='*(-len(public_key.rstrip('='))%4), altchars=b'-_',validate=True)
    if len(key)!=32:
        raise ValueError('Ed25519 public key must contain 32 bytes')
    public_key=base64.urlsafe_b64encode(key).decode().rstrip('=')
    if source.resolve()==output.resolve() or output.exists():
        raise ValueError('Use a new output ZIP; existing archives are never overwritten')
    config={'version':1,'server_url':server_url.rstrip('/'),'public_key':public_key,'allow_insecure_loopback':False}
    with zipfile.ZipFile(source) as original:
        configs=[name for name in original.namelist() if name.endswith('/config/desktop-license.json') or name=='config/desktop-license.json']
        if len(configs)!=1 or not any(name.endswith('VFX Studio AI Desktop.exe') for name in original.namelist()):
            raise ValueError('Expected the reviewed VFX Studio AI Desktop Windows archive')
        for info in original.infolist():
            path=PurePosixPath(info.filename)
            if path.is_absolute() or '..' in path.parts or '\\' in info.filename or ':' in info.filename:
                raise ValueError('Unsafe archive entry')
        output.parent.mkdir(parents=True,exist_ok=True)
        created_output = False
        try:
            with zipfile.ZipFile(output,'x',zipfile.ZIP_DEFLATED,compresslevel=6) as target:
                created_output = True
                for info in original.infolist():
                    data=json.dumps(config,indent=2).encode() if info.filename==configs[0] else original.read(info)
                    target.writestr(info,data,compress_type=zipfile.ZIP_DEFLATED,compresslevel=6)
        except BaseException:
            if created_output:
                output.unlink(missing_ok=True)
            raise
    return {'archive':str(output),'server_url':config['server_url'],'public_key':public_key,
        'sha256':hashlib.sha256(output.read_bytes()).hexdigest(),'bytes':output.stat().st_size}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--server-url',required=True)
    parser.add_argument('--public-key',required=True)
    args=parser.parse_args()
    print(json.dumps(configure(args.source,args.output,args.server_url,args.public_key),ensure_ascii=False))


if __name__=='__main__':main()
