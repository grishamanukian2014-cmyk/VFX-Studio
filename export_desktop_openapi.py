"""Export the real desktop OpenAPI contract without starting inference."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))


def main():
    from api import create_app
    from composition import create_registry
    from core.configuration import EngineConfig
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'config/desktop.json')
    parser.add_argument('--output',type=Path,default=ROOT/'docs/desktop-openapi.json')
    args=parser.parse_args()
    app=create_app(EngineConfig.read(args.config),create_registry(),ROOT)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(app.openapi(),ensure_ascii=False,indent=2),encoding='utf-8')
    print(str(args.output))


if __name__=='__main__':main()
