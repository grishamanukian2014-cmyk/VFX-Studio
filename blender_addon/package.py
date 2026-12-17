"""Build an installable legacy add-on ZIP without caches or test files."""
from pathlib import Path
import zipfile


def package():
    source = Path(__file__).resolve().parent
    target = source.parent/'dist/VFX_Studio_AI_Blender_Addon.zip'
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted((source/'vfx_studio_ai').glob('*.py')):
            archive.write(path, 'vfx_studio_ai/'+path.name)
        archive.write(source/'README.md', 'README.md')
    print(target)


if __name__ == '__main__': package()
