"""Export public sources and a separate Windows release without model weights."""
import hashlib
import json
from pathlib import Path
import shutil
import zipfile


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / 'dist' / 'github'
SOURCE_NAME = 'VFX-Studio-source'
SOURCE_DIRS = ('src', 'web', 'cloud_web', 'blender_addon', 'sdk', 'examples', 'tests', 'docs')
SOURCE_SUFFIXES = {'.py', '.ps1', '.cmd', '.txt', '.md', '.toml', '.js', '.cjs', '.css',
                   '.html', '.json', '.png', '.jpg', '.jpeg', '.webp', '.ico', '.mp4'}
FORBIDDEN_SUFFIXES = {'.safetensors', '.gguf', '.ckpt', '.pt', '.pth', '.onnx', '.bin',
                      '.sqlite3', '.sqlite', '.db', '.pem', '.key', '.pfx', '.p12', '.exe', '.dll'}


def source_files():
    files = [path for path in ROOT.iterdir()
             if path.is_file() and (path.suffix in {'.py', '.ps1', '.cmd', '.txt'}
                                   or path.name in {'README.md', 'SERVER-README.md', '.gitignore', '.dockerignore'})]
    for directory in SOURCE_DIRS:
        for path in (ROOT / directory).rglob('*'):
            if not path.is_file() or path.is_symlink():
                continue
            relative = path.relative_to(ROOT)
            if '__pycache__' in relative.parts or any(part.endswith('.egg-info') for part in relative.parts):
                continue
            if path.name in {'vfx-vision-hero-v3.png', 'vfx-vision-hero-v3.webp'}:
                continue
            if path.suffix in SOURCE_SUFFIXES:
                files.append(path)
    files.extend(ROOT / 'config' / name for name in (
        'desktop.json', 'h3.json', 'vace-legacy.json', 'cloud-engine.example.json', 'server.example.json'))
    files.extend(ROOT / 'deploy' / name for name in ('Dockerfile', 'compose.yaml', 'Caddyfile', '.env.example'))
    return sorted(set(files))


def main():
    files = source_files()
    for path in files:
        if path.suffix in FORBIDDEN_SUFFIXES or path.stat().st_size >= 100 * 1024**2:
            raise ValueError(f'Private, model or oversized file in source export: {path.relative_to(ROOT)}')

    source_folder = OUTPUT / SOURCE_NAME
    if source_folder.exists():
        raise FileExistsError(f'Source export already exists: {source_folder}')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    archive_path = OUTPUT / f'{SOURCE_NAME}.zip'
    with zipfile.ZipFile(archive_path, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in files:
            relative = path.relative_to(ROOT)
            destination = source_folder / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
            archive.write(destination, (Path(SOURCE_NAME) / relative).as_posix())

    with zipfile.ZipFile(archive_path) as archive:
        for path in files:
            relative = path.relative_to(ROOT)
            exported = archive.read((Path(SOURCE_NAME) / relative).as_posix())
            if exported != path.read_bytes():
                raise ValueError(f'Archive content mismatch: {relative}')

    executable = ROOT / 'dist' / 'VFX Studio.exe'
    if not executable.is_file():
        raise FileNotFoundError('Build the single-file Windows executable before exporting.')
    shutil.copy2(executable, OUTPUT / executable.name)
    shutil.copy2(ROOT / 'README.md', OUTPUT / 'README.md')
    checksum_lines = []
    for path in (archive_path, OUTPUT / executable.name):
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        checksum_lines.append(f'{digest}  {path.name}')
    (OUTPUT / 'SHA256SUMS.txt').write_text('\n'.join(checksum_lines) + '\n', encoding='utf-8')
    print(json.dumps({'source': str(source_folder), 'archive': str(archive_path),
                      'files': len(files), 'archive_bytes': archive_path.stat().st_size,
                      'exe_bytes': executable.stat().st_size}, ensure_ascii=False))


if __name__ == '__main__':
    main()
