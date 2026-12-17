"""Portable engine configuration. No machine paths or model imports in the core."""
from dataclasses import dataclass, field
import json
from pathlib import Path


@dataclass(frozen=True)
class EngineConfig:
    data_dir: Path
    python: Path
    default_backend: str
    backends: dict
    environment: dict[str, str]
    resources: dict = field(default_factory=dict)
    coordinator: dict = field(default_factory=dict)

    @classmethod
    def read(cls, path: Path):
        path = path.resolve()
        value = json.loads(path.read_text(encoding='utf-8-sig'))
        if value.get('version') != 1:
            raise ValueError('Unsupported engine configuration version')
        def absolute(item):
            p = Path(item).expanduser()
            return p if p.is_absolute() else (path.parent / p).resolve()
        if value['default_backend'] not in value['backends']:
            raise ValueError('Default backend is not configured')
        return cls(absolute(value['data_dir']), absolute(value['python']),
                   value['default_backend'], value['backends'], value.get('environment', {}),
                   value.get('resources', {}), value.get('coordinator', {}))


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8-sig'))
    except (OSError, ValueError):
        return default


def save_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)
