"""Small typed responses; raw fields preserve forward-compatible metadata."""
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any
from .errors import ProtocolError


@dataclass(frozen=True)
class Asset:
    id: str
    role: str
    name: str
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    frames: int | None = None
    duration: float | None = None
    raw: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict) or not isinstance(value.get('id'), str) or not isinstance(value.get('role'), str):
            raise ProtocolError('The engine returned invalid asset metadata')
        return cls(value['id'], value['role'], str(value.get('name', '')),
            **{key:value.get(key) for key in ('width','height','fps','frames','duration')},raw=deepcopy(value))

    def to_dict(self):
        return deepcopy(self.raw)


@dataclass(frozen=True)
class Job:
    id: str
    status: str
    stage: str = ''
    progress: float | None = None
    error: str | None = None
    seed: int | None = None
    result_url: str | None = None
    queue_position: int | None = None
    worker_id: int | str | None = None
    raw: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict) or not isinstance(value.get('id'), str) or not isinstance(value.get('status'), str):
            raise ProtocolError('The engine returned invalid generation metadata')
        return cls(value['id'], value['status'],
            **{key:value.get(key) for key in ('stage','progress','error','seed','result_url','queue_position','worker_id')},raw=deepcopy(value))

    @property
    def done(self):
        return self.status in ('completed', 'failed', 'cancelled')

    def to_dict(self):
        return deepcopy(self.raw)
