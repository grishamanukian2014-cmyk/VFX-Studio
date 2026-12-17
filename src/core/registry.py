"""Explicit backend registration; HTTP clients cannot import arbitrary Python code."""
from typing import Protocol
from .model_adapter import VFXModelAdapter


class BackendPlugin(Protocol):
    def describe(self) -> dict: ...
    def validate(self, spec: dict, config: dict) -> None: ...
    def status(self, config: dict) -> dict: ...
    def create(self, config: dict, options: dict) -> VFXModelAdapter: ...


class BackendRegistry:
    def __init__(self):
        self._plugins = {}

    def register(self, name: str, plugin: BackendPlugin):
        if name in self._plugins:
            raise ValueError(f'Duplicate provider: {name}')
        self._plugins[name] = plugin

    def get(self, name: str) -> BackendPlugin:
        if name not in self._plugins:
            raise ValueError(f'Unknown backend provider: {name}')
        return self._plugins[name]
