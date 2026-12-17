"""Composition root: the only generic entry point that knows concrete providers."""
from core.registry import BackendRegistry


def create_registry():
    from models.vace_skyreels.plugin import VaceSkyreelsPlugin
    registry = BackendRegistry()
    registry.register('vace_skyreels', VaceSkyreelsPlugin())
    from models.minimax_h3.plugin import MiniMaxH3Plugin
    registry.register('minimax_h3', MiniMaxH3Plugin())
    return registry
