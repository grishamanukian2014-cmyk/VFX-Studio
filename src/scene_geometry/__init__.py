"""Explicit rigid-scene data and CPU projection; never reconstructs 3D from video.

Validation/projection imports only the standard library. Rasterization imports
NumPy on demand and has a separate, bounded CPU work budget.
"""
from .manifest import validate_manifest, mesh_revision, scene_key, matrix_at, camera_at
from .projection import project_points


def render_contours(*args, **kwargs):
    from .renderer import render_contours as render
    return render(*args, **kwargs)


__all__ = ['validate_manifest', 'mesh_revision', 'scene_key', 'matrix_at',
           'camera_at', 'project_points', 'render_contours']
