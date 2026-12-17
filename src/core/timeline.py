"""Bounded overlapping windows; output length is independent of model alignment."""
from dataclasses import dataclass


def aligned_count(count, multiple=4, offset=1):
    if any(type(v) is not int for v in (count,multiple,offset)) or count < 1 or multiple < 1 or not 1 <= offset <= multiple:
        raise ValueError('Invalid frame count or temporal alignment')
    return max(offset, ((count-offset+multiple-1)//multiple)*multiple+offset)


def window_capacity(spec, backend, capabilities):
    """Bound native windows by both model capacity and requested duration."""
    import math
    capacity = backend['config'].get('chunk_frames', capabilities.get('default_chunk_frames', 17))
    if 'chunk_seconds' not in spec:
        return capacity  # Preserve requests and checkpoints created before the clip-duration setting.
    seconds = spec['chunk_seconds']
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or not 0 < seconds <= 10:
        raise ValueError('Длительность части должна быть больше 0 и не больше 10 секунд.')
    multiple = capabilities.get('frame_multiple', 1)
    offset = capabilities.get('frame_offset', 1)
    limit = min(capacity, math.floor(seconds * spec['fps'] + 1e-7))
    capacity = ((limit - offset) // multiple) * multiple + offset
    if capacity < 2:
        raise ValueError('Длительность части слишком мала для FPS и временного выравнивания модели.')
    return capacity


@dataclass(frozen=True)
class Window:
    start: int
    count: int
    padded: int
    final: bool


def windows(total, capacity, multiple=4, offset=1):
    if any(type(v) is not int for v in (total,capacity)) or total < 1 or capacity < 2 or aligned_count(capacity,multiple,offset) != capacity:
        raise ValueError('Invalid video window size')
    start = 0
    while True:
        count = min(capacity,total-start)
        final = start+count == total
        yield Window(start,count,aligned_count(count,multiple,offset),final)
        if final: break
        start += count-1  # One generated frame conditions the next window.


def window_count(total,capacity):
    return max(1,(max(0,total-capacity)+capacity-2)//(capacity-1)+1)
