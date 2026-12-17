"""Read actual MovieClip markers; no tracking solve or interpolation."""
import hashlib
import json
import math
from pathlib import Path


def tracking_document(clip, first, last, *, selected_only=False, source_name=None):
    first, last = int(first), int(last)
    if last < first: raise ValueError('Конечный кадр трекинга должен быть не меньше начального.')
    width, height = tuple(clip.size)[:2]
    fps = float(clip.fps)
    if not 0 < width <= 16384 or not 0 < height <= 16384 or not math.isfinite(fps) or fps <= 0:
        raise ValueError('MovieClip не содержит допустимые размеры или FPS. Загрузите исходное видео в Blender.')
    tracks, points_total = [], 0
    for object_index, obj in enumerate(clip.tracking.objects):
        for track_index, track in enumerate(obj.tracks):
            if selected_only and not track.select: continue
            if getattr(track, 'mute', False): continue
            offset_x, offset_y = map(float, track.offset)
            samples = []
            for marker in track.markers:
                # frame_offset alters footage loading only, not marker data.
                frame = int(marker.frame) + int(clip.frame_start) - 1
                if marker.mute or frame < first or frame > last: continue
                # Blender draws the tracked feature at marker.co + offset;
                # the offset must also participate in the bounds check.
                x, y = float(marker.co[0]) + offset_x, 1 - (float(marker.co[1]) + offset_y)
                if not all(math.isfinite(v) and 0 <= v <= 1 for v in (x, y)): continue
                samples.append({'frame': frame, 'x': x, 'y': y})
            if not samples: continue
            points_total += len(samples)
            if len(tracks) >= 1000 or points_total > 200000:
                raise ValueError('Лимит трекинга: 1000 треков и 200000 точек.')
            key = f'{object_index}\0{obj.name}\0{track_index}\0{track.name}'
            ident = hashlib.sha256(key.encode('utf-8')).hexdigest()[:32]
            tracks.append({'id': ident, 'name': f'{obj.name} / {track.name}'[:256],
                           'points': sorted(samples, key=lambda point: point['frame'])})
    if not tracks:
        raise ValueError('В выбранном диапазоне нет активных точек трекинга. Проверьте MovieClip и выбранные треки.')
    return {'format': 'vfx-studio-tracking', 'version': 1, 'width': int(width), 'height': int(height),
            'fps': fps, 'frame_start': first, 'frame_end': last,
            # The full file's first frame precedes the displayed clip by its
            # footage offset. Marker scene frames themselves remain unchanged.
            'source_frame_start': int(clip.frame_start) - int(clip.frame_offset),
            'coordinates': 'normalized_top_left', 'source_name': str(source_name or Path(clip.filepath).name)[:256],
            'tracks': tracks}


def save_tracking(document, destination):
    payload = json.dumps(document, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf-8')
    if len(payload) > 20 * 1024 * 1024: raise ValueError('Трекинг превышает лимит JSON: 20 МБ.')
    path = Path(destination)
    path.write_bytes(payload)
    return path
