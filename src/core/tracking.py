"""Portable 2D tracking attachments. These are not model conditioning inputs."""
import json
import math

MAX_TRACKING_BYTES = 20 * 1024 * 1024
MAX_TRACKS = 1000
MAX_POINTS = 200000
FRAME_LIMIT = 1048574


def _reject_constant(_value):
    raise ValueError('Non-finite JSON number')


def _integer(value, label, minimum, maximum):
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise ValueError(f'{label}: нужно целое число {minimum}–{maximum}.')
    return value


def _text(value, label, limit, *, empty=False):
    if not isinstance(value, str) or len(value) > limit or (not empty and not value.strip()):
        raise ValueError(f'{label}: некорректный текст.')
    return value


def _keys(value, allowed, required, label):
    if not isinstance(value, dict) or not required <= value.keys() or value.keys()-allowed:
        raise ValueError(f'{label}: неверные поля формата трекинга.')


def parse_tracking(data: bytes):
    if not data or len(data) > MAX_TRACKING_BYTES:
        raise ValueError('JSON трекинга должен быть меньше 20 МБ.')
    try:
        value = json.loads(data.decode('utf-8-sig'), parse_constant=_reject_constant)
    except (UnicodeError, json.JSONDecodeError, ValueError, RecursionError) as exc:
        raise ValueError('Не удалось прочитать JSON трекинга.') from exc
    required = {'format','version','width','height','fps','frame_start','frame_end','coordinates','tracks'}
    _keys(value, required | {'source_name','source_frame_start'}, required, 'Документ')
    if value['format'] != 'vfx-studio-tracking' or type(value['version']) is not int or value['version'] != 1:
        raise ValueError('Нужен формат vfx-studio-tracking версии 1.')
    if value['coordinates'] != 'normalized_top_left':
        raise ValueError('Координаты должны быть normalized_top_left.')
    width = _integer(value['width'],'Ширина',1,16384)
    height = _integer(value['height'],'Высота',1,16384)
    first = _integer(value['frame_start'],'Начальный кадр',-FRAME_LIMIT,FRAME_LIMIT)
    last = _integer(value['frame_end'],'Конечный кадр',first,FRAME_LIMIT)
    fps = value['fps']
    if isinstance(fps,bool) or not isinstance(fps,(float,int)) or not 0 < fps <= 240 or not math.isfinite(fps):
        raise ValueError('FPS трекинга должен быть конечным числом 0–240.')
    result = dict(format='vfx-studio-tracking',version=1,width=width,height=height,fps=float(fps),
                  frame_start=first,frame_end=last,coordinates='normalized_top_left')
    if 'source_name' in value:
        result['source_name'] = _text(value['source_name'],'Имя исходника',512,empty=True)
    if 'source_frame_start' in value:
        result['source_frame_start'] = _integer(value['source_frame_start'],'Первый кадр исходника',-FRAME_LIMIT,FRAME_LIMIT)
    tracks = value['tracks']
    if not isinstance(tracks,list) or not 0 < len(tracks) <= MAX_TRACKS:
        raise ValueError('Нужно от 1 до 1000 треков.')
    seen_ids, output, count = set(), [], 0
    for track in tracks:
        _keys(track,{'id','name','points'},{'id','name','points'},'Трек')
        ident = _text(track['id'],'ID трека',128)
        if ident in seen_ids: raise ValueError('ID треков должны быть уникальными.')
        seen_ids.add(ident)
        name = _text(track['name'],'Имя трека',256)
        points = track['points']
        if not isinstance(points,list) or not points: raise ValueError('У трека нет точек.')
        count += len(points)
        if count > MAX_POINTS: raise ValueError('Допускается не больше 200000 точек.')
        seen_frames, samples = set(), []
        for point in points:
            _keys(point,{'frame','x','y'},{'frame','x','y'},'Точка')
            frame = _integer(point['frame'],'Кадр точки',first,last)
            if frame in seen_frames: raise ValueError('У трека две точки на одном кадре.')
            seen_frames.add(frame)
            for coordinate in ('x','y'):
                number = point[coordinate]
                if isinstance(number,bool) or not isinstance(number,(int,float)) or not 0 <= number <= 1 or not math.isfinite(number):
                    raise ValueError('Координаты точек должны быть конечными числами от 0 до 1.')
            samples.append(dict(frame=frame,x=float(point['x']),y=float(point['y'])))
        output.append(dict(id=ident,name=name,points=sorted(samples,key=lambda point:point['frame'])))
    result['tracks'] = output
    return result


def tracking_metadata(document):
    first,last = document['frame_start'],document['frame_end']
    return {key:document[key] for key in ('width','height','fps','frame_start','frame_end')} | {
        'frames':last-first+1,'duration':(last-first+1)/document['fps'],
        'track_count':len(document['tracks']),
        'point_count':sum(len(track['points']) for track in document['tracks']),
        'source_name':document.get('source_name',''),
        'source_frame_start':document.get('source_frame_start',first)}
