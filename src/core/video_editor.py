"""Basic video editing through the bundled FFmpeg, independent of AI backends."""
from dataclasses import dataclass
from fractions import Fraction
import math
from pathlib import Path


@dataclass(frozen=True)
class EditSettings:
    start: float = 0
    end: float | None = None
    speed: float = 1
    long_side: int = 0
    fps: float = 0
    rotation: int = 0
    flip: bool = False
    crop_left: int = 0
    crop_top: int = 0
    crop_right: int = 0
    crop_bottom: int = 0
    mute: bool = False
    volume: float = 1
    crf: int = 18

    def validate(self, info):
        for name,lo,hi in (('start',0,86400),('speed',.25,4),('fps',0,240),('volume',0,3)):
            value=getattr(self,name)
            if not math.isfinite(value) or not lo<=value<=hi: raise ValueError('Недопустимый параметр: '+name)
        if self.end is not None and (not math.isfinite(self.end) or self.end<=self.start):
            raise ValueError('Конец должен быть позже начала.')
        if self.start>=info['duration']: raise ValueError('Начало за пределами видео.')
        if self.fps and self.fps<1: raise ValueError('FPS: 0 (исходный) либо 1–240.')
        if self.rotation not in (0,90,180,270): raise ValueError('Недопустимый поворот.')
        if type(self.long_side) is not int or (self.long_side!=0 and not 64<=self.long_side<=3840):
            raise ValueError('Длинная сторона: 0 либо 64–3840 пикселей.')
        if type(self.crf) is not int or not 12<=self.crf<=30: raise ValueError('Качество CRF: 12–30.')
        if any(type(getattr(self,key)) is not int or getattr(self,key)<0
               for key in ('crop_left','crop_top','crop_right','crop_bottom')):
            raise ValueError('Кадрирование задаётся целым числом пикселей от каждой стороны.')
        if info['width']-self.crop_left-self.crop_right<2 or info['height']-self.crop_top-self.crop_bottom<2:
            raise ValueError('Кадрирование удаляет всё изображение. Оставьте минимум 2 × 2 пикселя.')

    def duration(self,info):
        return (min(self.end or info['duration'],info['duration'])-self.start)/self.speed


def inspect_video(path):
    import cv2
    cap=cv2.VideoCapture(str(path))
    try:
        ok,frame=cap.read()
        fps,count=cap.get(cv2.CAP_PROP_FPS),cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if not ok or not math.isfinite(fps) or fps<=0 or not math.isfinite(count) or count<1:
            raise ValueError('Не удалось прочитать видео.')
        return {'width':frame.shape[1],'height':frame.shape[0],'fps':fps,'frames':int(count),'duration':count/fps}
    finally: cap.release()


def filters(settings,info):
    s=settings
    width=info['width']-s.crop_left-s.crop_right
    height=info['height']-s.crop_top-s.crop_bottom
    video=[]
    if any((s.crop_left,s.crop_top,s.crop_right,s.crop_bottom)):
        video.append(f'crop={width}:{height}:{s.crop_left}:{s.crop_top}:exact=1')
    if s.rotation==90: video.append('transpose=clock'); width,height=height,width
    elif s.rotation==270: video.append('transpose=cclock'); width,height=height,width
    elif s.rotation==180: video.extend(['hflip','vflip'])
    if s.flip: video.append('hflip')
    if s.long_side:
        factor=min(1,s.long_side/max(width,height))
        width,height=max(2,round(width*factor)),max(2,round(height*factor))
        video.append(f'scale={width}:{height}:flags=lanczos')
    video.extend(['pad=ceil(iw/2)*2:ceil(ih/2)*2','setsar=1',f'setpts=(PTS-STARTPTS)/{s.speed}'])
    # Chain atempo factors in [0.5,2] to avoid sample skipping above 2x.
    audio=['asetpts=PTS-STARTPTS']; speed=s.speed
    while speed>2: audio.append('atempo=2'); speed/=2
    while speed<.5: audio.append('atempo=0.5'); speed/=.5
    audio.extend([f'atempo={speed}',f'volume={s.volume}'])
    return ','.join(video),','.join(audio)


def command(path: Path, output: Path, settings: EditSettings, info):
    import imageio_ffmpeg
    s=settings; s.validate(info)
    if path.resolve()==output.resolve() or output.exists(): raise ValueError('Выберите новый файл для экспорта.')
    video,audio=filters(s,info)
    duration=min(s.end or info['duration'],info['duration'])-s.start
    args=[imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-nostdin','-n','-loglevel','error',
        '-progress','pipe:1','-nostats','-ss',str(s.start),'-t',str(duration),'-threads','2',
        '-i',str(path.resolve()),'-map','0:v:0','-vf',video,'-filter_threads','2',
        '-r',str(Fraction(s.fps or info['fps']).limit_denominator(1000000)),
        '-fps_mode','cfr','-c:v','libx264','-preset','fast','-crf',str(s.crf),'-pix_fmt','yuv420p','-threads','2']
    if s.mute: args+=['-an']
    else: args+=['-map','0:a:0?','-af',audio,'-c:a','aac','-b:a','192k']
    return args+['-map_metadata','-1','-map_chapters','-1','-movflags','+faststart',str(output.resolve())]
