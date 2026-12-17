"""Multi-track edits compiled into an FFmpeg filter graph."""
from dataclasses import dataclass
import math
from pathlib import Path
import os
import subprocess


@dataclass(frozen=True)
class TimelineClip:
    path: str
    start: float
    in_point: float
    out_point: float
    track: int = 0
    volume: float = 1
    mute: bool = False

    @property
    def duration(self):
        return self.out_point-self.in_point


@dataclass(frozen=True)
class TimelineEdit:
    clips: tuple[TimelineClip,...]
    width: int = 1280
    height: int = 720
    fps: float = 24
    crf: int = 18

    def duration(self, info=None):
        return max(clip.start+clip.duration for clip in self.clips)

    def validate(self):
        from .video_editor import inspect_video
        if not 1<=len(self.clips)<=32: raise ValueError('Добавьте от 1 до 32 клипов.')
        if any(type(v) is not int or v<32 or v>3840 or v%2 for v in (self.width,self.height)):
            raise ValueError('Размер монтажа должен быть чётным, от 32 до 3840.')
        if not math.isfinite(self.fps) or not 1<=self.fps<=120 or not 12<=self.crf<=30:
            raise ValueError('Недопустимый FPS или CRF.')
        metadata = {}
        for clip in self.clips:
            if not all(math.isfinite(v) for v in (clip.start,clip.in_point,clip.out_point,clip.volume)):
                raise ValueError('Некорректные параметры клипа.')
            if not 0<=clip.start<=21600 or not 0<=clip.in_point<clip.out_point or not 0<=clip.volume<=3:
                raise ValueError('Недопустимые границы или громкость клипа.')
            if type(clip.track) is not int or not 0<=clip.track<=3: raise ValueError('Доступны дорожки V1–V4.')
            if clip.path not in metadata: metadata[clip.path] = inspect_video(Path(clip.path))
            if clip.out_point>metadata[clip.path]['duration']+1e-5:
                raise ValueError('Конец клипа выходит за исходное видео.')
        if self.duration()>21600: raise ValueError('Монтаж ограничен 6 часами.')


def has_audio(path, ffmpeg):
    result = subprocess.run([ffmpeg,'-nostdin','-hide_banner','-i',str(path)],
        stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=30,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
    return b'Audio:' in result.stderr


def command(settings, output):
    import imageio_ffmpeg
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    duration = settings.duration()
    if output.exists(): raise ValueError('Результат монтажа уже существует.')
    args = [ffmpeg,'-hide_banner','-nostdin','-n','-v','error','-progress','pipe:1','-nostats',
            '-f','lavfi','-i',f'color=c=black:s={settings.width}x{settings.height}:r={settings.fps}:d={duration}']
    clips = sorted(enumerate(settings.clips),key=lambda item:(item[1].track,item[1].start,item[0]))
    for _,clip in clips: args += ['-threads','2','-i',clip.path]
    filters,previous,sounds = ['[0:v]setpts=PTS-STARTPTS[base]'],'base',[]
    audio_cache = {}
    for index,(_,clip) in enumerate(clips,1):
        label,combined = f'clip{index}',f'layer{index}'
        filters.append(f'[{index}:v]trim=start={clip.in_point}:end={clip.out_point},'
            f'setpts=PTS-STARTPTS+{clip.start}/TB,fps={settings.fps},'
            f'scale={settings.width}:{settings.height}:force_original_aspect_ratio=decrease,'
            f'pad={settings.width}:{settings.height}:(ow-iw)/2:(oh-ih)/2,setsar=1[{label}]')
        filters.append(f'[{previous}][{label}]overlay=eof_action=pass:repeatlast=0:'
            f"enable='gte(t,{clip.start})*lt(t,{clip.start+clip.duration})'[{combined}]")
        previous = combined
        if clip.path not in audio_cache: audio_cache[clip.path] = has_audio(clip.path,ffmpeg)
        if not clip.mute and clip.volume and audio_cache[clip.path]:
            sound = f'sound{index}'
            filters.append(f'[{index}:a]atrim=start={clip.in_point}:end={clip.out_point},'
                f'asetpts=PTS-STARTPTS,volume={clip.volume},adelay={round(clip.start*1000)}:all=1[{sound}]')
            sounds.append(f'[{sound}]')
    filters.append(''.join(sounds)+f'amix=inputs={len(sounds)}:normalize=0,alimiter=limit=0.95:latency=1,'
        f'apad,atrim=duration={duration}[audio]' if sounds else
        f'anullsrc=r=48000:cl=stereo,atrim=duration={duration}[audio]')
    return args+['-filter_complex_threads','2','-filter_complex',';'.join(filters),
        '-map',f'[{previous}]','-map','[audio]','-t',str(duration),'-c:v','libx264',
        '-preset','fast','-crf',str(settings.crf),'-pix_fmt','yuv420p',
        '-c:a','aac','-b:a','192k','-threads','2','-movflags','+faststart',str(output)]
