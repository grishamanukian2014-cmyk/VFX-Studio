"""CPU Canny preprocessing, independent of the video generation backend."""
from dataclasses import dataclass
import math
from pathlib import Path


@dataclass(frozen=True)
class CannySettings:
    low: float = 100
    high: float = 200
    blur: int = 5
    sigma: float = 1.0
    aperture: int = 3
    l2: bool = True
    contrast: float = 1.0
    brightness: int = 0
    clahe: bool = False
    clahe_clip: float = 2.0
    thickness: int = 1
    close_gaps: int = 0
    invert: bool = False
    long_side: int = 0
    fps: float = 0
    start: float = 0
    end: float | None = None

    def validate(self):
        for key, lo, hi in (('low',0,2040),('high',0,2040),('sigma',0,10),('contrast',.1,4),
                            ('brightness',-100,100),('clahe_clip',1,10),('fps',0,120),('start',0,86400)):
            value = getattr(self,key)
            if not math.isfinite(value) or not lo <= value <= hi: raise ValueError('Недопустимое значение: '+key)
        if self.low > self.high: raise ValueError('Нижний порог должен быть не выше верхнего.')
        if self.blur not in (0, *range(1,32,2)): raise ValueError('Сглаживание: 0 или нечётное число от 1 до 31.')
        if self.aperture not in (3,5,7): raise ValueError('Размер Sobel: 3, 5 или 7.')
        if self.thickness not in range(1,10) or self.close_gaps not in range(6): raise ValueError('Недопустимая толщина/замыкание линий.')
        if self.long_side != 0 and not 64 <= self.long_side <= 3840: raise ValueError('Размер: 0 (исходный) либо 64–3840.')
        if self.fps != 0 and self.fps < 1: raise ValueError('FPS: 0 (исходный) либо 1–120.')
        if self.end is not None and (not math.isfinite(self.end) or not self.start < self.end <= 86400):
            raise ValueError('Конец фрагмента должен быть позже начала.')


def geometry(width, height, long_side):
    scale = min(1, long_side/max(width,height)) if long_side else 1
    # H.264 yuv420p needs even dimensions. Preserve geometry with at most 1px border.
    w,h = max(1,round(width*scale)),max(1,round(height*scale))
    return w,h,w+w%2,h+h%2


def render_frame(frame, settings):
    import cv2
    import numpy as np
    s = settings
    h,w = frame.shape[:2]
    rw,rh,ow,oh = geometry(w,h,s.long_side)
    source = cv2.resize(frame,(rw,rh),interpolation=cv2.INTER_AREA) if (w,h)!=(rw,rh) else frame
    gray = cv2.cvtColor(source,cv2.COLOR_BGR2GRAY)
    gray = np.clip(gray.astype(np.float32)*s.contrast+s.brightness,0,255).astype('uint8')
    if s.clahe: gray = cv2.createCLAHE(clipLimit=s.clahe_clip,tileGridSize=(8,8)).apply(gray)
    if s.blur > 1: gray = cv2.GaussianBlur(gray,(s.blur,s.blur),s.sigma)
    edges = cv2.Canny(gray,s.low,s.high,apertureSize=s.aperture,L2gradient=s.l2)
    if s.close_gaps:
        edges = cv2.morphologyEx(edges,cv2.MORPH_CLOSE,np.ones((3,3),'uint8'),iterations=s.close_gaps)
    if s.thickness > 1: edges = cv2.dilate(edges,np.ones((s.thickness,s.thickness),'uint8'))
    if s.invert: edges = 255-edges
    if (rw,rh)!=(ow,oh):
        source = cv2.copyMakeBorder(source,0,oh-rh,0,ow-rw,cv2.BORDER_CONSTANT,value=(128,128,128))
        edges = cv2.copyMakeBorder(edges,0,oh-rh,0,ow-rw,cv2.BORDER_CONSTANT,value=255 if s.invert else 0)
    return source,edges


def preview(path: Path, settings: CannySettings, frame_index: int):
    import base64
    import cv2
    settings.validate()
    cap = cv2.VideoCapture(str(path))
    try:
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not 0 <= frame_index < count: raise ValueError('Кадр за пределами видео.')
        cap.set(cv2.CAP_PROP_POS_FRAMES,frame_index)
        ok,frame = cap.read()
        if not ok: raise ValueError('Не удалось прочитать кадр.')
    finally: cap.release()
    source,edges = render_frame(frame,settings)
    def png(image):
        h,w = image.shape[:2]
        if max(h,w)>960: image = cv2.resize(image,(round(w*960/max(h,w)),round(h*960/max(h,w))))
        ok,data = cv2.imencode('.png',image)
        if not ok: raise ValueError('Не удалось создать предпросмотр.')
        return 'data:image/png;base64,'+base64.b64encode(data).decode('ascii')
    return {'source':png(source),'edges':png(edges),'width':edges.shape[1],'height':edges.shape[0], 'frame':frame_index}


class ProcessingCancelled(Exception): pass


def process_video(path: Path, output: Path, settings: CannySettings, cancel, progress=lambda done,total:None):
    import cv2
    import imageio_ffmpeg
    settings.validate()
    cap = cv2.VideoCapture(str(path))
    writer = None
    try:
        source_fps,count = cap.get(cv2.CAP_PROP_FPS),int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or not math.isfinite(source_fps) or source_fps<=0 or count<1:
            raise ValueError('Не удалось прочитать видео.')
        end = min(count/source_fps,settings.end if settings.end is not None else count/source_fps)
        if settings.start>=end: raise ValueError('Начало фрагмента за пределами видео.')
        fps = settings.fps or source_fps
        total = max(1,math.ceil((end-settings.start)*fps-1e-8))
        if total>100000: raise ValueError('Выберите более короткий фрагмент (до 100 000 кадров).')
        first = min(count-1,math.floor(settings.start*source_fps+1e-7))
        cap.set(cv2.CAP_PROP_POS_FRAMES,first)
        current_index,current = first-1,None
        for index in range(total):
            if cancel.is_set(): raise ProcessingCancelled()
            wanted = min(count-1,math.floor((settings.start+index/fps)*source_fps+1e-7))
            while current_index<wanted:
                if cancel.is_set(): raise ProcessingCancelled()
                ok,current = cap.read()
                if not ok: raise ValueError('Видео оборвалось при декодировании.')
                current_index+=1
            _,edges = render_frame(current,settings)
            if writer is None:
                writer = imageio_ffmpeg.write_frames(str(output),(edges.shape[1],edges.shape[0]),
                    pix_fmt_in='gray',fps=fps,codec='libx264',macro_block_size=1,
                    output_params=['-crf','12','-preset','fast','-movflags','+faststart','-threads','2'],
                    ffmpeg_log_level='error',ffmpeg_timeout=10)
                writer.send(None)
            writer.send(edges.tobytes())
            progress(index+1,total)
        writer.close(); writer = None
        if cancel.is_set(): raise ProcessingCancelled()
        # The encoder may fail when closing; confirm a complete decodable output.
        check = cv2.VideoCapture(str(output))
        try:
            valid,frame = check.read()
            if not valid or int(check.get(cv2.CAP_PROP_FRAME_COUNT))!=total:
                raise ValueError('Не удалось сохранить полное видео контуров.')
        finally: check.release()
    finally:
        cap.release()
        if writer is not None: writer.close()
