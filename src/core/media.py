"""Model-independent decoding and timeline alignment for the engine."""
from pathlib import Path
from .model_adapter import Frame, Video


def read_video(path: Path, width: int, height: int, count: int, fps: float, *, mask=False, black_generates=False, start_frame=0) -> Video:
    import cv2
    import numpy as np
    cap = cv2.VideoCapture(str(path))
    try:
        source_fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not np.isfinite(source_fps) or source_fps <= 0:
            raise ValueError(f'Cannot decode video: {path}')
        output = []
        # Decode sequentially, selecting nearest frames; reject short clips rather than freeze the last frame.
        first = int(start_frame * source_fps / fps + .5)
        if first: cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        source_index, current = first-1, None
        for target in range(start_frame,start_frame+count):
            wanted = int(target * source_fps / fps + .5)
            while source_index < wanted:
                ok, current = cap.read()
                if not ok:
                    raise ValueError(f'Input ends before output frame {target}: {path}')
                source_index += 1
            ih, iw = current.shape[:2]
            scale = min(width/iw, height/ih)
            rw, rh = max(1, min(width, round(iw*scale))), max(1, min(height, round(ih*scale)))
            image = cv2.resize(current, (rw, rh), interpolation=cv2.INTER_NEAREST if mask else cv2.INTER_AREA)
            # Preserve geometry. Padding is neutral video, or a generated region in either mask polarity.
            fill = (0 if black_generates else 255) if mask else 128
            resized = np.full((height, width, 3), fill, dtype='uint8')
            left, top = (width-rw)//2, (height-rh)//2
            resized[top:top+rh, left:left+rw] = image
            if mask:
                pixels = (cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY) >= 128).astype('uint8') * 255
                if black_generates:
                    pixels = 255 - pixels
            else:
                pixels = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            output.append(Frame(width, height, pixels.tobytes(), 'L' if mask else 'RGB'))
        return Video(tuple(output), fps)
    finally:
        cap.release()


def read_reference(path: Path) -> Frame:
    import cv2
    import numpy as np
    image = cv2.imdecode(np.frombuffer(path.read_bytes(),dtype='uint8'),cv2.IMREAD_COLOR)
    if image is None: raise ValueError(f'Cannot decode reference image: {path}')
    image = cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
    return Frame(image.shape[1],image.shape[0],image.tobytes())


class VideoStreamWriter:
    """Keep one encoder open across windows, without accumulating the video."""
    def __init__(self,path,width,height,fps):
        self.path,self.width,self.height,self.fps = path,width,height,fps
        self.temporary = path.with_name(path.stem+'.partial.mp4')
        self.writer = None
        self.count = 0

    def __enter__(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        return self

    def _open(self):
        import imageio_ffmpeg
        import os
        from fractions import Fraction
        # imageio-ffmpeg 0.6 rounds its default input -r to two decimals.
        # A final input override preserves rates such as 30000/1001.
        rate = str(Fraction(self.fps).limit_denominator(1000000))
        self.writer = imageio_ffmpeg.write_frames(str(self.temporary),(self.width,self.height),
            fps=self.fps,codec='libx264',macro_block_size=1,ffmpeg_timeout=15,
            input_params=['-r',rate] if self.fps!=float(f'{self.fps:.2f}') else [],
            output_params=['-movflags','+faststart','-threads',os.environ.get('VFX_CPU_THREADS','2')])
        self.writer.send(None)

    def append(self,frame):
        if (frame.width,frame.height,frame.mode)!=(self.width,self.height,'RGB'):
            raise ValueError('Unexpected output frame format')
        if self.writer is None: self._open()
        self.writer.send(frame.pixels)
        self.count+=1

    def __exit__(self,exc_type,exc,tb):
        try:
            if self.writer is not None:
                try: self.writer.close()
                except Exception:
                    if exc_type is None: raise
            if exc_type is None:
                if not self.count: raise RuntimeError('No output frames were generated')
                import cv2
                capture = cv2.VideoCapture(str(self.temporary))
                try:
                    ok,_ = capture.read()
                    if not ok or int(capture.get(cv2.CAP_PROP_FRAME_COUNT))!=self.count:
                        raise RuntimeError('Encoder did not produce the complete video')
                finally: capture.release()
                self.temporary.replace(self.path)
        finally:
            self.temporary.unlink(missing_ok=True)


def write_video(video: Video, path: Path):
    import imageio.v2 as imageio
    import numpy as np
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + '.partial.mp4')
    try:
        with imageio.get_writer(str(temporary), fps=video.fps, codec='libx264', macro_block_size=1) as writer:
            for frame in video.frames:
                writer.append_data(np.frombuffer(frame.pixels, dtype='uint8').reshape(frame.height, frame.width, 3))
        temporary.replace(path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
