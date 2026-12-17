"""Committed clip previews and adaptive elapsed-time estimates."""
import math
import time


def timeline_status(job, reader, now=None):
    manifest = reader.manifest()
    if manifest is None:
        return {'parts':[], 'eta_seconds':None, 'status':job['status']}
    now = time.time() if now is None else now
    completed = manifest['completed_chunks']
    per_frame = None
    for key, sample in sorted(job.get('chunk_timings', {}).items(), key=lambda item:int(item[0])):
        duration, frames = sample.get('seconds'), sample.get('frames')
        if isinstance(duration,(int,float)) and math.isfinite(duration) and duration>0 and isinstance(frames,int) and frames>0:
            value = duration/frames
            per_frame = value if per_frame is None else 0.65*value+0.35*per_frame
    parts = []
    remaining = 0 if per_frame is not None else None
    for part in manifest['timeline']['windows']:
        ordinal = part['ordinal']
        done = ordinal <= completed
        active = not done and ordinal == completed+1 and job['status']=='running'
        step = job.get('step',0) if job.get('chunk') == ordinal else 0
        progress = 1 if done else min(0.95,max(0,step)/max(1,job.get('total_steps',1))*0.95) if active else 0
        work_frames = max(part['padded'],job['min_work_frames']) if job.get('min_work_frames') else part['count']
        eta = None if per_frame is None else work_frames*per_frame
        if active and eta is not None:
            elapsed = max(0,now-job.get('current_chunk_started',now))
            eta = max(1,eta-elapsed)
        if done: eta = 0
        if remaining is not None and not done: remaining += eta
        first = part['start']+int(ordinal>1)
        parts.append({'ordinal':ordinal,'first_frame':first,'last_frame':part['start']+part['count']-1,
            'start_seconds':first/manifest['timeline']['fps'],
            'duration':(part['count']-int(ordinal>1))/manifest['timeline']['fps'],
            'status':'completed' if done else 'running' if active else job['status'] if job['status'] in ('failed','cancelled') else 'queued',
            'progress':progress,'eta_seconds':eta,
            'url':f"/api/v1/jobs/{job['id']}/clips/{ordinal}" if done else None})
    return {'parts':parts,'eta_seconds':remaining,'status':job['status'],
            'estimated_from_chunks':len(job.get('chunk_timings',{}))}


def clip_preview(reader, ordinal):
    from .media import VideoStreamWriter
    with reader._lock:
        manifest = reader.manifest()
        if type(ordinal) is not int or manifest is None or not 1 <= ordinal <= manifest['completed_chunks']:
            raise ValueError('Этот отрывок ещё не готов.')
        chunk = manifest['chunks'][ordinal-1]
        path = reader.directory/chunk['file']
        reader._verify(path,chunk)
        output = reader.directory/f'preview-{ordinal:06d}.mp4'
        if output.is_file(): return output
        timeline = manifest['timeline']
        part = timeline['windows'][ordinal-1]
        with VideoStreamWriter(output,timeline['width'],timeline['height'],timeline['fps']) as writer:
            for index in range(part['start']+int(ordinal>1),part['start']+part['count']):
                writer.append(reader.frame(index))
        try:
            from .audio import mux_clip_audio
            mux_clip_audio(output,reader.directory,manifest,ordinal)
        except BaseException:
            output.unlink(missing_ok=True)
            raise
        return output
