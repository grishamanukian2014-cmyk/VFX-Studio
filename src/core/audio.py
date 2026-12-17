"""Persisted generated sound, assembled on the same clock as RGB chunks."""
from pathlib import Path
import hashlib
import os
import subprocess
import wave


def validate_chunk_audio(directory, chunk, checksums=True):
    sound = chunk.get('audio')
    if sound is None: return
    expected = f"chunk-{chunk['ordinal']:06d}.pcm"
    if sound.get('file')!=expected or sound.get('channels') not in (1,2) or sound.get('sample_rate') not in (16000,24000,32000,44100,48000):
        raise ValueError('Invalid checkpoint audio metadata')
    size = sound.get('bytes')
    if type(size) is not int or size<=0 or size%(2*sound['channels']):
        raise ValueError('Invalid checkpoint audio length')
    path = Path(directory)/expected
    if path.stat().st_size!=size: raise ValueError('Checkpoint audio is truncated')
    if checksums and hashlib.sha256(path.read_bytes()).hexdigest()!=sound.get('sha256'):
        raise ValueError('Checkpoint audio checksum mismatch')


def mux_checkpoint_audio(output, checkpoint):
    manifest = checkpoint.manifest
    chunks = manifest['chunks']
    if not chunks or not any('audio' in chunk for chunk in chunks): return
    if not all('audio' in chunk for chunk in chunks):
        raise ValueError('Generated chunks have inconsistent sound')
    sound = chunks[0]['audio']
    sample_rate,channels = sound['sample_rate'],sound['channels']
    wav_path = output.with_suffix('.sound.partial.wav')
    target = output.with_name(output.stem+'.mux.partial.mp4')
    timeline = manifest['timeline']
    try:
        with wave.open(str(wav_path),'wb') as stream:
            stream.setnchannels(channels)
            stream.setsampwidth(2)
            stream.setframerate(sample_rate)
            for chunk,part in zip(chunks,timeline['windows']):
                validate_chunk_audio(checkpoint.directory,chunk)
                if (chunk['audio']['sample_rate'],chunk['audio']['channels'])!=(sample_rate,channels):
                    raise ValueError('Generated chunks have different sound formats')
                skip = round(sample_rate/timeline['fps']) if chunk['ordinal']>1 else 0
                first = part['start']+int(chunk['ordinal']>1)
                samples = round((part['start']+part['count'])*sample_rate/timeline['fps'])-round(first*sample_rate/timeline['fps'])
                data = (checkpoint.directory/chunk['audio']['file']).read_bytes()
                data = data[skip*channels*2:(skip+samples)*channels*2]
                deficit = samples*channels*2-len(data)
                if deficit>channels*4: raise ValueError('Generated chunk sound is too short')
                stream.writeframesraw(data+bytes(deficit))
        _mux_wave(output,wav_path,target,timeline['total_frames']/timeline['fps'])
    finally:
        wav_path.unlink(missing_ok=True)
        target.unlink(missing_ok=True)


def _mux_wave(output,wav_path,target,duration):
    import imageio_ffmpeg
    args = [imageio_ffmpeg.get_ffmpeg_exe(),'-nostdin','-n','-v','error','-i',str(output),
            '-i',str(wav_path),'-map','0:v:0','-map','1:a:0','-c:v','copy','-c:a','aac',
            '-t',str(duration),'-movflags','+faststart',str(target)]
    result = subprocess.run(args,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=600,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
    if result.returncode: raise RuntimeError('Audio mux failed: '+result.stderr.decode(errors='replace')[-1000:])
    target.replace(output)


def mux_clip_audio(output,directory,manifest,ordinal):
    """A committed clip can be watched with its real generated sound immediately."""
    chunk = manifest['chunks'][ordinal-1]
    if not chunk.get('audio'): return
    validate_chunk_audio(directory,chunk)
    sound = chunk['audio']
    rate,channels = sound['sample_rate'],sound['channels']
    fps = manifest['timeline']['fps']
    part = manifest['timeline']['windows'][ordinal-1]
    skip = round(rate/fps) if ordinal>1 else 0
    samples = round((part['count']-int(ordinal>1))*rate/fps)
    data = (Path(directory)/sound['file']).read_bytes()[skip*channels*2:(skip+samples)*channels*2]
    deficit = samples*channels*2-len(data)
    if deficit>channels*4: raise ValueError('Generated clip sound is too short')
    wav_path = output.with_suffix('.sound.partial.wav')
    target = output.with_name(output.stem+'.mux.partial.mp4')
    try:
        with wave.open(str(wav_path),'wb') as stream:
            stream.setnchannels(channels); stream.setsampwidth(2); stream.setframerate(rate)
            stream.writeframes(data+bytes(deficit))
        _mux_wave(output,wav_path,target,(part['count']-int(ordinal>1))/fps)
    finally:
        wav_path.unlink(missing_ok=True); target.unlink(missing_ok=True)
