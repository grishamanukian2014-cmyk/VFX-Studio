"""Real FFmpeg and checkpoint checks. Tiny generated media here are test fixtures."""
import json
import sys
from pathlib import Path
import subprocess
import tempfile
import unittest
import cv2
import numpy as np
import imageio_ffmpeg
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from core.nle import TimelineClip,TimelineEdit,command
from core.model_adapter import Audio,Frame
from core.generation_checkpoint import GenerationCheckpoint,validate_resume
from core.progressive import ProgressiveResult
from core.render_timeline import timeline_status,clip_preview
from core.media import VideoStreamWriter
from core.audio import mux_checkpoint_audio


class StudioWorkflowTests(unittest.TestCase):
    def test_multitrack_trim_overlay_and_gap_are_exported(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for name,color in [('red',(0,0,240)),('blue',(240,0,0))]:
                writer=cv2.VideoWriter(str(root/(name+'.avi')),cv2.VideoWriter_fourcc(*'FFV1'),10,(32,32))
                self.assertTrue(writer.isOpened())
                for _ in range(20): writer.write(np.full((32,32,3),color,dtype='uint8'))
                writer.release()
            settings=TimelineEdit((TimelineClip(str(root/'red.avi'),0,0,2),
                TimelineClip(str(root/'blue.avi'),1,0,1,track=1),
                TimelineClip(str(root/'red.avi'),3,0,1)),32,32,10)
            settings.validate()
            output=root/'montage.mp4'
            process=subprocess.run(command(settings,output),capture_output=True,timeout=30)
            self.assertEqual(process.returncode,0,process.stderr.decode(errors='replace'))
            cap=cv2.VideoCapture(str(output))
            self.assertEqual(cap.get(cv2.CAP_PROP_FRAME_COUNT),40)
            for frame,expected in [(5,'red'),(15,'blue'),(25,'black'),(35,'red')]:
                cap.set(cv2.CAP_PROP_POS_FRAMES,frame)
                ok,image=cap.read(); self.assertTrue(ok)
                blue,green,red=image.mean(axis=(0,1))
                if expected=='red': self.assertGreater(red,200); self.assertLess(blue,30)
                elif expected=='blue': self.assertGreater(blue,200); self.assertLess(red,30)
                else: self.assertLess(max(red,green,blue),10)
            cap.release()

    def test_committed_parts_preview_eta_audio_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)/'result.mp4'
            spec={'prompt':'fixture','width':32,'height':32,'frames':13,'fps':24,'steps':2,
                  'guidance':1,'seed':1,'inputs':{}}
            backend={'provider':'fixture','config':{}}
            capabilities={'default_chunk_frames':5,'frame_multiple':4,'frame_offset':1}
            checkpoint=GenerationCheckpoint(output,spec,backend,capabilities)
            frame=Frame(32,32,bytes([150])*32*32*3)
            sound=Audio(32000,2,bytes(round(5/24*32000)*4))
            checkpoint.commit(1,[frame]*5,'fixture',sound)
            reader=ProgressiveResult(output)
            job={'id':'a'*32,'status':'running','chunk':2,'step':1,'total_steps':2,
                 'current_chunk_started':100,'chunk_timings':{'1':{'seconds':10,'frames':5}}}
            state=timeline_status(job,reader,now=102)
            self.assertEqual(len(state['parts']),3)
            self.assertEqual(state['parts'][0]['status'],'completed')
            self.assertEqual(state['parts'][1]['status'],'running')
            self.assertEqual(state['parts'][2]['status'],'queued')
            self.assertEqual(state['eta_seconds'],18)
            job['min_work_frames']=124
            padded_state=timeline_status(job,reader,now=102)
            self.assertEqual(padded_state['eta_seconds'],494)
            job.pop('min_work_frames')
            job['chunk']=1
            self.assertEqual(timeline_status(job,reader,now=102)['parts'][1]['progress'],0)
            job['chunk']=2
            preview=clip_preview(reader,1)
            cap=cv2.VideoCapture(str(preview))
            self.assertEqual(cap.get(cv2.CAP_PROP_FRAME_COUNT),5);cap.release()
            probe=subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-i',str(preview)],capture_output=True)
            self.assertIn(b'Audio:',probe.stderr)
            with self.assertRaises(ValueError): clip_preview(reader,2)
            checkpoint.commit(2,[frame]*5,'fixture',sound)
            checkpoint.commit(3,[frame]*5,'fixture',sound)
            with VideoStreamWriter(output,32,32,24) as writer:
                for _ in range(13): writer.append(frame)
            mux_checkpoint_audio(output,checkpoint)
            probe=subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-i',str(output)],capture_output=True)
            self.assertIn(b'Audio:',probe.stderr)
            validate_resume(output,spec,backend,capabilities)
            path=checkpoint.directory/'chunk-000001.pcm'
            path.write_bytes(b'corrupt')
            with self.assertRaises(ValueError): validate_resume(output,spec,backend,capabilities)


if __name__=='__main__': unittest.main()
