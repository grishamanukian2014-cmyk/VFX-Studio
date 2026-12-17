"""Real bundled FFmpeg tests. No AI weights or inference required."""
import asyncio
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import cv2
import imageio_ffmpeg
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from core.video_editor import EditSettings,command,inspect_video
from core.assets import AssetStore
from core.edit_jobs import EditJobs
from core.configuration import save_json


FFMPEG=imageio_ffmpeg.get_ffmpeg_exe()


class EditorTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.root=Path(self.temp.name)/'Монтаж'; self.root.mkdir()
        self.source=self.root/'видео.mp4'
        subprocess.run([FFMPEG,'-v','error','-f','lavfi','-i','testsrc2=size=128x96:rate=24:duration=2',
            '-f','lavfi','-i','sine=frequency=440:sample_rate=16000:duration=2','-c:v','libx264','-threads','2',
            '-c:a','aac','-shortest',str(self.source)],check=True,capture_output=True)
        self.info=inspect_video(self.source)
        self.assets=AssetStore(self.root/'data')
        item=self.assets.inspect('a'*32,self.source,'видео.mp4','editor_source'); self.assets.add(item)
        self.jobs=EditJobs(self.root,self.assets,None)

    async def asyncTearDown(self):
        await self.jobs.close(); self.temp.cleanup()

    async def finished(self,ident):
        await asyncio.wait_for(asyncio.shield(self.jobs.task),15)
        return self.jobs.jobs[ident]

    def audio(self,path):
        result=subprocess.run([FFMPEG,'-v','error','-i',str(path),'-map','0:a:0','-f','s16le',
            '-ac','1','-ar','16000','-'],capture_output=True)
        return result.returncode,np.frombuffer(result.stdout,dtype='<i2')

    async def test_real_trim_speed_crop_rotate_and_audio(self):
        original=self.source.read_bytes()
        settings=EditSettings(start=.5,end=1.5,speed=2,crop_left=16,crop_right=16,rotation=90,volume=.5)
        submitted=self.jobs.submit('a'*32,None,settings)
        job=await self.finished(submitted['id'])
        self.assertEqual(job['status'],'completed',job)
        result=Path(self.assets.items[job['id']]['path']); info=inspect_video(result)
        self.assertEqual((info['width'],info['height']),(96,96))
        self.assertAlmostEqual(info['duration'],.5,delta=1/24)
        code,samples=self.audio(result); self.assertEqual(code,0)
        self.assertAlmostEqual(len(samples)/16000,.5,delta=.08)
        _,before=self.audio(self.source)
        rms=lambda data:float(np.sqrt(np.mean(data.astype('float64')**2)))
        self.assertAlmostEqual(rms(samples)/rms(before),.5,delta=.12)
        self.assertEqual(self.source.read_bytes(),original)
        self.assertEqual(job['asset']['role'],'source')
        self.assertNotIn('path',job['asset'])

    async def test_real_resize_slow_motion_muted_output(self):
        settings=EditSettings(start=0,end=.5,speed=.25,long_side=64,fps=12,rotation=90,mute=True)
        job=self.jobs.submit('a'*32,None,settings); job=await self.finished(job['id'])
        self.assertEqual(job['status'],'completed',job)
        path=Path(self.assets.items[job['id']]['path']); info=inspect_video(path)
        self.assertEqual((info['width'],info['height']),(48,64))
        self.assertAlmostEqual(info['duration'],2,delta=1/12)
        self.assertEqual(info['fps'],12)
        code,_=self.audio(path); self.assertNotEqual(code,0)

    async def test_video_without_audio_and_reject_bad_inputs(self):
        silent=self.root/'silent.mp4'
        subprocess.run([FFMPEG,'-v','error','-i',str(self.source),'-an','-c:v','copy',str(silent)],check=True)
        destination=self.root/'silent-edited.mp4'
        subprocess.run(command(silent,destination,EditSettings(speed=4),self.info),check=True,capture_output=True)
        self.assertGreater(inspect_video(destination)['frames'],0)
        for settings in (EditSettings(start=9),EditSettings(start=1,end=.5),EditSettings(speed=0),
                         EditSettings(crop_left=128),EditSettings(rotation=45),EditSettings(fps=.2)):
            with self.assertRaises(ValueError): self.jobs.submit('a'*32,None,settings)
        with self.assertRaises(ValueError): self.jobs.submit(str(self.source),None,EditSettings())
        with self.assertRaises(ValueError): command(self.source,self.source,EditSettings(),self.info)

    async def test_cancel_export_and_restart_cleanup(self):
        job=self.jobs.submit('a'*32,None,EditSettings(speed=.25))
        self.jobs.cancel(job['id'])
        await asyncio.gather(self.jobs.task,return_exceptions=True)
        self.assertEqual(self.jobs.jobs[job['id']]['status'],'cancelled')
        self.assertNotIn(job['id'],self.assets.items)
        await self.jobs.close()
        ident='b'*32
        (self.assets.folder/(ident+'.partial.mp4')).write_bytes(b'incomplete')
        save_json(self.root/'edit-jobs'/(ident+'.json'),{'id':ident,'status':'running'})
        restored=EditJobs(self.root,self.assets,None)
        self.assertEqual(restored.jobs[ident]['status'],'failed')
        self.assertFalse((self.assets.folder/(ident+'.partial.mp4')).exists())
        await restored.close()

    async def test_running_export_cancellation_waits_for_ffmpeg(self):
        def realtime(*args):
            argv=command(*args); index=argv.index('-i'); argv[index:index]=['-re']; return argv
        with patch('core.edit_jobs.command',realtime):
            job=self.jobs.submit('a'*32,None,EditSettings(speed=.25))
            with self.assertRaisesRegex(ValueError,'уже выполняется'):
                self.jobs.submit('a'*32,None,EditSettings())
            await asyncio.sleep(.15)
            self.jobs.cancel(job['id'])
            await asyncio.wait_for(self.jobs.task,5)
        self.assertEqual(self.jobs.jobs[job['id']]['status'],'cancelled')
        self.assertFalse((self.assets.folder/(job['id']+'.partial.mp4')).exists())
        self.assertTrue(self.source.exists())


if __name__=='__main__': unittest.main()
