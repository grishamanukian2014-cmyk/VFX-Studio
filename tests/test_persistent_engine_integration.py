"""Production worker/executor/engine integration using a CPU recording adapter.

The adapter emits flat RGB test frames and a real FFmpeg-encoded MP4. These
outputs are fixtures, never AI-generated VFX or a model throughput benchmark.
No torch, production checkpoints, downloads or payment services are used.
"""
import asyncio
import json
from pathlib import Path
import sys
import tempfile
import unittest

import cv2

from test_parallel_jobs import process_exists

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from core.persistent_execution import PersistentProcessExecutor


BOOTSTRAP = '''# TEST-only adapter registration; the actual worker.py remains unchanged.
import json,os,sys
from pathlib import Path
sys.path.insert(0,SOURCE_ROOT)
from core.model_adapter import Frame,GenerationResult,Video,VFXModelAdapter
from core.registry import BackendRegistry
import composition

def audit(operation,**fields):
    assert 'torch' not in sys.modules, 'CPU integration fixture must not import torch'
    with Path(os.environ['VFX_TEST_AUDIT']).open('a',encoding='utf-8') as stream:
        stream.write(json.dumps({'operation':operation,'pid':os.getpid(),**fields})+'\\n')

class RecordingAdapter(VFXModelAdapter):
    def capabilities(self):
        raise AssertionError('Explicit CPU fixture; not an inference model')
    def validate(self,request):
        assert (request.width,request.height)==(16,16)
        assert request.frame_count in (1,5)
    def configure_workload(self,request):
        self.request=request
    def load(self):
        audit('load')
    def unload(self):
        audit('unload')
    def reset_request_state(self):
        assert self._event_callback is None, 'Finished job callback was retained'
        assert self.checkpoint is None, 'Finished job checkpoint was retained'
        self.request=None
        audit('reset')
    def set_checkpoint_context(self,context):
        self.checkpoint=context
    def generate(self,request,progress=None):
        assert self.checkpoint['seed']==request.seed
        self.request=request
        audit('generate',fixture_job=request.prompt)
        print('TEST-only CPU adapter: '+request.prompt,file=sys.stderr,flush=True)
        self._event_callback({'type':'stage','stage':'TEST-only CPU RGB frames',
                              'fixture_job':request.prompt})
        if progress:progress(1,1)
        color=bytes((180,30,60)) if request.seed==42 else bytes((30,180,90))
        frame=Frame(16,16,color*(16*16))
        return GenerationResult(Video((frame,)*request.frame_count,request.fps),
                                'TEST-only-CPU-recording-adapter',request.seed)

class Plugin:
    def describe(self):
        return {'dimension_multiple':16,'frame_multiple':4,'frame_offset':1,
                'frame_anchors':True,'default_chunk_frames':5}
    def validate(self,spec,config):
        pass
    def status(self,config):
        return {'available':True,'fingerprint':'TEST-only-immutable-CPU-fixture'}
    def create(self,config,options):
        return RecordingAdapter()

registry=BackendRegistry()
registry.register('cpu-recording',Plugin())
composition.create_registry=lambda:registry
from worker import main
main()
'''


class PersistentEngineIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_production_worker_reuses_adapter_isolates_jobs_and_encodes_real_video(self):
        with tempfile.TemporaryDirectory(prefix='vfx-persistent-engine-') as temporary:
            folder = Path(temporary)
            audit = folder/'TEST-recording-adapter-audit.jsonl'
            bootstrap = folder/'TEST-register-CPU-adapter.py'
            bootstrap.write_text(BOOTSTRAP.replace('SOURCE_ROOT',repr(str(ROOT/'src'))),encoding='utf-8')
            executor = PersistentProcessExecutor(Path(sys.executable),bootstrap,{'VFX_TEST_AUDIT':str(audit)})
            pids = set()
            actual_worker_pids = set()
            callbacks = []
            try:
                for index in (1,2):
                    job = folder/f'job-{index}'
                    job.mkdir()
                    prompt = f'TEST-only-user-{index}-CPU-frames'
                    payload = {'version':1,'output':str(job/'result.mp4'),
                        'backend':{'provider':'cpu-recording','config':{}},
                        'resources':{'cpu_threads':1},'execution':{'worker_id':1},
                        'spec':{'prompt':prompt,'width':16,'height':16,'frames':5,'fps':16,
                                'steps':1,'guidance':1,'seed':41+index,'inputs':{}}}
                    events = []
                    await asyncio.wait_for(executor.run(payload,job,events.append),20)
                    actual_worker_pids.update(json.loads(line)['pid'] for line in audit.read_text().splitlines())
                    pids.add(events[0]['pid'])
                    self.assertEqual(events[0]['type'],'worker_process')
                    self.assertEqual(events[0]['reused'],index==2)
                    marked = [item for item in events if 'fixture_job' in item]
                    self.assertEqual([item['fixture_job'] for item in marked],[prompt])
                    reports = [item['report'] for item in events if item.get('type')=='benchmark_summary']
                    self.assertEqual(len(reports),1)
                    self.assertEqual(reports[0]['status'],'completed')
                    self.assertEqual(reports[0]['workload']['spec']['prompt'],prompt)
                    callbacks.append(events)
                    capture = cv2.VideoCapture(str(job/'result.mp4'))
                    try:
                        self.assertTrue(capture.isOpened())
                        self.assertEqual(capture.get(cv2.CAP_PROP_FRAME_COUNT),5)
                        self.assertEqual(capture.get(cv2.CAP_PROP_FPS),16)
                        frames = []
                        while True:
                            ok,frame = capture.read()
                            if not ok:break
                            self.assertEqual(frame.shape,(16,16,3))
                            frames.append(frame)
                        self.assertEqual(len(frames),5)
                        # OpenCV decodes BGR; allow ordinary H.264 colour rounding.
                        expected = (60,30,180) if index==1 else (90,180,30)
                        for actual,target in zip(frames[0].mean(axis=(0,1)),expected):
                            self.assertLess(abs(float(actual)-target),8)
                    finally:
                        capture.release()
                    log = (job/'engine.log').read_text(encoding='utf-8')
                    self.assertIn(prompt,log)
                    self.assertNotIn(f'TEST-only-user-{3-index}-CPU-frames',log)
                self.assertEqual(len(pids),1)
                self.assertEqual(executor.status()['live_workers'],1)
                records = [json.loads(line) for line in audit.read_text().splitlines()]
                operations = [row['operation'] for row in records]
                self.assertEqual(operations,['load','generate','reset','generate','reset'])
                self.assertTrue(any(event.get('model_reused') for event in callbacks[1]))
                self.assertFalse(any(event.get('model_reused') for event in callbacks[0]))
                # Windows venv python.exe can be a launcher for the interpreter.
                # Both the owned subprocess and actual worker must remain stable.
                self.assertEqual(len(actual_worker_pids),1)
                self.assertEqual({row['pid'] for row in records},actual_worker_pids)
            finally:
                await executor.close()
                for pid in pids | actual_worker_pids:
                    self.assertFalse(process_exists(pid),f'Owned fixture process {pid} escaped close')
            self.assertEqual(executor.status()['live_workers'],0)
            records = [json.loads(line) for line in audit.read_text().splitlines()]
            self.assertEqual([row['operation'] for row in records],
                             ['load','generate','reset','generate','reset','unload'])


if __name__ == '__main__':
    unittest.main()
