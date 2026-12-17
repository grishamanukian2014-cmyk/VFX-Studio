"""Actual loopback HTTP transport tests. Responses are explicit API fixtures.

No fixture performs inference, payment, or license activation. Binary download
payloads are transport bytes, not claimed generated videos.
"""
from email.parser import BytesParser
from email.policy import default as email_policy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'sdk'))
from vfx_studio import (VFXClient, Asset, Job, APIError, AuthenticationRequired, InvalidRequest,
    JobCancelled, JobFailed, JobTimeout, LicenseRequired, ProtocolError, TransportError, ValidationError)

JOB_ID='a'*32
ASSET_ID='b'*32
PAYLOAD=b'EXPLICIT SDK TRANSPORT FIXTURE; NOT A GENERATED VIDEO\n'*2000


def handler_for(state):
    class Handler(BaseHTTPRequestHandler):
        protocol_version='HTTP/1.1'
        def log_message(self,*args):pass
        def send(self,status,value,*,headers=None):
            data=value if isinstance(value,bytes) else json.dumps(value).encode()
            self.send_response(status)
            self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(data)))
            for key,value in (headers or {}).items():self.send_header(key,value)
            self.end_headers();self.wfile.write(data)
        def auth(self):
            state['authorization'].append(self.headers.get('Authorization'))
            if state.get('require_token') and self.headers.get('Authorization')!='Bearer sdk-test-token':
                self.send(401,{'detail':'API token required','error':{'code':'authentication_required'}})
                return False
            return True
        def job(self,status):
            return {'id':JOB_ID,'status':status,'stage':'TEST FIXTURE '+status,'progress':.5,
                'queue_position':1 if status=='queued' else 0,'worker_id':0,'seed':42,
                'error':'Explicit fixture failure' if status=='failed' else None}
        def do_GET(self):
            if not self.auth():return
            state['get_paths'].append(self.path)
            if state.get('force_status'):
                self.send(state['force_status'],state.get('error',{'detail':'Fixture rejection'}));return
            if self.path=='/api/v1/health':
                if state.get('redirect'):
                    self.send(302,{},headers={'Location':state['redirect']});return
                self.send(200,{'status':'ok','api_version':1});return
            if self.path=='/api/v1/info':self.send(200,{'name':'API TEST FIXTURE','api_version':1});return
            if self.path=='/api/v1/queue':self.send(200,{'max_workers':2,'queued':1});return
            if self.path=='/api/v1/backends':self.send(200,[{'id':'fixture','ready':False}]);return
            if self.path=='/api/v1/jobs':self.send(200,[self.job('queued')]);return
            if self.path==f'/api/v1/jobs/{JOB_ID}':
                states=state['states'];status=states.pop(0) if len(states)>1 else states[0]
                self.send(200,self.job(status));return
            if self.path==f'/api/v1/jobs/{JOB_ID}/result':
                self.send_response(200);self.send_header('Content-Type','video/mp4')
                self.send_header('Content-Length',str(len(PAYLOAD)+(10 if state.get('short_download') else 0)))
                self.send_header('Connection','close');self.end_headers()
                if state.get('race_target'):state['race_target'].write_bytes(b'file from another application')
                self.wfile.write(PAYLOAD);self.close_connection=True;return
            self.send(404,{'detail':'Not found'})
        def do_POST(self):
            if not self.auth():return
            data=self.rfile.read(int(self.headers['Content-Length']))
            state['post_paths'].append(self.path)
            if self.path=='/api/v1/assets':
                envelope=(f'Content-Type: {self.headers["Content-Type"]}\r\nMIME-Version: 1.0\r\n\r\n').encode()+data
                message=BytesParser(policy=email_policy).parsebytes(envelope)
                parts={part.get_param('name',header='Content-Disposition'):part for part in message.iter_parts()}
                state['upload']={'role':parts['role'].get_content().strip(),'filename':parts['file'].get_filename(),
                    'data':parts['file'].get_payload(decode=True),'length':len(data)}
                self.send(200,{'id':ASSET_ID,'role':state['upload']['role'],'name':state['upload']['filename'],
                    'width':96,'height':64,'fps':16,'frames':3});return
            body=json.loads(data);state['bodies'].append(body)
            if self.path=='/api/v1/jobs':
                state['idempotency_key']=self.headers.get('Idempotency-Key')
                self.send(202,self.job('queued'));return
            if self.path==f'/api/v1/jobs/{JOB_ID}/cancel':self.send(200,self.job('cancelled'));return
            if self.path==f'/api/v1/jobs/{JOB_ID}/resume':self.send(202,self.job('queued'));return
            self.send(404,{'detail':'Not found'})
    return Handler


class DesktopSdkTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.folder=Path(self.temp.name)
        self.state={'states':['queued','running','completed'],'authorization':[],'get_paths':[],'post_paths':[],'bodies':[]}
        self.server=ThreadingHTTPServer(('127.0.0.1',0),handler_for(self.state))
        self.server.daemon_threads=True
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True);self.thread.start()
        self.base=f'http://127.0.0.1:{self.server.server_port}'
        self.client=VFXClient(self.base)
    def tearDown(self):
        self.server.shutdown();self.server.server_close();self.thread.join(3);self.temp.cleanup()

    def test_discovery_and_typed_jobs(self):
        self.assertEqual(self.client.health()['status'],'ok')
        self.assertEqual(self.client.info()['api_version'],1)
        self.assertEqual(self.client.queue()['max_workers'],2)
        self.assertEqual(self.client.backends()[0]['id'],'fixture')
        job=self.client.jobs()[0]
        self.assertIsInstance(job,Job);self.assertEqual(job.queue_position,1)
        self.assertFalse(job.done)

    def test_streamed_multipart_upload_and_generation_contract(self):
        source=self.folder/'source.mp4';data=b'upload fixture '*180000;source.write_bytes(data)
        original_open=Path.open
        read_sizes=[]
        class BoundedReader:
            def __init__(self,stream):self.stream=stream
            def __enter__(self):return self
            def __exit__(self,*args):return self.stream.__exit__(*args)
            def fileno(self):return self.stream.fileno()
            def read(self,size):
                if not 0<size<=1024*1024:raise AssertionError('Client attempted an unbounded upload read')
                read_sizes.append(size);return self.stream.read(size)
        def guarded_open(path,*args,**kwargs):
            stream=original_open(path,*args,**kwargs)
            return BoundedReader(stream) if path==source and args and args[0]=='rb' else stream
        with patch.object(Path,'open',guarded_open):asset=self.client.upload(source,role='source')
        self.assertGreater(len(read_sizes),1)
        self.assertIsInstance(asset,Asset);self.assertEqual(asset.width,96)
        self.assertEqual(self.state['upload']['data'],data)
        self.assertEqual(self.state['upload']['role'],'source')
        job=self.client.generate('A visible test object',source=asset,steps=1,seed=42)
        self.assertEqual(job.status,'queued')
        body=self.state['bodies'][-1]
        self.assertEqual(body['inputs']['source'],ASSET_ID)
        self.assertTrue(body['match_source'])
        self.assertNotIn('width',body)
        self.assertEqual(body['seed'],42)
        self.assertEqual(body['inputs']['controls'],{})

    def test_wait_reports_progress_and_handles_terminal_states(self):
        changes=[]
        result=self.client.wait(JOB_ID,poll_interval=.005,timeout=3,on_progress=changes.append)
        self.assertTrue(result.done);self.assertEqual(result.status,'completed')
        self.assertEqual([job.status for job in changes],['queued','running','completed'])
        self.state['states']=['failed']
        with self.assertRaises(JobFailed) as caught:self.client.wait(JOB_ID)
        self.assertEqual(caught.exception.job.error,'Explicit fixture failure')
        self.state['states']=['cancelled']
        with self.assertRaises(JobCancelled):self.client.wait(JOB_ID)

    def test_idempotency_key_is_a_header_and_invalid_values_do_not_submit(self):
        self.client.generate('Exact request',idempotency_key='stable-generation-0001')
        self.assertEqual(self.state['idempotency_key'],'stable-generation-0001')
        self.assertNotIn('idempotency_key',self.state['bodies'][-1])
        count=len(self.state['post_paths'])
        with self.assertRaises(InvalidRequest):self.client.generate('Bad request',idempotency_key='bad\r\nheader')
        self.assertEqual(len(self.state['post_paths']),count)

    def test_wait_timeout_does_not_cancel_the_server_job(self):
        self.state['states']=['running']
        with self.assertRaises(JobTimeout):self.client.wait(JOB_ID,poll_interval=.01,timeout=.035)
        self.assertEqual(self.state['post_paths'],[])
        self.assertEqual(self.client.cancel(JOB_ID).status,'cancelled')
        self.assertEqual(self.client.resume(JOB_ID).status,'queued')

    def test_download_is_streamed_and_cannot_overwrite_by_default(self):
        target=self.folder/'result.mp4'
        self.assertEqual(self.client.download(JOB_ID,target),target.resolve())
        self.assertEqual(target.read_bytes(),PAYLOAD)
        with self.assertRaises(FileExistsError):self.client.download(JOB_ID,target)
        target.write_bytes(b'old')
        self.client.download(JOB_ID,target,overwrite=True)
        self.assertEqual(target.read_bytes(),PAYLOAD)

    def test_download_race_preserves_another_programs_file(self):
        target=self.folder/'race.mp4';self.state['race_target']=target
        with self.assertRaises(FileExistsError):self.client.download(JOB_ID,target)
        self.assertEqual(target.read_bytes(),b'file from another application')
        self.assertEqual(list(self.folder.glob('*.part')),[])

    def test_truncated_download_does_not_publish_partial_output(self):
        target=self.folder/'short.mp4';self.state['short_download']=True
        with self.assertRaises(TransportError):self.client.download(JOB_ID,target)
        self.assertFalse(target.exists());self.assertEqual(list(self.folder.glob('*.part')),[])

    def test_partial_creation_race_never_deletes_another_file(self):
        original_open=Path.open
        foreign=[]
        def raced_open(path,*args,**kwargs):
            if args and args[0]=='xb' and path.name.endswith('.part'):
                with original_open(path,'wb') as stream:stream.write(b'another application owns this temporary filename')
                foreign.append(path)
                raise FileExistsError(str(path))
            return original_open(path,*args,**kwargs)
        with patch.object(Path,'open',raced_open):
            with self.assertRaises(FileExistsError):self.client.download(JOB_ID,self.folder/'result.mp4')
        self.assertEqual(len(foreign),1)
        self.assertEqual(foreign[0].read_bytes(),b'another application owns this temporary filename')

    def test_http_errors_have_status_code_and_typed_exceptions(self):
        for status,kind in ((401,AuthenticationRequired),(402,LicenseRequired),(422,ValidationError),(409,APIError)):
            self.state['force_status']=status
            self.state['error']={'detail':'Readable rejection','error':{'code':'fixture_rejection'}}
            with self.assertRaises(kind) as caught:self.client.health()
            self.assertEqual(caught.exception.status,status)
            self.assertEqual(caught.exception.code,'fixture_rejection')
            self.assertIn('Readable rejection',str(caught.exception))

    def test_bearer_token_and_redirects_do_not_leak_credentials(self):
        self.state['require_token']=True
        with self.assertRaises(AuthenticationRequired):self.client.health()
        authenticated=VFXClient(self.base,token='sdk-test-token')
        self.assertEqual(authenticated.health()['status'],'ok')
        # A redirect is not part of this API; the client must not follow it.
        self.state['redirect']='http://localhost:'+str(self.server.server_port)+'/other-origin'
        with self.assertRaises(APIError) as caught:authenticated.health()
        self.assertEqual(caught.exception.status,302)
        self.assertNotIn('/other-origin',self.state['get_paths'])

    def test_validation_happens_before_network_side_effects(self):
        for options in ({'depth':ASSET_ID,'edges':ASSET_ID},
                {'mask':ASSET_ID},{'source':'../../private'}):
            with self.assertRaises(InvalidRequest):self.client.generate('prompt',**options)
        wrong=Asset.from_dict({'id':ASSET_ID,'role':'mask','name':'mask.mp4'})
        with self.assertRaises(InvalidRequest):self.client.generate('prompt',source=wrong)
        self.assertEqual(self.state['post_paths'],[])
        for url in ('file:///local','http://user:pass@example.com','http://example.com?secret=x'):
            with self.assertRaises(InvalidRequest):VFXClient(url)

    def test_source_with_depth_is_decided_by_selected_backend(self):
        self.client.generate('prompt',source=ASSET_ID,depth=ASSET_ID)
        body=self.state['bodies'][-1]
        self.assertEqual(body['inputs']['source'],ASSET_ID)
        self.assertEqual(body['inputs']['controls'],{'depth':ASSET_ID})
        self.assertIsNone(body['guidance'])
        self.assertIsNone(body['steps'])


class DesktopSdkActualEngineTests(unittest.TestCase):
    def test_actual_desktop_http_managed_upload_and_deliberate_worker_failure(self):
        """Real existing API/queue/asset decoding, with an explicitly failing worker."""
        import asyncio
        import socket
        import cv2
        import numpy as np
        import uvicorn
        sys.path.insert(0,str(ROOT/'src'))
        from api import create_app
        from core.configuration import EngineConfig
        from core.registry import BackendRegistry
        class MetadataOnlyPlugin:
            def describe(self):return {'dimension_multiple':16}
            def validate(self,spec,config):pass
            def status(self,config):return {'available':True,'fingerprint':'sdk-contract-test'}
            def create(self,*args):raise AssertionError('No inference adapter may be constructed')
        class DeliberateFailure:
            async def run(self,payload,folder,on_event):
                await asyncio.sleep(.02)
                raise RuntimeError('Explicit SDK actual-engine test failure; no inference')
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)
            config=EngineConfig(folder/'data',Path(sys.executable),'fixture',{'fixture':{'provider':'fixture','config':{}}},{})
            registry=BackendRegistry();registry.register('fixture',MetadataOnlyPlugin())
            app=create_app(config,registry,ROOT,token='sdk-contract-test-token',executor=DeliberateFailure())
            listener=socket.socket();listener.bind(('127.0.0.1',0));listener.listen(32)
            port=listener.getsockname()[1]
            server=uvicorn.Server(uvicorn.Config(app,log_level='error',proxy_headers=False))
            thread=threading.Thread(target=lambda:server.run(sockets=[listener]),daemon=True)
            thread.start()
            try:
                deadline=time.monotonic()+5
                while not server.started and thread.is_alive() and time.monotonic()<deadline:time.sleep(.01)
                self.assertTrue(server.started,'Actual engine API did not start')
                url=f'http://127.0.0.1:{port}'
                with self.assertRaises(AuthenticationRequired):VFXClient(url).health()
                client=VFXClient(url,token='sdk-contract-test-token')
                self.assertEqual(client.health()['status'],'ok')
                self.assertEqual(client.info()['api_version'],1)
                self.assertEqual(client.queue()['max_workers'],1)
                image=folder/'reference.png'
                ok,encoded=cv2.imencode('.png',np.full((16,16,3),110,dtype=np.uint8));self.assertTrue(ok)
                image.write_bytes(encoded.tobytes())
                reference=client.upload(image,role='reference')
                self.assertEqual(reference.width,16)
                request={'references':[reference],'width':16,'height':16,'frames':1,'steps':1,'idempotency_key':'sdk-actual-request-0001'}
                job=client.generate('Explicit SDK contract fixture',**request)
                self.assertEqual(client.generate('Explicit SDK contract fixture',**request).id,job.id)
                with self.assertRaises(JobFailed) as caught:client.wait(job,poll_interval=.01,timeout=5)
                self.assertEqual(caught.exception.job.id,job.id)
                self.assertIn('no inference',caught.exception.job.error)
                self.assertEqual(client.jobs()[0].id,job.id)
            finally:
                server.should_exit=True;thread.join(8);listener.close()
                self.assertFalse(thread.is_alive(),'Actual SDK test server did not stop')


if __name__=='__main__':unittest.main()
