import io
import json
from html.parser import HTMLParser
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from fastapi.testclient import TestClient
from api import create_app
from composition import create_registry
from core.configuration import EngineConfig

ROOT = Path(__file__).resolve().parents[1]


class ApiTests(unittest.TestCase):
    def test_desktop_does_not_start_director_and_exposes_patreon(self):
        self.assertFalse(hasattr(self.app.state, 'director'))
        self.assertEqual(self.client.get('/director.html').status_code,404)
        self.assertEqual(self.client.get('/api/v1/director/status').status_code,404)
        page = self.client.get('/').text
        self.assertNotIn('href="/director.html"',page)
        self.assertIn('https://patreon.com/GrishaManukian',page)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.config = EngineConfig(self.root, Path(sys.executable), 'test-vace', {'test-vace': {
            'provider': 'vace_skyreels', 'config': {'checkpoint': str(self.root/'missing.safetensors'),
            'components': str(self.root/'components')}}}, {})
        self.app = create_app(self.config, create_registry(), ROOT)
        self.client = TestClient(self.app, base_url='http://127.0.0.1').__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self.temp.cleanup()

    def test_editor_ui_assets_are_served(self):
        page = self.client.get('/')
        self.assertEqual(page.status_code, 200)
        self.assertIn('id="video-editor"', page.text)
        self.assertIn('Видеоредактор', page.text)
        self.assertIn('importLinkedAsset', self.client.get('/client.js').text)
        self.assertEqual(self.client.get('/editor.js').status_code, 200)
        self.assertEqual(self.client.get('/editor.css').status_code, 200)

    def test_eight_pages_preserve_module_dom_and_serve_navigation(self):
        class PageParser(HTMLParser):
            def __init__(self):
                super().__init__()
                self.stack = []
                self.ids = []
                self.owners = {}
                self.pages = []
                self.hidden_pages = []
                self.nested_pages = []
                self.links = []
                self.scripts = []
                self.styles = []

            def handle_starttag(self, tag, attrs):
                attrs = dict(attrs)
                owner = self.stack[-1][1] if self.stack else None
                if 'data-page' in attrs:
                    page = attrs['data-page']
                    if owner is not None:
                        self.nested_pages.append((owner, page))
                    owner = page
                    self.pages.append(page)
                    if 'hidden' in attrs:
                        self.hidden_pages.append(page)
                if 'id' in attrs:
                    self.ids.append(attrs['id'])
                    self.owners[attrs['id']] = owner
                if 'data-view' in attrs:
                    self.links.append((attrs['data-view'], attrs.get('href')))
                if tag == 'script' and 'src' in attrs:
                    self.scripts.append(attrs['src'])
                if tag == 'link' and attrs.get('rel') == 'stylesheet':
                    self.styles.append(attrs.get('href'))
                if tag not in {'area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input', 'link', 'meta', 'param', 'source', 'track', 'wbr'}:
                    self.stack.append((tag, owner))

            def handle_endtag(self, tag):
                for index in range(len(self.stack)-1, -1, -1):
                    if self.stack[index][0] == tag:
                        del self.stack[index:]
                        break

        response = self.client.get('/')
        self.assertEqual(response.status_code, 200)
        parser = PageParser()
        parser.feed(response.text)
        pages = ['studio', 'edges', 'editor', 'blender', 'tracking', 'history', 'engine', 'settings', 'help']
        self.assertCountEqual(parser.pages, pages)
        self.assertEqual(parser.nested_pages, [], 'Pages must be separate siblings')
        self.assertCountEqual(parser.hidden_pages, pages[1:])
        self.assertEqual(len(parser.ids), len(set(parser.ids)), 'Module DOM IDs must remain unique')
        self.assertCountEqual(parser.links, [(page, '#/'+page) for page in pages])
        for ident, page in {'viewer':'studio', 'edge-studio':'edges', 'video-editor':'editor',
                            'blender-live':'blender', 'tracking-panel':'tracking', 'history':'history', 'engine':'engine',
                            'resources-form':'settings', 'cpu_offload':'settings'}.items():
            with self.subTest(module=ident):
                self.assertEqual(parser.owners.get(ident), page)
        self.assertIn('navigation.css', parser.styles)
        self.assertLess(parser.scripts.index('navigation.js'), parser.scripts.index('client.js'),
                        'The router must initialize before module scripts')
        self.assertEqual(self.client.get('/navigation.js').status_code, 200)
        self.assertEqual(self.client.get('/navigation.css').status_code, 200)

    def test_health_capabilities_and_missing_weights(self):
        self.assertEqual(self.client.get('/api/v1/health').json()['api_version'], 1)
        backend = self.client.get('/api/v1/backends').json()[0]
        self.assertFalse(backend['ready'])
        self.assertEqual(backend['dimension_multiple'], 16)
        response = self.client.post('/api/v1/jobs', json={'prompt': 'test'})
        self.assertEqual(response.status_code, 400)
        self.assertIn('Отсутствуют', response.json()['detail'])
        self.assertEqual(self.client.get('/api/v1/jobs').json(), [])

    def test_blender_preview_and_export_delivery(self):
        import cv2
        import numpy as np
        base = '/api/v1/integrations/blender'
        self.assertEqual(self.client.get(base).json()['status'], 'disconnected')
        connected = self.client.post(base+'/sessions', json={'scene':'Cube','frame_start':1,'frame_end':3})
        self.assertEqual(connected.status_code,201,connected.text)
        ident = connected.json()['id']
        image = cv2.imencode('.png',np.full((48,64,3),77,dtype='uint8'))[1].tobytes()
        frame = self.client.post(f'{base}/sessions/{ident}/frame', data={'frame':2,'kind':'render'},
                                 files={'file':('preview.png',image,'image/png')})
        self.assertEqual(frame.status_code,200,frame.text)
        shown = self.client.get(base).json()
        self.assertEqual(shown['frame'],2)
        preview = self.client.get(shown['image_url'])
        self.assertEqual(preview.headers['content-type'],'image/jpeg')
        self.assertEqual(preview.headers['cache-control'],'no-store')
        self.assertFalse(list(self.app.state.assets.folder.iterdir()))
        uploaded = self.client.post('/api/v1/assets',data={'role':'reference'},
                                    files={'file':('cube.png',image,'image/png')}).json()
        delivered = self.client.patch(f'{base}/sessions/{ident}',json={
            'status':'completed','asset_id':uploaded['id'],'prompt':'A shining cube'})
        self.assertEqual(delivered.status_code,200,delivered.text)
        state = self.client.get(base).json()
        self.assertEqual(state['asset']['id'],uploaded['id'])
        self.assertEqual(state['prompt'],'A shining cube')
        self.assertNotIn('path',state['asset'])
        self.assertGreater(state['asset_revision'],0)
        self.assertEqual(state['deliveries'][0]['asset']['id'],uploaded['id'])
        revised = self.client.patch(f'{base}/sessions/{ident}',json={'frame_start':2,'frame_end':5})
        self.assertEqual(revised.status_code,200,revised.text)
        self.assertEqual(self.client.get(base).json()['frame_end'],5)
        self.assertEqual(self.client.patch(f'{base}/sessions/{ident}',json={'frame_end':1}).status_code,400)
        self.assertEqual(self.client.get(base).json()['frame_end'],5)
        self.assertEqual(self.client.patch(f'{base}/sessions/missing',json={'status':'live'}).status_code,404)
        self.assertEqual(self.client.patch(f'{base}/sessions/{ident}',json={'asset_id':'0'*32}).status_code,404)
        invalid = self.client.post(f'{base}/sessions/{ident}/frame',data={'frame':1},
                                  files={'file':('preview.png',b'not an image','image/png')})
        self.assertEqual(invalid.status_code,400)

    def test_tracking_attachment_is_original_json_with_separate_persistent_metadata(self):
        from core.assets import AssetStore
        original = json.dumps({'format':'vfx-studio-tracking','version':1,'width':64,'height':48,
            'fps':24,'frame_start':10,'frame_end':14,'coordinates':'normalized_top_left',
            'source_name':'Камера.mp4','source_frame_start':10,'tracks':[
                {'id':'point-1','name':'Точка','points':[{'frame':14,'x':1,'y':0},
                                                        {'frame':10,'x':.2,'y':.4}]}]},
            ensure_ascii=False,indent=2).encode('utf-8')
        upload = self.client.post('/api/v1/assets',data={'role':'tracking'},
            files={'file':('Камера.tracking.json',original,'application/json')})
        self.assertEqual(upload.status_code,201,upload.text)
        asset = upload.json(); ident = asset['id']
        self.assertEqual((asset['track_count'],asset['point_count'],asset['frames']),(1,2,5))
        self.assertNotIn('path',asset); self.assertNotIn('thumbnail',asset)
        folder = self.app.state.assets.folder
        self.assertEqual({file.name for file in folder.iterdir()}, {ident+'.json',ident+'.tracking.json'})
        self.assertEqual((folder/(ident+'.tracking.json')).read_bytes(),original)
        sidecar = json.loads((folder/(ident+'.json')).read_text(encoding='utf-8'))
        self.assertEqual(sidecar['id'],ident)
        self.assertNotIn('tracks',sidecar,'Metadata must not overwrite the raw attachment')
        self.assertEqual(AssetStore(self.root).items[ident]['point_count'],2)
        self.assertEqual(self.client.get(asset['url']).content,original)
        self.assertIn('application/json',self.client.get(asset['url']).headers['content-type'])
        self.assertEqual(self.client.get(asset['url']+'/thumbnail').status_code,404)
        self.client.__exit__(None,None,None)
        self.client = TestClient(self.app,base_url='http://127.0.0.1').__enter__()
        self.assertEqual(self.client.get(asset['url']).content,original)
        self.assertEqual(self.client.get(asset['url']+'/metadata').json()['source_frame_start'],10)

    def test_invalid_and_oversized_tracking_uploads_are_cleaned_up(self):
        from unittest.mock import patch
        for name, content in [('bad.json',b'{}'),('bad.json',b'{"fps":NaN}'),('bad.mp4',b'{}')]:
            with self.subTest(name=name,content=content):
                response = self.client.post('/api/v1/assets',data={'role':'tracking'},
                    files={'file':(name,content,'application/json')})
                self.assertEqual(response.status_code,400,response.text)
                self.assertEqual(list(self.app.state.assets.folder.iterdir()),[])
        with patch('api.MAX_TRACKING_BYTES',32):
            response = self.client.post('/api/v1/assets',data={'role':'tracking'},
                files={'file':('large.json',b' ' * 33,'application/json')})
            self.assertEqual(response.status_code,413,response.text)
            self.assertEqual(list(self.app.state.assets.folder.iterdir()),[])

    def test_tracking_is_delivered_by_blender_but_rejected_as_model_input(self):
        body = json.dumps({'format':'vfx-studio-tracking','version':1,'width':64,'height':48,
            'fps':24,'frame_start':1,'frame_end':120,'coordinates':'normalized_top_left',
            'tracks':[{'id':'point','name':'Point','points':[{'frame':1,'x':.5,'y':.5}]}]}).encode()
        upload = self.client.post('/api/v1/assets',data={'role':'tracking'},
            files={'file':('points.json',body,'application/json')})
        self.assertEqual(upload.status_code,201,upload.text)
        asset = upload.json()
        base = '/api/v1/integrations/blender'
        session = self.client.post(base+'/sessions',json={'scene':'Camera'}).json()
        sent = self.client.patch(base+'/sessions/'+session['id'],json={'asset_id':asset['id']})
        self.assertEqual(sent.status_code,200,sent.text)
        delivery = self.client.get(base).json()['deliveries'][0]['asset']
        self.assertEqual(delivery['role'],'tracking'); self.assertNotIn('path',delivery)
        for inputs in ({'tracking':asset['id']},{'source':asset['id']},
                       {'references':[asset['id']]},{'controls':{'tracking':asset['id']}}):
            response = self.client.post('/api/v1/jobs',json={'prompt':'test','inputs':inputs})
            self.assertIn(response.status_code,(400,422),response.text)
            self.assertNotIn('Отсутствуют файлы модели',response.text,
                             'Tracking must be rejected before loading or running an AI backend')
        self.assertEqual(self.client.get('/api/v1/jobs').json(),[])

    def test_arbitrary_timeline_lengths_reach_model_readiness(self):
        for frames in (2,242,1000):
            response = self.client.post('/api/v1/jobs', json={'prompt': 'test', 'frames': frames})
            self.assertEqual(response.status_code, 400)
            self.assertIn('Отсутствуют файлы модели', response.json()['detail'])
        self.assertEqual(self.client.post('/api/v1/jobs', json={'prompt': 'test', 'checkpoint': '/arbitrary'}).status_code, 422)

    def test_end_frame_image_has_separate_role(self):
        import cv2
        import numpy as np
        self.app.state.assets.folder = self.root/'Материалы'
        self.app.state.assets.folder.mkdir()
        original = cv2.imencode('.png',np.full((48,64,3),60,dtype='uint8'))[1].tobytes()
        upload = self.client.post('/api/v1/assets',data={'role':'end_frame'},
            files={'file':('ending.png',original,'image/png')})
        self.assertEqual(upload.status_code,201,upload.text)
        ident = upload.json()['id']
        self.assertEqual(self.client.get(upload.json()['url']).content,original)
        self.assertEqual(self.client.get(upload.json()['thumbnail']).status_code,200)
        from core.media import read_reference
        local_path = Path(self.app.state.assets.items[ident]['path'])
        self.assertEqual(read_reference(local_path).pixels[0],60)
        valid = self.client.post('/api/v1/jobs',json={'prompt':'test','inputs':{'end_frame':ident}})
        self.assertIn('Отсутствуют файлы модели',valid.json()['detail'])
        wrong = self.client.post('/api/v1/jobs',json={'prompt':'test','inputs':{'references':[ident]}})
        self.assertIn('Заново импортируйте материал: reference',wrong.json()['detail'])

    def test_asset_ids_cannot_be_paths(self):
        response = self.client.post('/api/v1/jobs', json={'prompt': 'test', 'inputs': {'source': str(self.root)}})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(self.client.get('/api/v1/assets/missing').status_code, 404)

    def test_portrait_video_without_manual_resolution_reaches_model_loading_validation(self):
        import cv2
        import numpy as np
        path = self.root/'source.avi'
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'FFV1'), 16, (270,480))
        self.assertTrue(writer.isOpened())
        writer.write(np.zeros((480,270,3), dtype='uint8')); writer.release()
        upload = self.client.post('/api/v1/assets', data={'role':'source'},
            files={'file':('source.avi',path.read_bytes(),'video/x-msvideo')})
        self.assertEqual(upload.status_code,201,upload.text)
        for dimensions in ({}, {'width':None,'height':None}, {'width':270,'height':270},
                           {'width':0,'height':'auto'}):
            response = self.client.post('/api/v1/jobs', json={'prompt':'test','frames':0,'fps':'auto',
                'inputs':{'source':upload.json()['id']}, **dimensions})
            self.assertEqual(response.status_code,400,response.text)
            self.assertIn('Отсутствуют файлы модели',response.json()['detail'])

    def test_canny_preview_and_job_become_edges_asset(self):
        import cv2
        import numpy as np
        path = self.root/'source.avi'
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'FFV1'), 8, (64,48))
        self.assertTrue(writer.isOpened())
        for _ in range(3): writer.write(np.zeros((48,64,3), dtype='uint8'))
        writer.release()
        upload = self.client.post('/api/v1/assets', data={'role':'source'},
            files={'file':('source.avi',path.read_bytes(),'video/x-msvideo')})
        self.assertEqual(upload.status_code,201,upload.text)
        ident = upload.json()['id']
        preview = self.client.post('/api/v1/edge-preview', json={'source':ident,'low':20,'high':80})
        self.assertEqual(preview.status_code,200,preview.text)
        self.assertTrue(preview.json()['edges'].startswith('data:image/png;base64,'))
        submitted = self.client.post('/api/v1/edge-jobs', json={'source':ident,'low':20,'high':80})
        self.assertEqual(submitted.status_code,202,submitted.text)
        job_id = submitted.json()['id']
        import time
        deadline = time.monotonic()+15
        while time.monotonic()<deadline:
            time.sleep(.05)
            job = self.client.get('/api/v1/edge-jobs/'+job_id).json()
            if job['status'] not in ('queued','running'): break
        self.assertEqual(job['status'],'completed',job)
        self.assertEqual(job['asset']['role'],'edges')

    def test_jpeg_upload_keeps_original_and_survives_restart(self):
        import cv2
        import numpy as np
        original = cv2.imencode('.jpg', np.full((450, 900, 3), 60, dtype=np.uint8))[1].tobytes()
        response = self.client.post('/api/v1/assets', data={'role': 'reference'}, files={'file': ('test.jpg', original, 'image/jpeg')})
        self.assertEqual(response.status_code, 201, response.text)
        item = response.json()
        self.assertNotIn('path', item)
        self.assertEqual(self.client.get(item['url']).content, original)
        self.assertNotEqual(self.client.get(item['thumbnail']).content, original)
        self.client.__exit__(None, None, None)
        self.client = TestClient(self.app, base_url='http://127.0.0.1').__enter__()
        self.assertEqual(self.client.get(item['url']).content, original)

    def test_editor_exports_video_and_result_is_usable_source(self):
        import cv2
        import numpy as np
        import time
        path=self.root/'source.avi'
        writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'FFV1'),8,(64,48))
        for i in range(8): writer.write(np.full((48,64,3),i*25,dtype='uint8'))
        writer.release()
        upload=self.client.post('/api/v1/assets',data={'role':'editor_source'},
            files={'file':('source.avi',path.read_bytes(),'video/x-msvideo')})
        self.assertEqual(upload.status_code,201,upload.text)
        ident=upload.json()['id']
        info=self.client.post('/api/v1/edit-info',json={'source':ident})
        self.assertEqual(info.status_code,200,info.text)
        self.assertNotIn('path',info.json())
        submitted=self.client.post('/api/v1/edit-jobs',json={'source':ident,'settings':{'end':.5,'rotation':90}})
        self.assertEqual(submitted.status_code,202,submitted.text)
        deadline=time.monotonic()+15
        while time.monotonic()<deadline:
            job=self.client.get('/api/v1/edit-jobs/'+submitted.json()['id']).json()
            if job['status'] not in ('queued','running'): break
            time.sleep(.05)
        self.assertEqual(job['status'],'completed',job)
        asset=job['asset']; self.assertEqual((asset['width'],asset['height'],asset['frames']),(48,64,4))
        self.assertEqual(asset['role'],'source')
        self.assertEqual(self.client.get(asset['url']).status_code,200)
        response=self.client.post('/api/v1/jobs',json={'prompt':'test','inputs':{'source':asset['id']}})
        self.assertIn('Отсутствуют файлы модели',response.json()['detail'])
        self.assertEqual(self.client.post('/api/v1/edit-jobs',json={'source':str(path)}).status_code,400)
        self.assertEqual(self.client.get('/api/v1/edit-jobs/missing').status_code,404)
        self.assertEqual(self.client.get('/api/v1/edit-jobs').json()[0]['status'],'completed')

    def test_invalid_upload_is_cleaned_up(self):
        response = self.client.post('/api/v1/assets', data={'role': 'reference'}, files={'file': ('test.jpg', b'not an image')})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(list((self.root/'media').iterdir()), [])

    def test_local_origin_and_host_guards(self):
        response = self.client.post('/api/v1/jobs', json={'prompt': 'test'}, headers={'Origin': 'https://unrelated.example'})
        self.assertEqual(response.status_code, 403)
        self.assertEqual(self.client.get('/api/v1/health', headers={'Host': 'unrelated.example'}).status_code, 403)

    def test_server_token(self):
        config = EngineConfig(self.root/'remote', self.config.python, self.config.default_backend, self.config.backends, {})
        app = create_app(config, create_registry(), ROOT, token='test-secret')
        with TestClient(app) as client:
            self.assertEqual(client.get('/api/v1/health').status_code, 401)
            self.assertEqual(client.get('/api/v1/health', headers={'Authorization': 'Bearer test-secret'}).status_code, 200)


if __name__ == '__main__': unittest.main()
