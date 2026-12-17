"""Daemon lifecycle unit tests with explicit process/network fixtures.

No test starts Ollama, downloads weights, or validates language-model quality.
The installed runtime's real inference is evaluated separately through the API.
"""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import os
from pathlib import Path,PurePosixPath
import subprocess
import sys
import tempfile
import threading
import urllib.error
import unittest
from unittest.mock import Mock,patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from orchestration.runtime import OllamaRuntime
from orchestration.planners import PlannerUnavailable


class ProcessFixture:
    """No operating-system process; the status changes only within the fixture."""
    def __init__(self):
        self.pid = 12345
        self.code = None
        self.terminated = self.killed = 0
        self.waits = []
        self.timeout_on_wait = False
    def poll(self): return self.code
    def terminate(self):
        self.terminated += 1
        if not self.timeout_on_wait: self.code = 0
    def kill(self): self.killed += 1; self.code = -9
    def wait(self,timeout):
        self.waits.append(timeout)
        if self.timeout_on_wait and self.killed==0: raise subprocess.TimeoutExpired('TEST serve',timeout)
        return self.code


class OllamaRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)
        self.binary = self.folder/'runtime'/'ollama.exe'
        self.binary.parent.mkdir()
        self.binary.touch()  # Empty fixture; subprocess.Popen is always replaced.
        self.settings = {'runtime_exe':str(self.binary),'models_dir':str(self.folder/'models'),
            'home_dir':str(self.folder/'home'),'temp_dir':str(self.folder/'temp'),
            'log_dir':str(self.folder/'logs'),'base_url':'http://127.0.0.1:11434'}
    def tearDown(self): self.temp.cleanup()
    def runtime(self,**settings): return OllamaRuntime(dict(self.settings,**settings))

    def test_existing_service_is_reused_without_ownership_or_path_claim(self):
        runtime = self.runtime(auto_start=True)
        with patch.object(runtime,'_probe',return_value='TEST-version'),patch.object(runtime,'_tags_ready',return_value=True),patch('orchestration.runtime.subprocess.Popen') as spawn:
            result = runtime.ensure_running()
            self.assertTrue(result['running']); self.assertFalse(result['owned'])
            self.assertEqual(result['path_verification'],'unknown')
            self.assertNotIn('models_dir',result)
            self.assertEqual(runtime.close(),{'stopped':False,'owned':False})
            spawn.assert_not_called()
        self.assertFalse((self.folder/'models').exists())

    def test_offline_service_with_disabled_autostart_does_not_start_or_fake_success(self):
        runtime = self.runtime()
        with patch.object(runtime,'_probe',return_value=None),patch('orchestration.runtime.subprocess.Popen') as spawn:
            result = runtime.ensure_running()
            self.assertFalse(result['running']); self.assertFalse(result['owned'])
            self.assertIsNone(result['version']); self.assertIn('disabled',result['error'])
            spawn.assert_not_called(); runtime.close()

    def test_http_only_runtime_ignores_windows_paths_under_posix_path_semantics(self):
        # PurePosixPath models Linux path semantics without requiring a POSIX
        # machine. It has no filesystem expanduser/resolve/mkdir methods: any
        # accidental filesystem work in HTTP-only mode would fail this test.
        with patch('orchestration.runtime.Path',PurePosixPath),\
             patch('orchestration.runtime.subprocess.Popen') as spawn:
            for available in (False,True):
                with self.subTest(existing_service=available):
                    runtime = OllamaRuntime({'auto_start':False})
                    self.assertEqual(runtime.binary,PurePosixPath('D:/AI/Ollama/ollama.exe'))
                    self.assertFalse(runtime.binary.is_absolute())
                    with patch.object(runtime,'_probe',return_value='TEST-version' if available else None),\
                         patch.object(runtime,'_tags_ready',return_value=available):
                        result = runtime.ensure_running()
                    self.assertEqual(result['running'],available)
                    self.assertFalse(result['owned'])
                    self.assertEqual(result['path_verification'],'unknown')
                    self.assertNotIn('models_dir',result)
                    self.assertEqual(runtime.close(),{'stopped':False,'owned':False})
            spawn.assert_not_called()

    def test_remote_endpoints_credentials_paths_and_invalid_flags_are_rejected(self):
        for url in ('http://0.0.0.0:11434','http://example.com:11434','http://user:pass@localhost:11434',
                    'http://127.0.0.1:11434/path','http://localhost:11434/?token=x',
                    'http://localhost:0','http://localhost:70000',None):
            with self.subTest(endpoint=url),self.assertRaises(ValueError): self.runtime(base_url=url)
        for settings in ({'auto_start':'true'},{'auto_start':True,'base_url':'https://localhost:11434'},
                         {'startup_timeout_seconds':31},{'startup_timeout_seconds':True},
                         {'auto_start':True,'runtime_exe':'relative/ollama.exe'}):
            with self.subTest(settings=settings),self.assertRaises(ValueError): self.runtime(**settings)

    def test_missing_binary_has_explicit_error_and_no_download_or_spawn(self):
        self.binary.unlink()
        runtime = self.runtime(auto_start=True)
        with patch.object(runtime,'_probe',return_value=None),patch('orchestration.runtime.subprocess.Popen') as spawn:
            with self.assertRaisesRegex(PlannerUnavailable,'No download'): runtime.ensure_running()
            spawn.assert_not_called(); runtime.close()
        self.assertFalse((self.folder/'models').exists())

    def test_owned_child_gets_scoped_environment_and_hidden_shell_free_spawn(self):
        runtime = self.runtime(auto_start=True)
        process = ProcessFixture()
        before = dict(os.environ)
        with patch.object(runtime,'_probe',side_effect=[None,'TEST-version']),patch.object(runtime,'_tags_ready',return_value=True),patch('orchestration.runtime.subprocess.Popen',return_value=process) as spawn:
            result = runtime.ensure_running()
            args,kwargs = spawn.call_args
            self.assertEqual(args[0],[str(self.binary.resolve()),'serve'])
            self.assertIs(kwargs['shell'],False)
            self.assertEqual(kwargs['stdin'],subprocess.DEVNULL)
            self.assertEqual(kwargs['creationflags'],subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            self.assertEqual(kwargs['cwd'],str(self.binary.parent.resolve()))
            environment = kwargs['env']
            for name,path in {'OLLAMA_MODELS':'models','USERPROFILE':'home','HOME':'home',
                              'TEMP':'temp','TMP':'temp'}.items():
                self.assertEqual(environment[name],str((self.folder/path).resolve()))
            self.assertEqual(environment['OLLAMA_HOST'],'127.0.0.1:11434')
            self.assertEqual(environment['OLLAMA_NO_CLOUD'],'1')
            self.assertEqual(environment['OLLAMA_MAX_LOADED_MODELS'],'1')
            self.assertEqual(environment['OLLAMA_NUM_PARALLEL'],'1')
            self.assertTrue(Path(environment['LOCALAPPDATA']).is_dir())
            self.assertTrue(Path(environment['APPDATA']).is_dir())
            self.assertTrue(Path(environment['CUDA_CACHE_PATH']).is_dir())
            self.assertEqual(dict(os.environ),before)
            self.assertTrue(result['owned']); self.assertTrue(result['running'])
            self.assertEqual(result['path_verification'],'owned_child_environment')
            streams = list(runtime._streams)
            self.assertEqual(runtime.close(),{'stopped':True,'owned':True})
            self.assertEqual(process.terminated,1); self.assertEqual(process.killed,0)
            self.assertTrue(all(stream.closed for stream in streams))

    def test_startup_failure_stops_only_owned_child_and_closes_logs(self):
        runtime = self.runtime(auto_start=True,startup_timeout_seconds=1)
        process = ProcessFixture()
        with patch.object(runtime,'_probe',return_value=None),patch('orchestration.runtime.subprocess.Popen',return_value=process),\
             patch('orchestration.runtime.time.monotonic',side_effect=[0,0,2,2]):
            with self.assertRaisesRegex(PlannerUnavailable,'timed out'): runtime.ensure_running()
        self.assertEqual(process.terminated,1)
        self.assertIsNone(runtime._process); self.assertEqual(runtime._streams,[])
        self.assertEqual(runtime.close(),{'stopped':False,'owned':False})

    def test_close_can_kill_an_unresponsive_owned_child_and_cannot_reopen(self):
        runtime = self.runtime(auto_start=True)
        process = ProcessFixture(); process.timeout_on_wait = True
        with patch.object(runtime,'_probe',side_effect=[None,'TEST-version']),patch.object(runtime,'_tags_ready',return_value=True),patch('orchestration.runtime.subprocess.Popen',return_value=process):
            runtime.ensure_running()
        self.assertTrue(runtime.close()['stopped'])
        self.assertEqual(process.terminated,1); self.assertEqual(process.killed,1)
        self.assertEqual(process.waits,[5,5])
        with self.assertRaisesRegex(PlannerUnavailable,'closed'): runtime.ensure_running()

    def test_concurrent_ensure_starts_at_most_one_owned_child(self):
        runtime = self.runtime(auto_start=True)
        process = ProcessFixture()
        calls = 0
        started = threading.Event()
        def probe(**kwargs):
            nonlocal calls
            calls += 1
            if calls==1: return None
            started.set()
            return 'TEST-version'
        with patch.object(runtime,'_probe',side_effect=probe),patch.object(runtime,'_tags_ready',return_value=True),patch('orchestration.runtime.subprocess.Popen',return_value=process) as spawn:
            with ThreadPoolExecutor(max_workers=2) as pool:
                results = list(pool.map(lambda _:runtime.ensure_running(),range(2)))
            self.assertTrue(started.is_set()); self.assertEqual(spawn.call_count,1)
            self.assertTrue(all(result['owned'] for result in results)); runtime.close()

    def test_probe_uses_version_endpoint_bounded_response_and_disables_proxy(self):
        runtime = self.runtime()
        opener = Mock()
        response = BytesIO(b'{"version":"TEST-version"}')
        opener.open.return_value = response
        with patch('orchestration.runtime.urllib.request.build_opener',return_value=opener) as factory:
            self.assertEqual(runtime._probe(timeout=5),'TEST-version')
            request = opener.open.call_args.args[0]
            self.assertEqual(request.full_url,'http://127.0.0.1:11434/api/version')
            self.assertEqual(opener.open.call_args.kwargs['timeout'],2)
            self.assertEqual(factory.call_args.args[0].proxies,{})
            self.assertTrue(response.closed)
        opener.open.return_value = BytesIO(b'x'*4097)
        with patch('orchestration.runtime.urllib.request.build_opener',return_value=opener):
            self.assertIsNone(runtime._probe())
        runtime.close()

    def test_owned_startup_waits_for_tags_after_version_is_already_responding(self):
        runtime = self.runtime(auto_start=True)
        process = ProcessFixture()
        with patch.object(runtime,'_probe',side_effect=[None,'TEST-version','TEST-version']) as version,\
             patch.object(runtime,'_tags_ready',side_effect=[False,True]) as tags,\
             patch('orchestration.runtime.subprocess.Popen',return_value=process) as spawn,\
             patch('orchestration.runtime.time.sleep'):
            result = runtime.ensure_running()
            self.assertTrue(result['running']); self.assertTrue(result['ready']); self.assertTrue(result['owned'])
            self.assertEqual(version.call_count,3); self.assertEqual(tags.call_count,2)
            self.assertEqual(spawn.call_count,1)
            runtime.close()

    def test_existing_unready_daemon_is_never_replaced_or_stopped(self):
        runtime = self.runtime(auto_start=True)
        with patch.object(runtime,'_probe',return_value='TEST-version'),\
             patch.object(runtime,'_tags_ready',return_value=False),\
             patch('orchestration.runtime.subprocess.Popen') as spawn:
            result = runtime.ensure_running()
            self.assertTrue(result['running']); self.assertFalse(result['ready']); self.assertFalse(result['owned'])
            self.assertEqual(result['path_verification'],'unknown')
            self.assertEqual(runtime.close(),{'stopped':False,'owned':False}); spawn.assert_not_called()

    def test_http_probe_distinguishes_version_ready_from_transient_tags_failure(self):
        runtime = self.runtime()
        failure_body = BytesIO(b'{"error":"TEST-only GPU discovery is not ready"}')
        failure = urllib.error.HTTPError(runtime.endpoint+'/api/tags',500,'TEST not ready',{},failure_body)
        version1,version2 = BytesIO(b'{"version":"TEST-version"}'),BytesIO(b'{"version":"TEST-version"}')
        ready = BytesIO(b'{"models":[{"name":"TEST-only:8b"}]}')
        opener = Mock(); opener.open.side_effect = [version1,failure,version2,ready]
        with patch('orchestration.runtime.urllib.request.build_opener',return_value=opener) as factory:
            self.assertEqual(runtime._probe(),'TEST-version')
            self.assertFalse(runtime._tags_ready())
            self.assertTrue(failure_body.closed)
            self.assertEqual(runtime._probe(),'TEST-version')
            self.assertTrue(runtime._tags_ready())
            self.assertEqual([call.args[0].full_url for call in opener.open.call_args_list],
                [runtime.endpoint+'/api/version',runtime.endpoint+'/api/tags']*2)
            self.assertTrue(all(call.kwargs['timeout']<=2 for call in opener.open.call_args_list))
            self.assertTrue(all(call.args[0].proxies=={} for call in factory.call_args_list))
            self.assertTrue(all(response.closed for response in (version1,version2,ready)))
        runtime.close()

    def test_tags_readiness_rejects_invalid_model_list_and_accepts_empty_list(self):
        runtime = self.runtime()
        for body,expected in ((b'{"models":[]}',True),(b'{"models":{}}',False),
                              (b'{"models":[{"name":12}]}',False),(b'{"models":[{}]}',False),
                              (b'{"models":[{"name":""}]}',False),(b'not JSON',False),
                              (b'x'*(2*1024**2+1),False)):
            with self.subTest(body=body[:30]):
                response = BytesIO(body)
                opener = Mock(); opener.open.return_value = response
                with patch('orchestration.runtime.urllib.request.build_opener',return_value=opener):
                    self.assertIs(runtime._tags_ready(timeout=1),expected)
                    self.assertEqual(opener.open.call_args.kwargs['timeout'],1)
                    self.assertTrue(response.closed)
        runtime.close()


if __name__=='__main__': unittest.main()
