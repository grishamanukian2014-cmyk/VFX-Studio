"""Server mode validation and residency identity; no model files are loaded."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from cloud_settings import CloudSettings
from models.vace_skyreels.plugin import VaceSkyreelsPlugin


class ServerWorkerSettingsTests(unittest.TestCase):
    def test_default_retains_workers_but_experimental_attention_is_opt_in(self):
        settings=CloudSettings('https://example.test')
        self.assertTrue(settings.persistent_workers)
        self.assertFalse(settings.elastic_attention)

    def test_elastic_requires_explicit_distinct_gpus_and_strict_settings(self):
        for settings in ({'elastic_attention':True}, {'elastic_attention':True,'worker_processes':2,'worker_devices':(0,0)},
                {'persistent_workers':1},{'elastic_attention':'yes'},{'elastic_max_gpus':3},
                {'parallel_min_tokens':0}):
            with self.subTest(settings=settings),self.assertRaises(ValueError):
                CloudSettings('https://example.test',**settings)
        configured=CloudSettings('https://example.test',worker_processes=4,worker_devices=(0,1,2,3),
                                elastic_attention=True,elastic_max_gpus=4)
        self.assertEqual(configured.elastic_max_gpus,4)

    def test_environment_switches_and_invalid_boolean_are_explicit(self):
        values={'VFX_PUBLIC_ORIGIN':'https://example.test','VFX_PERSISTENT_WORKERS':'0',
                'VFX_ELASTIC_ATTENTION':'1','VFX_ELASTIC_MAX_GPUS':'2','VFX_WORKER_PROCESSES':'2',
                'VFX_WORKER_DEVICES':'0,1','VFX_PARALLEL_MIN_TOKENS':'2048'}
        with patch.dict('os.environ',values,clear=True):
            configured=CloudSettings.from_env()
            self.assertFalse(configured.persistent_workers)
            self.assertTrue(configured.elastic_attention)
            self.assertEqual(configured.parallel_min_tokens,2048)
        with patch.dict('os.environ',{**values,'VFX_PERSISTENT_WORKERS':'yes'},clear=True):
            with self.assertRaises(ValueError):CloudSettings.from_env()

    def test_changed_component_invalidates_residency_without_changing_legacy_fingerprint(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);checkpoint=root/'TEST.safetensors';checkpoint.write_bytes(b'TEST-only metadata')
            components=root/'components';components.mkdir();part=components/'config.json';part.write_text('{}')
            config={'checkpoint':str(checkpoint),'components':str(components)}
            plugin=VaceSkyreelsPlugin();first=plugin.status(config)
            part.write_text('{"changed":true}')
            second=plugin.status(config)
            self.assertEqual(first['fingerprint'],second['fingerprint'])
            self.assertNotEqual(first['residency_fingerprint'],second['residency_fingerprint'])


if __name__=='__main__':unittest.main()
