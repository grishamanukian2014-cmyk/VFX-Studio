"""First-launch admission checks; tests must never initiate model downloads."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
import tempfile
from unittest.mock import Mock,patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import desktop_model_setup

class DesktopModelSetupTests(unittest.TestCase):
    def test_missing_weights_start_background_setup(self):
        with tempfile.TemporaryDirectory() as directory:
            registry = Mock()
            registry.get.return_value.status.return_value = {'available': False}
            config = SimpleNamespace(data_dir=Path(directory), default_backend='local',
                python=Path(directory)/'runtime'/'Scripts'/'python.exe',
                backends={'local': {'provider': 'vace_skyreels', 'config': {}}})
            with patch.object(desktop_model_setup.os, 'name', 'nt'), \
                    patch.object(desktop_model_setup.threading, 'Thread') as thread:
                desktop_model_setup.start(config, registry, Path(directory))
                thread.assert_called_once()
                self.assertEqual(thread.call_args.kwargs['name'], 'desktop-model-setup')
                self.assertTrue(thread.call_args.kwargs['daemon'])
                thread.return_value.start.assert_called_once()

    def test_native_h3_uses_its_own_installer_and_model_directories(self):
        root=Path('distribution')
        config=SimpleNamespace(python=Path('native-runtime')/'Scripts'/'python.exe')
        backend={'provider':'minimax_h3','config':{'model_dir':'models/H3',
                 'control_checkpoint':'models/union/union.safetensors'}}
        install,download=desktop_model_setup.setup_commands(config,backend,root)
        self.assertIn(str(root/'install_h3_runtime.ps1'),install)
        self.assertIn(str(root/'download_h3_models.ps1'),download)
        self.assertEqual(download[download.index('-ModelDirectory')+1],'models/H3')
        self.assertEqual(download[download.index('-ControlDirectory')+1],str(Path('models/union')))
        self.assertNotIn(str(root/'download_models.ps1'),download)

    def test_existing_weights_do_not_start_a_downloader(self):
        registry=Mock();registry.get.return_value.status.return_value={'available':True}
        config=SimpleNamespace(default_backend='local',backends={'local':{'provider':'vace_skyreels','config':{}}})
        with patch.object(desktop_model_setup.os,'name','nt'),patch.object(desktop_model_setup.threading,'Thread') as thread:
            desktop_model_setup.start(config,registry,Path('.'))
            thread.assert_not_called()

    def test_other_backends_do_not_download_vace(self):
        config=SimpleNamespace(default_backend='cloud',backends={'cloud':{'provider':'remote','config':{}}})
        with patch.object(desktop_model_setup.os,'name','nt'),patch.object(desktop_model_setup.threading,'Thread') as thread:
            desktop_model_setup.start(config,Mock(),Path('.'))
            thread.assert_not_called()
