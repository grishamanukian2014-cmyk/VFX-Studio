import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import unittest
import tempfile
from dataclasses import replace
from core.model_adapter import Frame, Video, Control, GenerationRequest, UnsupportedControl
from models.vace_skyreels import LocalModelFiles, VaceSkyreelsAdapter
from models.vace_skyreels.plugin import VaceSkyreelsPlugin


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.adapter = VaceSkyreelsAdapter(LocalModelFiles(Path('missing-checkpoint'), Path('missing-components')))
        self.video = Video((Frame(16,16, bytes(16*16*3)),), 16)
        self.request = GenerationRequest('test',16,16,1,16,42)

    def test_import_is_lightweight(self):
        self.assertNotIn('torch', sys.modules)
        self.assertNotIn('diffusers', sys.modules)

    def test_no_fake_generation(self):
        with self.assertRaisesRegex(RuntimeError, 'not loaded'):
            self.adapter.generate(self.request)

    def test_no_implicit_download(self):
        with self.assertRaises(FileNotFoundError):
            self.adapter.load()

    def test_single_depth_is_valid(self):
        self.adapter.validate(replace(self.request, controls=(Control('depth',self.video),)))

    def test_reject_unsupported_multicontrol(self):
        with self.assertRaises(UnsupportedControl):
            self.adapter.validate(replace(self.request, source=self.video, controls=(Control('depth',self.video),)))
        with self.assertRaises(UnsupportedControl):
            self.adapter.validate(replace(self.request, controls=(Control('depth',self.video),Control('edges',self.video))))

    def test_camera_control_is_not_invented(self):
        with self.assertRaises(UnsupportedControl):
            self.adapter.validate(replace(self.request, controls=(Control('camera',self.video),)))

    def test_mask_requires_source_and_grayscale(self):
        with self.assertRaises(UnsupportedControl):
            self.adapter.validate(replace(self.request, generation_mask=self.video))
        with self.assertRaises(ValueError):
            self.adapter.validate(replace(self.request, source=self.video, generation_mask=self.video))
        mask = Video((Frame(16,16,bytes(256),'L'),),16)
        self.adapter.validate(replace(self.request, source=self.video, generation_mask=mask))

    def test_temporal_alignment(self):
        with self.assertRaises(ValueError):
            self.adapter.validate(replace(self.request, frame_count=5, source=self.video))
        with self.assertRaises(ValueError):
            self.adapter.validate(replace(self.request, frame_count=2))

    def test_unload_is_idempotent(self):
        self.adapter.unload()
        self.adapter.unload()


class OffloadOptionTests(unittest.TestCase):
    """Construct the real native adapter; never load weights or emulate inference."""
    def setUp(self):
        self.plugin = VaceSkyreelsPlugin()
        self.config = {'checkpoint': 'missing-checkpoint', 'components': 'missing-components',
                       'dtype': 'float16', 'cpu_offload': True, 'offload_mode': 'sequential'}
        self.spec = {'prompt': 'Offload option contract', 'width': 16, 'height': 16,
                     'frames': 1, 'fps': 16, 'seed': 42, 'steps': 1, 'guidance': 1,
                     'inputs': {}, 'options': {}}

    def test_capability_exposes_boolean_on_by_default(self):
        option = self.plugin.describe()['options']['cpu_offload']
        self.assertEqual(option['type'], 'boolean')
        self.assertIs(option['default'], True)
        self.assertIsInstance(option['warning'], str)
        self.assertTrue(option['warning'].strip())

    def test_omitted_option_preserves_config_and_missing_config_defaults_on(self):
        native = self.plugin.create(self.config, {})
        self.assertIsInstance(native, VaceSkyreelsAdapter)
        self.assertIs(native.cpu_offload, True)
        self.assertEqual(native.offload_mode, 'sequential')
        old_config = dict(self.config)
        old_config.pop('cpu_offload')
        self.assertIs(self.plugin.create(old_config, {}).cpu_offload, True)
        disabled = self.plugin.create(dict(self.config, cpu_offload=False), {})
        self.assertIs(disabled.cpu_offload, False)
        self.assertEqual(disabled.offload_mode, 'none')

    def test_explicit_false_selects_native_cuda_mode_without_changing_config(self):
        before = dict(self.config)
        native = self.plugin.create(self.config, {'cpu_offload': False})
        self.assertIs(native.cpu_offload, False)
        self.assertEqual(native.offload_mode, 'none')
        self.assertEqual(self.config, before)
        self.plugin.validate(dict(self.spec, options={'cpu_offload': False}), self.config)
        with self.assertRaises(FileNotFoundError):
            native.load()
        self.assertIsNone(native._pipeline)

    def test_explicit_true_preserves_selected_offload_mode(self):
        for mode in ('sequential', 'model'):
            with self.subTest(mode=mode):
                native = self.plugin.create(dict(self.config, cpu_offload=False, offload_mode=mode),
                                            {'cpu_offload': True, 'dtype': 'bfloat16'})
                self.assertIs(native.cpu_offload, True)
                self.assertEqual(native.offload_mode, mode)
                self.assertEqual(native.dtype, 'bfloat16')

    def test_explicit_true_enables_real_offloading_when_configuration_mode_is_none(self):
        for configured in (True, False):
            with self.subTest(configured=configured):
                config = dict(self.config, offload_mode='none', cpu_offload=configured)
                self.assertEqual(self.plugin.create(config, {}).offload_mode, 'none')
                native = self.plugin.create(config, {'cpu_offload': True})
                self.assertIs(native.cpu_offload, True)
                self.assertEqual(native.offload_mode, 'sequential')
                self.assertEqual(self.plugin.create(config, {'cpu_offload': False}).offload_mode, 'none')

    def test_only_actual_booleans_are_accepted_in_options_and_configuration(self):
        for value in (0, 1, 'false', 'true', None, [], {}):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, 'must be a boolean'):
                    self.plugin.create(self.config, {'cpu_offload': value})
                with self.assertRaisesRegex(ValueError, 'must be a boolean'):
                    self.plugin.validate(dict(self.spec, options={'cpu_offload': value}), self.config)
                with self.assertRaisesRegex(ValueError, 'must be a boolean'):
                    self.plugin.create(dict(self.config, cpu_offload=value), {})

    def test_unknown_options_still_fail(self):
        for options in ({'offload_mode': 'none'}, {'cpu_offload': True, 'pretend_gpu': True}):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, 'Unknown VACE option'):
                self.plugin.validate(dict(self.spec, options=options), self.config)

    def test_offload_option_is_part_of_saved_request_identity(self):
        from core.generation_checkpoint import GenerationCheckpoint, validate_resume
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            checkpoint = folder / 'identity-only.checkpoint'
            checkpoint.write_bytes(b'Path fingerprint fixture; not model weights')
            components = folder / 'identity-only-components'
            components.mkdir()
            backend = {'provider': 'vace_skyreels', 'config': dict(self.config,
                       checkpoint=str(checkpoint), components=str(components))}
            spec = dict(self.spec, options={'cpu_offload': True})
            saved = GenerationCheckpoint(folder / 'output.mp4', spec, backend, self.plugin.describe())
            self.assertTrue(saved.manifest['normalized_spec']['options']['cpu_offload'])
            validate_resume(folder / 'output.mp4', spec, backend, self.plugin.describe())
            with self.assertRaisesRegex(ValueError, 'does not match'):
                validate_resume(folder / 'output.mp4', dict(spec, options={'cpu_offload': False}),
                                backend, self.plugin.describe())


if __name__ == '__main__':
    unittest.main()
