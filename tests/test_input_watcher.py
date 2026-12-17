import asyncio
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from core.input_watcher import InputWatcher


class InputWatcherTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.source_id, self.depth_id = 'a' * 32, 'b' * 32
        self.source, self.depth = self.folder / 'source.mp4', self.folder / 'depth.mp4'
        self.source.write_bytes(b'fixture source'); self.depth.write_bytes(b'fixture depth')
        self.assets = SimpleNamespace(folder=self.folder, items={
            self.source_id: {'path': str(self.source), 'role': 'source'},
            self.depth_id: {'path': str(self.depth), 'role': 'depth'}})
        self.now = 0.
        self.watcher = InputWatcher(self.assets, interval=.1, debounce=.35,
                                   verify_interval=1, clock=lambda: self.now)
        self.spec = dict(prompt='fixture', width=32, height=16, frames=17, fps=16,
            steps=2, seed=1, guidance=1, inputs={'source': self.source_id,
                                             'controls': {'depth': self.depth_id}})

    def test_debounced_depth_revision_preserves_other_keys_and_active_request(self):
        original = deepcopy(self.spec)
        first = self.watcher.create(self.spec)
        self.depth.write_bytes(b'changed depth fixture')
        self.watcher.scan()
        self.assertFalse(self.watcher.get(first['id'])['ready'])
        self.assertEqual(self.watcher.get(first['id'])['revision'], 1)
        self.now += .4
        self.watcher.scan()
        second = self.watcher.get(first['id'])
        self.assertEqual(second['revision'], 2)
        self.assertTrue(second['ready'])
        self.assertEqual(set(second['changed_nodes']), {'control:depth', 'prepared:control:depth',
            'conditioning', 'denoise', 'decode', 'final_frames'})
        self.assertEqual(first['keys']['prompt_embeddings'], second['keys']['prompt_embeddings'])
        self.assertEqual(self.spec, original)
        self.assertFalse(second['active_inference_mutated'])
        self.watcher.scan()
        self.assertEqual(self.watcher.get(first['id'])['revision'], 2)

    def test_prompt_edit_reuses_file_hashes_and_changes_only_text_dependents(self):
        first = self.watcher.create(self.spec)
        with patch('core.input_watcher.file_fingerprint', side_effect=AssertionError('unchanged media rehashed')):
            result = self.watcher.update(first['id'], dict(self.spec, prompt='new text'))
        self.assertEqual(result['revision'], 2)
        self.assertEqual(set(result['changed_nodes']), {'prompt', 'prompt_embeddings', 'denoise', 'decode', 'final_frames'})

    def test_periodic_content_verification_and_removal_are_bounded(self):
        with patch('core.input_watcher.stat_identity', return_value=(100, 1, 1, 1, 1)):
            first = self.watcher.create(self.spec)
            self.depth.write_bytes(b'changed without a stat change')
            self.now = .5
            self.watcher.scan()
            self.assertEqual(self.watcher.get(first['id'])['revision'], 1)
            self.now = 1.1
            self.watcher.scan()
            self.assertEqual(self.watcher.get(first['id'])['revision'], 2)
        self.watcher.remove(first['id'])
        self.assertFalse(self.watcher._assets)
        with self.assertRaises(KeyError): self.watcher.get(first['id'])

    def test_missing_files_and_wrong_roles_are_explicit_not_silent_invalidations(self):
        first = self.watcher.create(self.spec)
        self.depth.unlink()
        self.watcher.scan()
        result = self.watcher.get(first['id'])
        self.assertFalse(result['ready'])
        self.assertIn(self.depth_id, result['errors'])
        self.assertEqual(result['revision'], 1)
        with self.assertRaises(ValueError):
            self.watcher.create(dict(self.spec, inputs={'mask': self.source_id}))
        with self.assertRaises(KeyError):
            self.watcher.create(dict(self.spec, inputs={'source': 'c' * 32}))

    def test_arbitrary_path_and_path_escape_rejected(self):
        with self.assertRaises(ValueError):
            self.watcher.create(dict(self.spec, inputs={'source': str(self.source)}))
        self.assets.items[self.source_id]['path'] = str(self.folder.parent / 'escape.mp4')
        with self.assertRaises(ValueError):
            self.watcher.create(self.spec)

    def test_background_monitor_starts_and_stops_without_busy_loop(self):
        async def exercise():
            first = self.watcher.create(self.spec)
            await self.watcher.start()
            self.depth.write_bytes(b'background changed depth')
            await asyncio.sleep(.15)
            self.now += .4
            await asyncio.sleep(.15)
            self.assertEqual(self.watcher.get(first['id'])['revision'], 2)
            await self.watcher.close()
            self.assertIsNone(self.watcher._task)
        asyncio.run(exercise())


if __name__ == '__main__':
    unittest.main()
