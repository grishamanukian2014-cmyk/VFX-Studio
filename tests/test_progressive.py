from pathlib import Path
import sys
import tempfile
import unittest
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from core.generation_checkpoint import GenerationCheckpoint
from core.model_adapter import Frame
from core.progressive import ProgressiveResult, ProgressiveStore, frame_png


class ProgressiveTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.output = self.folder / 'result.mp4'
        spec = dict(prompt='fixture', width=32, height=16, frames=34, fps=16, seed=1, steps=2)
        self.checkpoint = GenerationCheckpoint(self.output, spec, {'provider': 'fixture', 'config': {}},
            {'default_chunk_frames': 17, 'frame_multiple': 4, 'frame_offset': 1})
        self.reader = ProgressiveResult(self.output)

    def frames(self, count, base):
        return tuple(Frame(32, 16, bytes([base + index]) * (32 * 16 * 3)) for index in range(count))

    def test_only_committed_exact_final_frames_are_exposed_before_mp4_exists(self):
        self.assertFalse(self.reader.status()['available'])
        first = self.frames(17, 0)
        self.checkpoint.commit(1, first, 'fixture')
        status = self.reader.status()
        self.assertEqual((status['completed_frames'], status['latest_frame']), (17, 16))
        self.assertEqual(status['kind'], 'final_committed_frames')
        self.assertFalse(self.output.exists())
        self.assertEqual(self.reader.frame(16).pixels, first[-1].pixels)
        (self.checkpoint.directory / 'chunk-000002.rgb').write_bytes(b'uncommitted data')
        with self.assertRaises(KeyError): self.reader.frame(17)

    def test_timeline_overlap_anchor_is_not_displayed_twice(self):
        first, second, third = self.frames(17, 0), self.frames(17, 100), self.frames(2, 200)
        self.checkpoint.commit(1, first, 'fixture')
        self.checkpoint.commit(2, second, 'fixture')
        self.checkpoint.commit(3, third, 'fixture')
        expected = (*first, *second[1:], *third[1:])
        self.assertEqual(self.reader.status()['completed_frames'], 34)
        self.assertEqual([self.reader.frame(index).pixels for index in range(34)],
                         [frame.pixels for frame in expected])
        self.assertEqual(self.reader.status()['chunks'][1],
            {'ordinal': 2, 'first_frame': 17, 'last_frame': 32, 'frame_count': 16})

    def test_lossless_png_decodes_to_exact_rgb_pixels(self):
        frame = Frame(2, 2, bytes((255, 0, 10, 3, 255, 0, 0, 5, 255, 12, 13, 14)))
        encoded = frame_png(frame)
        decoded = cv2.imdecode(np.frombuffer(encoded, dtype='uint8'), cv2.IMREAD_COLOR)
        self.assertEqual(cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB).tobytes(), frame.pixels)
        gray = Frame(2, 2, b'1234', 'L')
        self.assertEqual(cv2.imdecode(np.frombuffer(frame_png(gray), dtype='uint8'), cv2.IMREAD_GRAYSCALE).tobytes(), gray.pixels)

    def test_corrupt_committed_data_cannot_be_exposed_even_after_cached_read(self):
        self.checkpoint.commit(1, self.frames(17, 0), 'fixture')
        self.reader.frame(0)
        path = self.checkpoint.directory / 'chunk-000001.rgb'
        data = bytearray(path.read_bytes()); data[0] ^= 255; path.write_bytes(data)
        with self.assertRaisesRegex(ValueError, 'checksum'): self.reader.frame(0)
        path.write_bytes(b'truncated')
        with self.assertRaisesRegex(ValueError, 'length'): self.reader.status()

    def test_managed_reader_paths_and_memory_budget_are_bounded(self):
        store = ProgressiveStore(self.folder, capacity=2)
        with self.assertRaises(KeyError): store.reader('../escape')
        for char in 'abc': store.reader(char * 32)
        self.assertEqual(len(store._readers), 2)
        self.checkpoint.commit(1, self.frames(17, 0), 'fixture')
        with self.assertRaisesRegex(ValueError, 'budget'):
            ProgressiveResult(self.output, max_frame_bytes=1).frame(0)
        for index in (-1, 1.5, True):
            with self.assertRaises(ValueError): self.reader.frame(index)


if __name__ == '__main__':
    unittest.main()
