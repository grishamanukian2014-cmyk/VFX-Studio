"""Benchmark CLI consumes exact committed RGB, with no inference in these tests."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from benchmark_cli import raw_frames
from core.generation_checkpoint import GenerationCheckpoint
from core.model_adapter import Frame


class BenchmarkRawFramesTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        spec = {'prompt': 'raw RGB fixture', 'width': 16, 'height': 16,
                'frames': 9, 'fps': 16, 'steps': 1, 'guidance': 1, 'seed': 42,
                'inputs': {}}
        capabilities = {'default_chunk_frames': 5, 'frame_multiple': 4, 'frame_offset': 1}
        self.checkpoint = GenerationCheckpoint(self.root/'result.mp4', spec,
            {'provider': 'TEST-RGB-FIXTURE-NOT-INFERENCE', 'config': {}}, capabilities)
        self.frames = tuple(Frame(16, 16, bytes([index])*16*16*3) for index in range(9))

    def commit_all(self):
        self.checkpoint.commit(1, self.frames[:5], 'TEST-NOT-INFERENCE')
        self.checkpoint.commit(2, self.frames[4:], 'TEST-NOT-INFERENCE')

    def test_streams_exact_rgb_and_removes_only_the_overlapping_frame(self):
        self.commit_all()
        frames = raw_frames(self.root)
        self.assertIs(iter(frames), frames)
        self.assertEqual(list(frames), [frame.pixels for frame in self.frames])

    def test_incomplete_result_is_rejected_before_quality_comparison(self):
        self.checkpoint.commit(1, self.frames[:5], 'TEST-NOT-INFERENCE')
        with self.assertRaisesRegex(ValueError, 'fully committed RGB result'):
            next(raw_frames(self.root))

    def test_same_length_corruption_is_detected_before_first_chunk_is_exposed(self):
        self.commit_all()
        path = self.checkpoint.directory/'chunk-000001.rgb'
        content = bytearray(path.read_bytes())
        content[100] ^= 1
        path.write_bytes(content)
        with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
            next(raw_frames(self.root))

    def test_later_chunk_truncation_cannot_produce_a_successful_partial_comparison(self):
        self.commit_all()
        path = self.checkpoint.directory/'chunk-000002.rgb'
        path.write_bytes(path.read_bytes()[:-1])
        frames = raw_frames(self.root)
        self.assertEqual([next(frames) for _ in range(5)], [frame.pixels for frame in self.frames[:5]])
        with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
            next(frames)


if __name__ == '__main__':
    unittest.main()
