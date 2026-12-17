"""Numerical benchmark comparison must stream final RGB, not retain a movie."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from core.benchmark import compare_rgb_frames


class StreamingRGBComparisonTests(unittest.TestCase):
    def test_generators_are_consumed_in_lockstep_without_materializing_all_frames(self):
        counts = [0, 0]
        def frames(side):
            for index in range(10000):
                self.assertLessEqual(abs(counts[0]-counts[1]), 1,
                                     'Comparison buffered a full sequence before reading its peer')
                counts[side] += 1
                yield bytes((index % 256, 5, 255))
        report = compare_rgb_frames(frames(0), frames(1))
        self.assertEqual(counts, [10000, 10000])
        self.assertEqual(report['frames'], 10000)
        self.assertEqual(report['rgb_bytes'], 30000)
        self.assertTrue(report['exact'])
        self.assertEqual(report['before_sha256'], report['after_sha256'])
        self.assertIn('UNKNOWN', report['scope'])

    def test_unequal_generator_lengths_reject_either_side_and_empty_input(self):
        for left, right in ((4, 3), (3, 4), (0, 1), (1, 0), (0, 0)):
            with self.subTest(left=left, right=right):
                with self.assertRaisesRegex(ValueError, 'same nonzero frame count'):
                    compare_rgb_frames((b'RGB' for _ in range(left)),
                                       (b'RGB' for _ in range(right)))

    def test_drift_metrics_are_identical_for_streams_and_sequences(self):
        left = [bytes((0, 5, 255)), bytes((23, 70, 99))]
        right = [bytes((0, 8, 255)), bytes((25, 70, 99))]
        streamed = compare_rgb_frames(iter(left), iter(right))
        self.assertEqual(streamed, compare_rgb_frames(left, right))
        self.assertFalse(streamed['exact'])
        self.assertEqual(streamed['max_absolute_8bit'], 3)
        self.assertAlmostEqual(streamed['mse_8bit'], 13/6)


if __name__ == '__main__':
    unittest.main()
