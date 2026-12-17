"""Validate marker mapping and limits without pretending to run Blender."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

ROOT = Path(__file__).resolve().parents[1] / 'blender_addon' / 'vfx_studio_ai'
def load(name):
    spec = importlib.util.spec_from_file_location('_test_controls_' + name, ROOT / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
tracking, depth = load('tracking'), load('depth')


def marker(frame, x=.25, y=.75, muted=False): return NS(frame=frame, co=(x, y), mute=muted)
def track(name='Track', selected=True, markers=None, offset=(0, 0)):
    return NS(name=name, select=selected, markers=markers or [marker(1)], offset=offset)
def clip(tracks):
    return NS(size=(640, 480), fps=23.976, frame_start=100, frame_offset=25, filepath='source.mp4',
              tracking=NS(objects=[NS(name='Camera', tracks=tracks)]))


class BlenderControlTests(unittest.TestCase):
    def test_marker_mapping_preserves_gaps_and_converts_top_left(self):
        document = tracking.tracking_document(clip([track(markers=[marker(1), marker(2, muted=True), marker(4, .75, .25)])]), 100, 103)
        points = document['tracks'][0]['points']
        self.assertEqual([p['frame'] for p in points], [100, 103])
        self.assertEqual((points[0]['x'], points[0]['y']), (.25, .25))
        self.assertEqual((points[1]['x'], points[1]['y']), (.75, .75))
        self.assertEqual(document['source_frame_start'], 75)
        self.assertEqual(document['fps'], 23.976)

    def test_original_footage_offset_aligns_marker_time(self):
        source = clip([track()])
        source.frame_start, source.frame_offset = 101, 8
        document = tracking.tracking_document(source, 101, 103)
        self.assertEqual(document['source_frame_start'], 93)
        point_frame = document['tracks'][0]['points'][0]['frame']
        self.assertEqual(point_frame, 101)
        self.assertAlmostEqual((point_frame - document['source_frame_start']) / document['fps'], 8 / source.fps)

    def test_feature_offset_applies_before_y_flip_and_bounds(self):
        document = tracking.tracking_document(clip([track(offset=(.1, -.1))]), 100, 100)
        point = document['tracks'][0]['points'][0]
        self.assertAlmostEqual(point['x'], .35)
        self.assertAlmostEqual(point['y'], .35)
        with self.assertRaisesRegex(ValueError, 'нет активных'):
            tracking.tracking_document(clip([track(markers=[marker(1, .95, .5)], offset=(.1, 0))]), 100, 100)

    def test_selection_bounds_and_empty_range(self):
        document = tracking.tracking_document(clip([track('A'), track('B', selected=False)]), 100, 100, selected_only=True)
        self.assertEqual(len(document['tracks']), 1)
        with self.assertRaisesRegex(ValueError, 'нет активных'):
            tracking.tracking_document(clip([track(markers=[marker(1, float('nan')), marker(2, 2)])]), 100, 110)
        with self.assertRaises(ValueError): tracking.tracking_document(clip([track()]), 200, 300)

    def test_duplicate_names_on_different_objects_have_unique_ids(self):
        source = clip([track()])
        source.tracking.objects.append(NS(name='Camera', tracks=[track()]))
        ids = [item['id'] for item in tracking.tracking_document(source, 100, 100)['tracks']]
        self.assertEqual(len(set(ids)), 2)

    def test_invalid_clip_timing_and_depth_range_rejected(self):
        source = clip([track()])
        source.fps = float('inf')
        with self.assertRaises(ValueError): tracking.tracking_document(source, 100, 100)
        for near, far in ((1, 1), (2, 1), (-1, 2), (0, float('nan'))):
            with self.assertRaises(ValueError): depth.validate_depth_range(near, far)
        self.assertEqual(depth.validate_depth_range(0, 10), (0, 10))


if __name__ == '__main__': unittest.main()
