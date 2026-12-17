import copy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from core.tracking import parse_tracking, tracking_metadata


def document():
    return {'format': 'vfx-studio-tracking', 'version': 1, 'width': 640, 'height': 480,
            'fps': 24, 'frame_start': 10, 'frame_end': 14,
            'coordinates': 'normalized_top_left', 'source_name': 'Клип.mp4',
            'source_frame_start': 10, 'tracks': [
                {'id': 'camera:point-1', 'name': 'Точка 1', 'points': [
                    {'frame': 14, 'x': 1, 'y': 0}, {'frame': 10, 'x': .2, 'y': .3}]}]}


def encode(value):
    return json.dumps(value, ensure_ascii=False).encode('utf-8')


class TrackingTests(unittest.TestCase):
    def test_sorts_existing_samples_and_preserves_untracked_gaps(self):
        parsed = parse_tracking(encode(document()))
        points = parsed['tracks'][0]['points']
        self.assertEqual([point['frame'] for point in points], [10, 14])
        self.assertEqual(len(points), 2, 'Missing markers must never be fabricated or interpolated')
        self.assertEqual(points[1], {'frame': 14, 'x': 1.0, 'y': 0.0})
        self.assertEqual(parsed['source_name'], 'Клип.mp4')
        metadata = tracking_metadata(parsed)
        self.assertEqual((metadata['frames'], metadata['track_count'], metadata['point_count']), (5, 1, 2))
        self.assertEqual(metadata['source_frame_start'], 10)
        self.assertAlmostEqual(metadata['duration'], 5 / 24)

    def test_utf8_bom_and_negative_scene_frames_are_supported(self):
        value = document()
        value.update(frame_start=-2, frame_end=0, source_frame_start=-2)
        value['tracks'][0]['points'] = [{'frame': -2, 'x': .1, 'y': .9}]
        self.assertEqual(parse_tracking(b'\xef\xbb\xbf' + encode(value))['frame_start'], -2)

    def test_rejects_invalid_schema_numbers_and_samples(self):
        cases = []
        for field, invalids in {
            'format': ['arbitrary'], 'version': [True, 2], 'width': [False, 0, 16385],
            'height': [1.5], 'fps': [0, -1, True, 241, float('inf'), float('nan')],
            'frame_start': [1.5, True], 'frame_end': [9],
            'coordinates': ['normalized_bottom_left'], 'source_name': [None, 'x' * 513],
            'source_frame_start': [False, 1048575], 'tracks': [None, []],
        }.items():
            for invalid in invalids:
                value = document(); value[field] = invalid; cases.append((field, value))
        for field, invalids in {'frame': [9, 15, True, 10.5],
                               'x': [-.1, 1.1, True, '0.5', float('nan'), float('inf')],
                               'y': [None, float('-inf')]}.items():
            for invalid in invalids:
                value = document(); value['tracks'][0]['points'][0][field] = invalid
                cases.append(('point.' + field, value))
        for field, invalids in {'id': ['', None, 'x' * 129], 'name': ['', ' '], 'points': [[], None]}.items():
            for invalid in invalids:
                value = document(); value['tracks'][0][field] = invalid
                cases.append(('track.' + field, value))
        for label, value in cases:
            with self.subTest(label=label, value=value):
                with self.assertRaises(ValueError): parse_tracking(encode(value))

    def test_duplicate_ids_or_sample_frames_and_unknown_fields_are_rejected(self):
        duplicate_track = document()
        duplicate_track['tracks'].append(copy.deepcopy(duplicate_track['tracks'][0]))
        duplicate_frame = document()
        duplicate_frame['tracks'][0]['points'].append({'frame': 10, 'x': .5, 'y': .5})
        extra_document = document(); extra_document['path'] = 'C:/arbitrary'
        extra_track = document(); extra_track['tracks'][0]['enabled'] = True
        extra_point = document(); extra_point['tracks'][0]['points'][0]['z'] = .5
        missing = document(); del missing['coordinates']
        for value in [duplicate_track, duplicate_frame, extra_document, extra_track, extra_point, missing]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError): parse_tracking(encode(value))

    def test_bounds_prevent_unbounded_attachment_memory(self):
        data = encode(document())
        with patch('core.tracking.MAX_TRACKING_BYTES', len(data) - 1):
            with self.assertRaises(ValueError): parse_tracking(data)
        with patch('core.tracking.MAX_TRACKS', 1):
            value = document(); second = copy.deepcopy(value['tracks'][0]); second['id'] = 'another'
            value['tracks'].append(second)
            with self.assertRaises(ValueError): parse_tracking(encode(value))
        with patch('core.tracking.MAX_POINTS', 1):
            with self.assertRaises(ValueError): parse_tracking(data)
        for malformed in (b'', b'not json', b'[]', b'{"fps": NaN}', b'\xff', b'[' * 1200):
            with self.subTest(malformed=malformed[:30]):
                with self.assertRaises(ValueError): parse_tracking(malformed)


if __name__ == '__main__': unittest.main()
