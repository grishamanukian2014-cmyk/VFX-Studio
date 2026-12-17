import struct
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from core.blender_bridge import BlenderBridge, validated_preview


class BlenderBridgeTests(unittest.TestCase):
    def test_preview_replaces_previous_frame_without_assets_or_history(self):
        bridge = BlenderBridge()
        ident = bridge.create('Scene', 1, 30)['id']
        bridge.set_frame(ident, b'first', 1, 'viewport')
        current = bridge.set_frame(ident, b'second', 2, 'viewport')
        self.assertEqual(bridge.image(ident), b'second')
        self.assertNotIn('image', current)
        self.assertEqual(current['frame'], 2)
        self.assertIsNone(current['asset'])
        self.assertIn('?v=', current['image_url'])

    def test_disconnect_and_bounded_sessions(self):
        now = [100.0]
        bridge = BlenderBridge(clock=lambda:now[0])
        ids = [bridge.create('Scene', -1, 12)['id'] for _ in range(5)]
        self.assertEqual(len(bridge.sessions), 4)
        with self.assertRaises(KeyError): bridge.image(ids[0])
        now[0] += 21
        self.assertEqual(bridge.current()['status'], 'disconnected')
        bridge.update(ids[-1], {'status':'live'})
        self.assertEqual(bridge.current()['status'], 'live')

    def test_only_latest_session_visible_and_published_asset_has_no_path(self):
        bridge = BlenderBridge()
        old = bridge.create('Old', 1, 2)['id']
        latest = bridge.create('New', 1, 2)['id']
        bridge.update(old, {'message':'Late response'})
        self.assertEqual(bridge.current()['id'], latest)
        result = bridge.update(latest, {'status':'completed'}, asset={'id':'asset','role':'source','path':'private'})
        asset_revision = result['asset_revision']
        self.assertNotIn('path', result['asset'])
        bridge.update(latest, {'message':'Heartbeat'})
        self.assertEqual(bridge.current()['asset_revision'], asset_revision)
        with self.assertRaises(ValueError): bridge.set_frame(latest,b'late',1,'render')

    def test_validated_png_and_jpeg_and_reject_oversized_header_before_decode(self):
        import cv2
        import numpy as np
        for extension in ('.png','.jpg'):
            original = cv2.imencode(extension,np.full((32,64,3),64,dtype='uint8'))[1].tobytes()
            image = validated_preview(original)
            pixels = cv2.imdecode(np.frombuffer(image,dtype='uint8'),cv2.IMREAD_COLOR)
            self.assertEqual(pixels.shape[:2],(32,64))
        forged = b'\x89PNG\r\n\x1a\n'+struct.pack('>I',13)+b'IHDR'+struct.pack('>II',50000,50000)+b'\0'*9
        for data in (forged,b'broken',b'x'*(2*1024*1024+1)):
            with self.assertRaises(ValueError): validated_preview(data)

    def test_deliveries_survive_session_changes_and_are_bounded(self):
        bridge = BlenderBridge()
        for index in range(20):
            ident = bridge.create('Scene',1,2)['id']
            bridge.update(ident, {'prompt':str(index)}, asset={'id':str(index),'role':'reference'})
        deliveries = bridge.current()['deliveries']
        self.assertEqual(len(deliveries),16)
        self.assertEqual([entry['prompt'] for entry in deliveries],[str(index) for index in range(4,20)])
        self.assertEqual(len({entry['revision'] for entry in deliveries}),16)


if __name__ == '__main__': unittest.main()
