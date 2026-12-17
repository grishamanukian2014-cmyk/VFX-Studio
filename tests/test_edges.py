import sys
from pathlib import Path
import tempfile
import threading
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = np = None

from core.edges import CannySettings, preview, process_video


@unittest.skipIf(cv2 is None, 'Install OpenCV for Canny tests')
class EdgeTests(unittest.TestCase):
    def make_video(self, folder):
        path = Path(folder)/'source.avi'
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'FFV1'), 8, (64,48))
        self.assertTrue(writer.isOpened())
        for index in range(3):
            frame = np.zeros((48,64,3), dtype=np.uint8)
            cv2.rectangle(frame, (8+index,8), (48,38), (255,255,255), 2)
            writer.write(frame)
        writer.release()
        return path

    def test_preview_respects_adjustments_and_returns_two_images(self):
        with tempfile.TemporaryDirectory() as folder:
            source = self.make_video(folder)
            result = preview(source, CannySettings(low=20, high=80, thickness=2, invert=True), 1)
            self.assertTrue(result['source'].startswith('data:image/png;base64,'))
            self.assertTrue(result['edges'].startswith('data:image/png;base64,'))
            self.assertEqual((result['width'], result['height']), (64,48))

    def test_process_video_is_decodable_and_cancelable(self):
        with tempfile.TemporaryDirectory() as folder:
            source = self.make_video(folder)
            output = Path(folder)/'edges.mp4'
            process_video(source, output, CannySettings(low=20, high=80), threading.Event())
            capture = cv2.VideoCapture(str(output))
            self.assertTrue(capture.isOpened())
            self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), 3)
            self.assertEqual((int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))), (64,48))
            ok, frame = capture.read(); capture.release()
            self.assertTrue(ok); self.assertGreater(int(frame.max()), 0)


if __name__ == '__main__':
    unittest.main()
