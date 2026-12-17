import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import tempfile
import unittest
try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
from core.media import read_video, write_video


@unittest.skipIf(cv2 is None, 'Install media dependencies to run video tests')
class MediaTests(unittest.TestCase):
    def test_portrait_file_accepts_automatic_model_size(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'portrait.avi'
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'FFV1'), 16, (270,480))
            self.assertTrue(writer.isOpened())
            writer.write(np.zeros((480,270,3), dtype='uint8'))
            writer.release()
            video = read_video(path,272,480,1,16)
            self.assertEqual((video.frames[0].width,video.frames[0].height),(272,480))

    def test_mask_polarity_and_short_clip(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'mask.avi'
            writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'FFV1'),16,(32,32))
            self.assertTrue(writer.isOpened())
            frame=np.zeros((32,32,3),dtype='uint8')
            frame[:,16:]=255
            for _ in range(5): writer.write(frame)
            writer.release()
            mask=read_video(path,32,32,5,16,mask=True,black_generates=True)
            self.assertEqual(mask.frames[0].pixels[0],255)
            self.assertEqual(mask.frames[0].pixels[31],0)
            with self.assertRaises(ValueError): read_video(path,32,32,9,16)
            boxed = read_video(path,64,32,1,16)
            self.assertEqual(boxed.frames[0].pixels[:3], bytes([128]*3))
            for black in (True,False):
                boxed_mask = read_video(path,64,32,1,16,mask=True,black_generates=black)
                self.assertEqual(boxed_mask.frames[0].pixels[0],255)


if __name__=='__main__': unittest.main()
