import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from sbl.config import HOP, RATE, Config
from sbl.data.mmcsg import Clips, Recording, audio_files, speech_labels
from sbl.data.synthetic import generate


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name) / "模拟数据"
        generate(cls.root, seconds=1.2, count=1)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_pairs_and_targets(self):
        data = Clips(self.root, "train", Config(), 0.6)
        self.assertEqual(len(data), 2)
        ex = data[0]
        self.assertTrue(ex["strong"])
        self.assertEqual(ex["imu"].shape, (600, 6))
        self.assertEqual(ex["stems"].shape, (3, 28800))
        self.assertLess(np.std(ex["audio"][0] - ex["stems"].sum(0)), 0.003)
        self.assertTrue(ex["imu_valid"].all())
        self.assertTrue(data[1]["activity"][:, 1].any())
        with self.assertRaises(FileExistsError):
            generate(self.root)

    def test_real_layout_and_tsv(self):
        # 无扩展真值、无 RTTM、短尾帧、IMU 转置输入。
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for folder in ("audio", "accelerometer", "gyroscope", "transcriptions"):
                (root / folder / "train").mkdir(parents=True)
            path = root / "audio/train/record.wav"
            wave = np.zeros((RATE - 50, 7), np.int16)
            wave[:, 5] = 16384
            wavfile.write(path, RATE, wave)
            sensor = np.arange(3000, dtype=np.float32).reshape(-1, 3)
            np.save(root / "accelerometer/train/record.npy", sensor.T)
            np.save(root / "gyroscope/train/record.npy", sensor)
            (root / "transcriptions/train/record.tsv").write_text(
                "0.0\t0.3\tOK\t0\n0.25\t0.6\tA\tOTHER\n"
            )
            cfg = Config(channels=(5, 1))
            ex = Clips(root, "train", cfg, 1.0, offset_ms=2)[0]
            self.assertFalse(ex["strong"])
            self.assertEqual(ex["activity"][26].tolist(), [1, 1, 0])
            self.assertEqual(ex["activity"][30].tolist(), [0, 1, 0])
            self.assertEqual(ex["audio"][:, 0].tolist(), [0.5, 0])
            self.assertTrue(np.all(ex["audio"][:, -50:] == 0))
            self.assertEqual(ex["imu"][0].tolist(), [6, 7, 8, 6, 7, 8])
            self.assertEqual(ex["imu_valid"].sum(), 998)
            np.save(root / "gyroscope/train/record.npy", np.zeros((1100, 3)))
            with self.assertRaisesRegex(ValueError, "record.*gyroscope"):
                Recording(path, cfg)
            self.assertFalse(Recording(path, Config(use_imu=False)).read(0, 1)["imu_valid"].any())

    def test_rttm_and_windows(self):
        path = audio_files(self.root, "dev")[0]
        r = Recording(path, offset_ms=-4)
        labels, kind = speech_labels(r.root, r.split, r.name, r.frames)
        self.assertTrue(kind.endswith(".rttm"))
        self.assertTrue(labels[:, 0].any() and labels[:, 1].any())
        start = r.read(0, 11)
        self.assertFalse(start["imu_valid"][:4].any())
        piece = r.read(4, 7)
        np.testing.assert_array_equal(piece["imu"], start["imu"][40:])
        np.testing.assert_array_equal(piece["audio"], start["audio"][:, 4 * HOP :])
        with self.assertRaises(ValueError):
            Config(channels=(2, 2))
