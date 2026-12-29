import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.io import wavfile

from sbl.config import RATE, Config
from sbl.inference import infer
from sbl.model.network import SoundBubble
from sbl.runtime import save_checkpoint


class InferenceTests(unittest.TestCase):
    def test_unlabelled_partial_final_frame(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("audio", "accelerometer", "gyroscope"):
                (root / name / "eval").mkdir(parents=True)
            n = RATE // 2 + 13
            rng = np.random.default_rng(12)
            raw = rng.integers(-6000, 6000, (n, 7), dtype=np.int16)
            wavfile.write(root / "audio/eval/sample.wav", RATE, raw)
            for folder in ("accelerometer", "gyroscope"):
                np.save(root / folder / "eval/sample.npy", np.zeros((500, 3)))
            m = SoundBubble(Config(blocks=1, width=8))
            checkpoint = root / "m.pt"
            save_checkpoint(checkpoint, m, torch.optim.AdamW(m.parameters()), 0, 0)
            args = SimpleNamespace(
                checkpoint=checkpoint,
                root=root,
                split="eval",
                recording=None,
                out=root / "test",
                enroll=None,
                chunk_hops=7,
                offset_ms=0,
            )
            infer(args, torch.device("cpu"))
            rate, wave = wavfile.read(args.out / "sample_enhanced.wav")
            self.assertEqual((rate, wave.shape), (RATE, (n,)))
            with (args.out / "sample_tracks.csv").open(encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 15)
            self.assertTrue(all(row["distance_proxy_m"] == "" for row in rows))
            self.assertEqual(float(rows[-1]["frame_end_s"]), 0.5)
