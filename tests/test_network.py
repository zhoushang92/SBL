import tempfile
import unittest
from pathlib import Path

import torch

from sbl.config import HOP, IMU_HOP, Config
from sbl.model.acoustic import StreamingSTFT
from sbl.model.motion import rotation_matrix
from sbl.model.network import SoundBubble
from sbl.model.tracking import Tracker
from sbl.runtime import restore, save_checkpoint
from sbl.training.losses import objective


def inputs(n, device="cpu"):
    return torch.randn(2, 2, n * HOP, device=device) * 0.04, torch.randn(
        2, n * IMU_HOP, 6, device=device
    )


class NetworkTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(412)
        torch.set_num_threads(2)
        self.cfg = Config(width=12, blocks=1, memory=3, refine=True)

    def test_perfect_overlap_add(self):
        stft = StreamingSTFT()
        state = {}
        x = torch.randn(2, HOP * 11)
        parts = list(x.split(3 * HOP, dim=-1)) + [torch.zeros(2, HOP)]
        restored = [stft.synthesis(stft.analysis(p, state), state) for p in parts]
        torch.testing.assert_close(torch.cat(restored, -1)[:, HOP:], x, atol=2e-6, rtol=2e-6)

    @torch.no_grad()
    def test_streaming_equals_whole_and_bounded(self):
        m = SoundBubble(self.cfg).eval()
        x, u = inputs(65)
        ref = m.enroll(x[:, 0])
        whole = m(x, u, enrollment=ref)
        state, pieces = {}, []
        for a, b in [(0, 1), (1, 10), (10, 17), (17, 21), (21, 47), (47, 65)]:
            pieces.append(
                m(
                    x[..., a * HOP : b * HOP],
                    u[:, a * IMU_HOP : b * IMU_HOP],
                    state=state,
                    enrollment=ref,
                )
            )
        for key in ("wave", "interaction", "desired", "gain", "ids"):
            result = torch.cat([p[key] for p in pieces if key in p], dim=1)
            torch.testing.assert_close(result, whole[key], atol=2e-5, rtol=2e-5)
        self.assertEqual(len(state["history"]), 3)
        self.assertEqual(len(state["pending"]), 5)
        self.assertEqual(m.flush(state).shape, (2, HOP))

    @torch.no_grad()
    def test_future_is_invisible(self):
        m = SoundBubble(self.cfg).eval()
        x, u = inputs(55)
        before = m(x, u)
        x[..., 33 * HOP :] *= -15
        u[:, 33 * IMU_HOP :] += 500
        after = m(x, u)
        for key, size in [("wave", 33 * HOP), ("desired", 3), ("ids", 33), ("gain", 33)]:
            torch.testing.assert_close(before[key][:, :size], after[key][:, :size])

    def test_tracking_and_rotation(self):
        st = {}
        tracker = Tracker(expiry=2)
        vectors = torch.eye(3)[None]
        obs = torch.ones(1, 3, 9)
        tracker.assign(vectors, obs, st)
        order, _ = tracker.assign(vectors[:, [2, 0, 1]], obs, st)
        self.assertEqual(order.tolist(), [[1, 2, 0]])
        for _ in range(2):
            tracker.assign(vectors, obs * 0, st)
        tracker.assign(vectors, obs, st)
        self.assertEqual(st["ids"].tolist(), [[3, 4, 5]])
        self.assertEqual(st["durations"][0, 0].tolist(), [1, 0])
        mat = rotation_matrix(torch.tensor([[0.0, 0.0, torch.pi / 2]]))
        torch.testing.assert_close(
            mat[0, :, 0], torch.tensor([0.0, 1.0, 0.0]), atol=1e-6, rtol=1e-6
        )

    def run_update(self, device):
        m = SoundBubble(self.cfg).to(device)
        x, u = inputs(30, device)
        optimizer = torch.optim.AdamW(m.parameters())
        for strong in (True, False):
            optimizer.zero_grad(set_to_none=True)
            batch = {
                "activity": torch.ones(2, 30, 3, device=device),
                "relation": torch.zeros(2, 30, 3, device=device),
                "strong": torch.tensor([strong, strong], device=device),
                "distance": torch.ones(2, 3, device=device),
                "stems": torch.randn(2, 3, 30 * HOP, device=device) * 0.03,
            }
            out = m(x, u)
            loss, stats = objective(m, out, batch)
            self.assertTrue(torch.isfinite(loss))
            for key in ("output", "separation", "range", "quality"):
                self.assertEqual(stats[key].item() > 0, strong)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "test.pt"
            save_checkpoint(path, m, optimizer, 1, 2)
            loaded, info = restore(path, device)
            self.assertEqual(info["step"], 2)
            for p, q in zip(loaded.parameters(), m.parameters(), strict=True):
                torch.testing.assert_close(p, q)

    def test_cpu_training(self):
        self.run_update("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "本机无可用 CUDA")
    def test_cuda_training(self):
        self.run_update("cuda")

    @torch.no_grad()
    def test_silence_no_imu(self):
        x, u = inputs(25)
        model = SoundBubble(Config(width=8, blocks=1, use_imu=False))
        out = model(x * 0, u)
        self.assertTrue(all(torch.isfinite(t).all() for t in out.values()))
        self.assertEqual(out["wave"].abs().max().item(), 0.0)
        torch.testing.assert_close(model(x, u)["wave"], model(x, u * 0)["wave"])
