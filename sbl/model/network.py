"""流式网络。state 属于一条音频流，在新录音开始时必须重建。"""

import torch
import torch.nn.functional as F
from torch import nn

from sbl.config import CONTROL, HOP, IMU_HOP, Config

from .acoustic import Acoustic, StreamingSTFT
from .control import Interaction, Mixer
from .motion import MotionTokens
from .tracking import Tracker, reorder


class SoundBubble(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        cfg = cfg or Config()
        self.cfg = cfg
        self.stft = StreamingSTFT()
        self.acoustic = Acoustic(cfg)
        self.tracker = Tracker()
        self.tokens = MotionTokens(cfg)
        self.interaction = Interaction(cfg)
        self.mixer = Mixer(cfg.refine)
        # 普通 MMCSG 不监督距离。只有经过距离监督的 checkpoint 才打开该先验。
        self.register_buffer("range_trained", torch.tensor(False))

    def enroll(self, mono):
        """输入单人 48 kHz [B,N] 录音，返回当前模型空间内的参考向量。"""
        if mono.shape[-1] < HOP * 2:
            raise ValueError("注册语音至少需要两个 hop")
        length = mono.shape[-1] // HOP * HOP
        ref = self.stft.analysis(mono[:, :length], {})
        weight = ref.abs().mean(-1, keepdim=True)
        return F.normalize((self.acoustic.voiceprint(ref) * weight).sum(1), dim=-1)

    def forward(self, audio, imu, imu_valid=None, state=None, enrollment=None):
        """audio [B,2,T*480], imu [B,T*10,6]，返回的波形含一个 hop 固定延迟。"""
        if audio.ndim != 3 or audio.shape[1] != 2 or not audio.shape[-1] or audio.shape[-1] % HOP:
            raise ValueError("请输入 [batch,2,T*480] 形状的音频")
        batch, t = audio.shape[0], audio.shape[-1] // HOP
        if imu.shape != (batch, t * IMU_HOP, 6):
            raise ValueError("IMU 应为 [batch,T*10,6]")
        if imu_valid is None:
            imu_valid = torch.ones(imu.shape[:2], dtype=torch.bool, device=imu.device)
        if imu_valid.shape != imu.shape[:2]:
            raise ValueError("IMU 有效性掩码维度错误")
        if state is None:
            state = {}
        src, voice, obs = self.acoustic(self.stft.analysis(audio, state), state)
        track = state.setdefault("track", {})
        pending = state.setdefault("pending", [])
        # A9 的频谱从不等待后续控制预测。C5 的新设置从下一个短帧开始生效。
        ordered, controls = [], []
        gain = state.get("gain", audio.new_ones(batch, src.size(2)))
        desired = state.get("desired", gain)
        ctx = state.get("context", audio.new_zeros(*gain.shape, 2))
        for i in range(t):
            order, new = self.tracker.assign(voice[:, i], obs[:, i], track)
            spk = reorder(voice[:, i], order)
            feature = reorder(obs[:, i], order)
            ids = track["ids"]
            desired = torch.where(new, torch.ones_like(desired), desired)
            gain = torch.where(new, desired, torch.lerp(gain, desired, 0.22))
            ctx = ctx.masked_fill(new[..., None], 0)
            ordered.append((reorder(src[:, i], order), spk, feature, gain, ids, ctx))
            sl = slice(i * IMU_HOP, (i + 1) * IMU_HOP)
            pending.append((feature, spk, ids, imu[:, sl], imu_valid[:, sl]))
            if len(pending) == CONTROL:
                features, vectors, seen, motion, valid = zip(*pending, strict=True)
                active = (torch.stack(seen) == ids)[..., None].float()
                weight = active / active.sum(0).clamp_min(1)
                summary = (torch.stack(features) * weight).sum(0)
                signature = F.normalize((torch.stack(vectors) * weight).sum(0), dim=-1)
                token, role, confidence = self.tokens(
                    summary,
                    signature,
                    torch.cat(motion, 1),
                    torch.cat(valid, 1),
                    ids,
                    state,
                    enrollment,
                )
                control = self.interaction(
                    token, role, summary, confidence, ids, state["history"], self.range_trained
                )
                control["durations"] = track["durations"]
                controls.append(control)
                desired = control["desired"]
                ctx = torch.stack(
                    (control["interaction"].sigmoid(), control["owner"].sigmoid()), -1
                )
                pending.clear()
        state.update(gain=gain, desired=desired, context=ctx)
        spec, voices, values, gains, ids, context = [
            torch.stack(part, dim=1) for part in zip(*ordered, strict=True)
        ]
        enhanced = self.mixer(spec, gains, voices, context)
        output = self.stft.synthesis(enhanced, state)
        result = {
            "wave": output,
            "source_spec": spec,
            "enhanced": enhanced,
            "observations": values,
            "vectors": voices,
            "gain": gains,
            "ids": ids,
        }
        if controls:
            result.update(
                {key: torch.stack([c[key] for c in controls], dim=1) for key in controls[0]}
            )
        return result

    def flush(self, state):
        """仅在流结束时调用，补齐最后一个 hop，随后丢弃状态。"""
        tail = state["input_tail"]
        imu = tail.new_zeros(tail.size(0), IMU_HOP, 6)
        return self(torch.zeros_like(tail), imu, imu[..., 0].bool(), state)["wave"]
