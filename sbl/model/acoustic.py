"""A1–A7：因果时频网络、逐源特征与双麦观测。"""

import math

import torch
import torch.nn.functional as F
from torch import nn

from sbl.config import BANDS, FFT, HOP, MIC_CM, RATE, SOURCES


def bands(x):
    # CUDA 的 adaptive pooling 对部分复合形状有限制，统一使用 3D 实数输入。
    return F.adaptive_avg_pool1d(x.reshape(-1, 1, x.shape[-1]), BANDS).reshape(*x.shape[:-1], BANDS)


def full_bins(x):
    return F.interpolate(
        x.reshape(-1, 1, BANDS), FFT // 2 + 1, mode="linear", align_corners=True
    ).reshape(*x.shape[:-1], FFT // 2 + 1)


class StreamingSTFT(nn.Module):
    """平方根 Hann + 50% 重叠。输出延后一个 hop，流结束再补一个零 hop。"""

    def __init__(self):
        super().__init__()
        self.register_buffer("window", torch.hann_window(FFT).sqrt())

    def analysis(self, x, state):
        prev = state.get("input_tail")
        if prev is None:
            prev = torch.zeros_like(x[..., :HOP])
        frames = torch.cat((prev, x), dim=-1).unfold(-1, FFT, HOP)
        state["input_tail"] = x[..., -HOP:].clone()
        return torch.fft.rfft(frames * self.window)

    def synthesis(self, y, state):
        frames = torch.fft.irfft(y, n=FFT) * self.window
        tail = state.get("output_tail")
        if tail is None:
            tail = torch.zeros_like(frames[:, :1, :HOP])
        previous = torch.cat((tail, frames[:, :-1, HOP:]), dim=1)
        state["output_tail"] = frames[:, -1:, HOP:].clone()
        return (previous + frames[..., :HOP]).flatten(1)


class GridBlock(nn.Module):
    """轻量 TF-GridNet 变体：频带双向、时间单向，二者都带残差。"""

    def __init__(self, width):
        super().__init__()
        self.freq_norm = nn.LayerNorm(width)
        self.freq = nn.GRU(width, width // 2, batch_first=True, bidirectional=True)
        self.time_norm = nn.LayerNorm(width)
        self.time = nn.GRU(width, width, batch_first=True)

    def forward(self, x, cache):
        b, t, f, d = x.shape
        h, _ = self.freq(self.freq_norm(x).reshape(b * t, f, d))
        x = x + h.reshape_as(x)
        z = self.time_norm(x).transpose(1, 2).reshape(b * f, t, d)
        h, cache = self.time(z, cache)
        return x + h.reshape(b, f, t, d).transpose(1, 2), cache


class Acoustic(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        w = cfg.width
        self.project = nn.Conv2d(9, w, (1, 3), padding=(0, 1))
        self.grid = nn.ModuleList(GridBlock(w) for _ in range(cfg.blocks))
        self.head = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, 2 * (SOURCES + 1)))
        self.speaker = nn.Sequential(nn.Linear(BANDS, w), nn.SiLU(), nn.Linear(w, 16))
        self.activity = nn.Sequential(nn.Linear(w + 4, w), nn.SiLU(), nn.Linear(w, 4))
        spacing = math.dist(*(MIC_CM[i] for i in cfg.channels)) / 100
        self.max_delay = RATE * spacing / 343.0
        lags = torch.arange(-math.ceil(self.max_delay), math.ceil(self.max_delay) + 1)
        self.register_buffer("lags", lags)

    def voiceprint(self, spectrum):
        h = torch.log1p(10 * bands(spectrum.abs()))
        return F.normalize(self.speaker(h - h.mean(-1, keepdim=True)), dim=-1)

    def observations(self, src, phat, mask):
        # GCC-PHAT 只在物理可达的时延内找峰。只给出沿麦克风基线的投影。
        with torch.no_grad():
            corr = torch.fft.irfft(phat.unsqueeze(-2) * mask, n=FFT)[..., self.lags]
            z = corr / (corr.square().mean(-1, keepdim=True) + 1e-8).sqrt()
            prob = (z * 2).softmax(-1)
            direction = ((prob * self.lags).sum(-1) / self.max_delay).clamp(-1, 1)
            peak = prob.max(-1).values
            ac = torch.fft.irfft(src.abs().square(), n=FFT)
            periodicity, lag = ac[..., RATE // 400 : RATE // 90].max(-1)
            periodicity = (periodicity / ac[..., 0].clamp_min(1e-6)).clamp(0, 1)
            pitch = RATE / (lag + RATE // 400) / 400 * periodicity
        energy = torch.log1p(src.abs().mean(-1) * 10)
        return energy, pitch, periodicity, direction, peak

    def forward(self, spectrum, state):
        # A2: 复谱、幅值、ILD、cos/sin IPD，保留原始两路复谱用于 A7。
        x, y = spectrum.unbind(1)
        ax, ay = x.abs(), y.abs()
        phat = y * x.conj() / (ax * ay).clamp_min(1e-6)
        feat = torch.stack(
            (
                x.real / (1 + ax),
                x.imag / (1 + ax),
                y.real / (1 + ay),
                y.imag / (1 + ay),
                ax.log1p(),
                ay.log1p(),
                ((ax + 1e-4) / (ay + 1e-4)).log().clamp(-5, 5),
                phat.real,
                phat.imag,
            ),
            dim=1,
        )
        h = self.project(bands(feat)).permute(0, 2, 3, 1)
        for i, block in enumerate(self.grid):
            h, state[i] = block(h, state.get(i))
        # A4: K 个语音掩码 + 隐式噪声掩码。实、虚部分别和为 1、0。
        re, im = self.head(h).transpose(-1, -2).chunk(2, dim=-2)
        p = re.softmax(-2)
        imag = 0.3 * im.tanh()
        imag = p * (imag - (p * imag).sum(-2, keepdim=True))
        speech = p[..., :SOURCES, :]
        mask = full_bins(speech)
        src = torch.complex(mask, full_bins(imag[..., :SOURCES, :])) * x.unsqueeze(-2)
        weight = speech * bands(ax).unsqueeze(-2)
        embedding = (weight / weight.sum(-1, keepdim=True).clamp_min(1e-5)) @ h
        vector = self.voiceprint(src)
        energy, pitch, period, direction, peak = self.observations(src, phat, mask)
        extras = torch.stack((energy, pitch, period, peak), -1)
        vad, quality, raw_range, geo = self.activity(torch.cat((embedding, extras), -1)).unbind(-1)
        distance = 0.1 + F.softplus(raw_range)  # 学习的距离代理，真实语料无测距标签
        values = torch.stack(
            (vad, quality, energy, pitch, period, direction, distance, geo, peak), -1
        )
        return src, vector, values
