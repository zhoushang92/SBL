"""C1–C6 和可选 C8。C7 的重叠合成与 A1 共用 StreamingSTFT。"""

import torch
from torch import nn

from sbl.config import BANDS

from .acoustic import full_bins


class Interaction(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.radius = cfg.radius
        self.age = nn.Embedding(cfg.memory, 64)
        self.attention = nn.MultiheadAttention(64, 4, batch_first=True, dropout=0.0)
        self.context = nn.Sequential(
            nn.LayerNorm(64), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 2)
        )
        self.weight = nn.Sequential(nn.Linear(6, 16), nn.SiLU(), nn.Linear(16, 1))

    def forward(self, token, role, obs, confidence, ids, history, calibrated):
        # C1：查询只来自当前时刻，K/V 只包含当前与过去所有人的 token。
        keys = torch.stack([entry[0] for entry in reversed(history)], dim=1)
        invalid = torch.stack([entry[1] != ids for entry in reversed(history)], dim=1)
        keys = (keys + self.age.weight[None, : len(history), None, :]).flatten(1, 2)
        y, _ = self.attention(
            token, keys, keys, key_padding_mask=invalid.flatten(1), need_weights=False
        )
        logit, risk = self.context(token + y).unbind(-1)
        # C2–C4：半径是软先验。弱标注训练缺少测距监督时用中性先验。
        distance = obs[..., 6]
        prior = torch.sigmoid((self.radius - distance) / 0.22)
        geo = confidence * calibrated
        prior = torch.lerp(torch.full_like(prior, 0.5), prior, geo)
        owner = role.sigmoid()
        p, uncertainty = logit.sigmoid(), risk.sigmoid()
        inputs = torch.stack((p, owner, prior, geo, obs[..., 1].sigmoid(), uncertainty), dim=-1)
        residual = self.weight(inputs).squeeze(-1)
        learned = torch.sigmoid(logit + residual)
        # C5：低置信回退和用户保护。按音频 hop 的平滑在流式循环内完成。
        gain = torch.lerp(learned, prior, uncertainty)
        gain = torch.maximum(gain, owner)
        gain = torch.where(owner > 0.85, torch.ones_like(gain), gain)
        return {"owner": role, "interaction": logit, "risk": risk, "desired": gain, "prior": prior}


class Mixer(nn.Module):
    def __init__(self, refine):
        super().__init__()
        self.refine = nn.Linear(18, 2 * BANDS) if refine else None

    def forward(self, src, gain, voice, context):
        if self.refine is not None:
            # C8 是合成前的条件复掩码修正，替换原频谱。增益仍然只施加一次。
            update = self.refine(torch.cat((voice, context), -1)).tanh() * 0.2
            real, imag = update.chunk(2, dim=-1)
            src = src * torch.complex(1 + full_bins(real), full_bins(imag))
        return (src * gain[..., None]).sum(dim=2)
