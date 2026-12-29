"""B1–B8：每 100 ms 更新，历史按跟踪槽和 ID 共同索引。"""

import torch
import torch.nn.functional as F
from torch import nn

from sbl.config import MIC_CM


def rotation_matrix(w):
    """弧度旋转向量 -> SO(3)，用 sinc 处理静止时的零角速度。"""
    x, y, z = w.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).view(-1, 3, 3)
    theta = w.norm(dim=-1)[:, None, None] / torch.pi
    return (
        torch.eye(3, device=w.device)
        + torch.sinc(theta) * skew
        + 0.5 * torch.sinc(theta / 2).square() * (skew @ skew)
    )


class MotionTokens(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        a, b = [torch.tensor(MIC_CM[c]) for c in cfg.channels]
        self.register_buffer("baseline", F.normalize(a - b, dim=0))
        self.motion = nn.GRUCell(3 * 4 + 6 + 1, 24)
        self.geometry = nn.Sequential(nn.Linear(24 + 3 + 4, 32), nn.SiLU(), nn.LayerNorm(32))
        self.owner = nn.Linear(16 + 5, 1)
        self.token = nn.Sequential(nn.Linear(32 + 16 + 9 + 2, 64), nn.SiLU(), nn.LayerNorm(64))

    def forward(self, obs, voice, imu, valid, ids, state, enrollment=None):
        b, k, _ = obs.shape
        # B1：设备坐标系中的角速度，假设与麦阵列标定轴一致。不做加速度二重积分。
        valid = valid & self.cfg.use_imu
        count = valid.sum(1, keepdim=True)
        mean = (imu * valid[..., None]).sum(1) / count.clamp_min(1)
        coverage = valid.float().mean(1, keepdim=True)
        step = rotation_matrix(mean[:, 3:] * count / 1000)
        rotation = state["rotation"] @ step if "rotation" in state else step
        state["rotation"] = rotation
        # B2：双麦可观测的只有沿基线的投影，此向量不是完整 3D 坐标。
        axis = rotation @ self.baseline
        vad, quality, _, _, _, projection, distance, geo, peak = obs.unbind(-1)
        confidence = geo.sigmoid() * peak.sqrt() * quality.sigmoid()
        position = (distance * projection)[..., None] * axis[:, None, :]
        same = (state.get("motion_ids", ids) == ids)[..., None]
        old = torch.where(same, state.get("position", position), position)
        # B3–B4：按观测可信度平滑，并提取 0.1、0.2、0.4 秒跨度的位移。
        position = torch.lerp(old, position, 0.08 + 0.92 * confidence[..., None])
        past = state.get("positions", [])
        deltas = []
        for lag in (1, 2, 4):
            if len(past) >= lag:
                last, past_ids = past[-lag]
                delta = (position - last) * (ids == past_ids)[..., None] / (0.1 * lag)
            else:
                delta = torch.zeros_like(position)
            deltas.append(delta)
        state["positions"] = (past + [(position, ids)])[-4:]
        state["position"] = position
        motion_input = torch.cat((mean[:, :3] / 9.81, mean[:, 3:], coverage), -1)
        z = torch.cat([position, *deltas, motion_input[:, None].expand(-1, k, -1)], dim=-1)
        h = state.get("motion")
        h = None if h is None else (h * same).flatten(0, 1)
        h = self.motion(z.flatten(0, 1), h).view(b, k, -1)
        state["motion"], state["motion_ids"] = h, ids
        geom = self.geometry(
            torch.cat(
                (h, position, torch.stack((projection, distance, confidence, peak), -1)), dim=-1
            )
        )
        # B7：声纹相似度是可选条件；缺少注册音频时只预测佩戴者角色。
        sim = (
            torch.zeros_like(vad)
            if enrollment is None
            else F.cosine_similarity(voice, enrollment[:, None], dim=-1)
        )
        role = self.owner(torch.cat((voice, obs[..., :5]), -1)).squeeze(-1)
        if enrollment is not None:
            role = role + 6 * (sim - 0.75)
        token = self.token(
            torch.cat((geom, voice, obs, sim[..., None], role.sigmoid()[..., None]), dim=-1)
        )
        # B8：只保留最近 memory 组，过期 ID 对应的 key/value 在注意力中屏蔽。
        state["history"] = (state.get("history", []) + [(token, ids)])[-self.cfg.memory :]
        return token, role, confidence
