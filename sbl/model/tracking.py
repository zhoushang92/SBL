"""A8、A9：小规模候选集一对一匹配，所有样本在所在设备上批量计算。"""

import itertools

import torch
import torch.nn.functional as F
from torch import nn

from sbl.config import SOURCES


def reorder(x, order):
    return torch.gather(x, 1, order[..., None].expand(-1, -1, x.size(-1)))


class Tracker(nn.Module):
    def __init__(self, expiry=200):
        super().__init__()
        self.expiry = expiry
        self.register_buffer("perms", torch.tensor(list(itertools.permutations(range(SOURCES)))))
        self.register_buffer("rows", torch.arange(SOURCES))

    @torch.no_grad()
    def assign(self, spk, obs, state):
        b, k, _ = spk.shape
        direction = obs[..., 5]
        if "centroids" not in state:
            state["centroids"] = spk
            state["angle"] = direction
            state["age"] = torch.zeros_like(direction, dtype=torch.long)
            state["durations"] = torch.zeros(b, k, 2, device=spk.device, dtype=torch.long)
            state["ids"] = self.rows.expand(b, -1)
            state["order"] = self.rows.expand(b, -1)
        age = state["age"]
        vacant = age >= self.expiry
        cost = 1 - state["centroids"] @ spk.transpose(1, 2)
        cost += 0.2 * (state["angle"].unsqueeze(-1) - direction.unsqueeze(1)).abs()
        cost = cost.masked_fill(vacant[..., None], 0)
        cost += 0.035 * (state["order"][..., None] != self.rows)
        order = self.perms[cost[:, self.rows, self.perms].sum(-1).argmin(-1)]
        aligned = reorder(obs, order)
        live = (aligned[..., 0].sigmoid() > 0.35) & (aligned[..., 2] > 0.005)
        new = vacant & live
        # 按 ID 累计发言与停顿帧数。槽位重新启用时从零计数。
        counts = state["durations"].masked_fill(new[..., None], 0)
        state["durations"] = counts + torch.stack((live, ~live & ~vacant), -1)
        alpha = torch.where(new, 1.0, 0.12) * live
        state["centroids"] = F.normalize(
            torch.lerp(state["centroids"], reorder(spk, order), alpha[..., None]), dim=-1
        )
        state["angle"] = torch.lerp(state["angle"], aligned[..., 5], alpha)
        state["age"] = torch.where(live, 0, (age + 1).clamp_max(self.expiry))
        state["ids"] = state["ids"] + new.long() * k
        state["order"] = order
        return order, new
