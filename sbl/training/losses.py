"""整段 PIT。真实 MMCSG 无源波形/距离真值，相关损失由 strong 门控。"""

import torch
import torch.nn.functional as F

from sbl.config import CONTROL, SOURCES


def mean_masked(x, mask):
    return (x * mask).sum() / mask.expand_as(x).sum().clamp_min(1)


def gather_slots(x, order):
    index = order[:, None, :].reshape(x.size(0), 1, SOURCES, *([1] * (x.ndim - 3)))
    return x.gather(2, index.expand_as(x))


def objective(model, out, batch):
    act, strong = batch["activity"], batch["strong"][:, None, None].float()
    device = act.device
    frames = act.shape[1]
    usable = (frames // CONTROL) * CONTROL

    def pool(x):
        return x[:, :usable].unflatten(1, (-1, CONTROL)).mean(2)

    ref = model.stft.analysis(batch["stems"], {}).transpose(1, 2)
    estimates = out["source_spec"]
    # 代价矩阵的行是参考身份、列是输出槽。匹配本身不参与反传。
    with torch.no_grad():
        vad = out["observations"][..., 0]
        cost = F.softplus(vad).mean(1)[:, None, :] - act.transpose(1, 2) @ vad / frames
        # 两个已知角色与未标注背景用不同的权重；不要求第三路的弱标签恒为静音。
        cost[:, 2, :] *= strong[:, 0]
        corr = ref.detach().abs().transpose(1, 2).flatten(2) @ estimates.detach().abs().transpose(
            1, 2
        ).flatten(2).transpose(1, 2)
        cost -= strong * corr / corr.mean((1, 2), keepdim=True).clamp_min(1e-5)
        perms = model.tracker.perms
        order = perms[cost[:, model.tracker.rows, perms].sum(-1).argmin(-1)]
    obs = gather_slots(out["observations"], order)
    src = gather_slots(estimates, order)
    self_label = (torch.arange(SOURCES, device=device) == 0).float()[None, None]
    known = torch.maximum(strong, (torch.arange(SOURCES, device=device) < 2).float()[None, None])
    occurred = pool(act).clamp(0, 1) * known
    role = gather_slots(out["owner"], order)
    inter = gather_slots(out["interaction"], order)
    risk = gather_slots(out["risk"], order)
    relation = pool(batch["relation"])
    keep = torch.maximum(relation, self_label)
    losses = {}

    def bce(pred, label):
        return F.binary_cross_entropy_with_logits(pred, label.expand_as(pred), reduction="none")

    losses["vad"] = mean_masked(bce(obs[..., 0], act), known)
    losses["owner"] = mean_masked(bce(role, self_label), occurred)
    losses["interaction"] = mean_masked(bce(inter, relation), occurred)
    # 不确定度学习本模型的绝对预测误差，不读取未来的语音活动。
    losses["risk"] = mean_masked(bce(risk, (inter.detach().sigmoid() - relation).abs()), occurred)
    losses["gain"] = mean_masked((gather_slots(out["desired"], order) - keep).square(), occurred)
    # 片段内声纹聚类与区分。无需真实录音的额外注册模板。
    v = gather_slots(out["vectors"], order)
    center = F.normalize((v * act[..., None]).sum(1), dim=-1)
    sim = v @ center.transpose(1, 2)[:, None, :]
    identity = torch.arange(SOURCES, device=device)[None, None].expand_as(act)
    nll = F.cross_entropy((sim * 12).flatten(0, 2), identity.flatten(), reduction="none").view_as(
        act
    )
    losses["voice"] = mean_masked(nll, act * known)
    # 以下四项仅供具有额外真值的样本。对没有参考的真实录音，损失严格为 0。
    active = strong * act
    target_d = batch["distance"][:, None].expand_as(act)
    losses["range"] = mean_masked(F.smooth_l1_loss(obs[..., 6], target_d, reduction="none"), active)
    accuracy = torch.exp(-(obs[..., 6].detach() - target_d).abs() / 0.3)
    residual = (src - ref).abs().mean(-1)
    mag = ref.abs().mean(-1)
    purity = (1 - residual.detach() / mag.clamp_min(0.001)).clamp(0, 1)
    losses["quality"] = mean_masked(bce(obs[..., 7], accuracy) + bce(obs[..., 1], purity), active)
    scale = mag.mean((1, 2), keepdim=True).clamp_min(0.005)
    losses["separation"] = mean_masked(residual / scale, strong)
    mask = torch.maximum(batch["relation"], self_label)
    target = (ref * mask[..., None]).sum(2)
    losses["output"] = mean_masked(
        (out["enhanced"] - target).abs().mean(-1) / scale[:, :, 0], strong[:, :, 0]
    )
    total = (
        losses["vad"]
        + 0.6 * losses["owner"]
        + 0.6 * losses["interaction"]
        + 0.15 * losses["risk"]
        + 0.5 * losses["gain"]
        + 0.2 * losses["voice"]
        + 0.3 * losses["range"]
        + 0.15 * losses["quality"]
        + losses["separation"]
        + 0.5 * losses["output"]
    )
    return total, {k: v.detach() for k, v in losses.items()}
