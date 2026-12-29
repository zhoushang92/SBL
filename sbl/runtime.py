"""CPU、CUDA 与检查点的公共入口。"""

import os
from dataclasses import asdict
from pathlib import Path

import torch

from .config import Config
from .model.network import SoundBubble


def device_for(name, threads):
    if threads < 1:
        raise ValueError("threads 必须为正数")
    torch.set_num_threads(threads)
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA 不可用。请检查 NVIDIA 驱动与 PyTorch CUDA 版本，或明确改用 --device cpu"
            )
        print(
            "GPU:",
            torch.cuda.get_device_name(device),
            "capability:",
            torch.cuda.get_device_capability(device),
        )
        # 实际执行内核、FFT 和反向，不只检查设备枚举。
        probe = torch.ones(1, 960, device=device, requires_grad=True)
        torch.fft.rfft(probe).abs().square().mean().backward()
        torch.cuda.synchronize(device)
    print(
        "PyTorch", torch.__version__, "device", device, "CUDA build", torch.version.cuda, flush=True
    )
    return device


def save_checkpoint(path, model, optimizer, epoch, step):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".pt.tmp")
    torch.save(
        {
            "version": 1,
            "config": asdict(model.cfg),
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "step": step,
        },
        temp,
    )
    os.replace(temp, path)


def restore(path, device):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data["version"] != 1:
        raise ValueError("检查点格式不兼容")
    model = SoundBubble(Config(**data["config"]))
    model.load_state_dict(data["model"])
    return model.to(device), data
