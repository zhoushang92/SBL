import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from sbl.config import Config
from sbl.data.mmcsg import Clips
from sbl.model.network import SoundBubble
from sbl.runtime import restore, save_checkpoint

from .losses import objective


def run_epoch(model, loader, device, optimizer=None, max_steps=0):
    model.train(optimizer is not None)
    samples, stats, steps = 0, {}, 0
    for items in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in items.items()}
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
            # 单独记录此 checkpoint 是否见过测距标签。
            model.range_trained.logical_or_(batch["strong"].any())
        with torch.set_grad_enabled(optimizer is not None):
            out = model(batch["audio"], batch["imu"], batch["imu_valid"])
            total, metrics = objective(model, out, batch)
            if not torch.isfinite(total):
                raise FloatingPointError("检测到非有限损失，本次不写检查点")
            if optimizer is not None:
                total.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
                optimizer.step()
        size = len(batch["audio"])
        for key, value in dict(total=total.detach(), **metrics).items():
            stats[key] = stats.get(key, 0.0) + size * value
        samples += size
        steps += 1
        if steps == 1 or steps % 20 == 0:
            print(f"  {steps}/{len(loader)} loss={total.item():.4f}", flush=True)
        if max_steps and steps >= max_steps:
            break
    return {k: round(v.item() / samples, 6) for k, v in stats.items()}, steps


def train(args, device):
    torch.manual_seed(args.seed)
    if args.resume and args.initialize:
        raise ValueError("--resume 和 --initialize 只能选择一项")
    if args.resume or args.initialize:
        model, ckpt = restore(args.resume or args.initialize, device)
        cfg = model.cfg
    else:
        cfg = Config(
            channels=tuple(args.channels),
            width=args.width,
            blocks=args.blocks,
            refine=args.refine,
            use_imu=not args.no_imu,
        )
        model = SoundBubble(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    first, step = 1, 0
    if args.resume:
        optimizer.load_state_dict(ckpt["optimizer"])
        first, step = ckpt["epoch"] + 1, ckpt["step"]
    if args.weak_only:
        model.range_trained.fill_(False)
    loaders = {}
    for split in ["train", "dev"]:
        if split == "dev" and (args.skip_dev or not (Path(args.root) / "audio" / "dev").is_dir()):
            continue
        data = Clips(args.root, split, cfg, args.seconds, args.offset_ms, args.weak_only)
        loaders[split] = DataLoader(
            data,
            batch_size=args.batch_size,
            shuffle=split == "train",
            num_workers=args.workers,
            pin_memory=device.type == "cuda",
        )
        print(f"{split}: {len(data)} clips", flush=True)
    folder = Path(args.out)
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "last.pt").exists() and not args.resume:
        raise FileExistsError("该目录已有 last.pt，请更改 --out 或用 --resume 继续训练")
    print("config:", cfg, "parameters:", sum(p.numel() for p in model.parameters()), flush=True)
    for epoch in range(first, first + args.epochs):
        for split, loader in loaders.items():
            print(f"epoch {epoch} {split}", flush=True)
            stats, steps = run_epoch(
                model, loader, device, optimizer if split == "train" else None, args.max_steps
            )
            if split == "train":
                step += steps
                save_checkpoint(folder / "last.pt", model, optimizer, epoch, step)
            line = json.dumps(dict(epoch=epoch, step=step, split=split, **stats), allow_nan=False)
            with (folder / "metrics.jsonl").open("a", encoding="utf-8") as f:
                f.write(line + "\n")
            print(line, flush=True)
