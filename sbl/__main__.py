"""在 SBL 目录运行 python -m sbl --help。"""

import argparse
import sys
from pathlib import Path

from .config import RATE, Config


def cli():
    p = argparse.ArgumentParser(description="SBL | 对话交互驱动的双麦动态声泡")
    sub = p.add_subparsers(dest="command", required=True)

    def add(name, help_text):
        return sub.add_parser(
            name,
            help=help_text,
            description=help_text,
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        )

    gen = add("generate", "生成模拟 MMCSG 目录，拒绝覆盖非空目录")
    check = add("inspect", "校验通道、采样率、IMU 长度和可选训练标注")
    status = add("doctor", "测试设备上的 FFT、GRU、注意力和反向传播")
    fit = add("train", "训练并在 dev 上验证")
    infer = add("infer", "分块生成单声道 WAV 和逐源增益 CSV")
    for cmd in (gen, check, fit, infer):
        cmd.add_argument("--root", default="data/mock", type=Path, help="含 audio/ 的 MMCSG 根目录")
    for cmd in (gen, fit):
        cmd.add_argument(
            "--seconds", default=6.0 if cmd is gen else 2.0, type=float, help="录音或训练窗口的秒数"
        )
        cmd.add_argument("--seed", default=42, type=int)
    gen.add_argument("--count", default=4, type=int, help="模拟 train 的录音条数")
    for cmd in (status, fit, infer):
        cmd.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
        cmd.add_argument("--threads", type=int, default=4, help="CPU 算子线程数")
    for cmd in (check, fit, infer):
        cmd.add_argument("--offset-ms", type=int, default=0, help="正值表示向后取 IMU 样本")
    for cmd in (check, fit):
        cmd.add_argument(
            "--channels", type=int, nargs=2, default=[3, 4], help="零基通道编号，第一路为参考"
        )
        cmd.add_argument("--no-imu", action="store_true", help="显式进行无 IMU 消融")
    check.add_argument("--split", default="train")
    check.add_argument("--labels", action="store_true", help="要求存在可解析的 RTTM 或 TSV")
    fit.add_argument("--out", type=Path, default=Path("runs/baseline"))
    fit.add_argument("--batch-size", type=int, default=2)
    fit.add_argument("--workers", type=int, default=0)
    fit.add_argument("--epochs", type=int, default=1, help="本次新增训练轮数")
    fit.add_argument("--max-steps", type=int, default=0, help="每个分区每轮最多批数，0 表示全部")
    fit.add_argument("--lr", type=float, default=1e-3)
    fit.add_argument("--width", type=int, default=24)
    fit.add_argument("--blocks", type=int, default=2)
    fit.add_argument(
        "--weak-only", action="store_true", help="忽略合成数据附加的监督，走真实语料路径"
    )
    fit.add_argument("--refine", action="store_true", help="启用 C8 条件掩码")
    fit.add_argument("--skip-dev", action="store_true")
    fit.add_argument("--resume", type=Path, help="恢复模型配置、训练权重、优化器和步数")
    fit.add_argument("--initialize", type=Path, help="沿用模型配置和参数，重置优化器")
    infer.add_argument("--checkpoint", required=True, type=Path)
    infer.add_argument("--out", type=Path, default=Path("runs/audio"))
    infer.add_argument("--split", default="dev")
    infer.add_argument("--recording", help="只处理该 ID，不带扩展名")
    infer.add_argument("--chunk-hops", type=int, default=20, help="文件重放时一次送入的 10 ms 帧数")
    infer.add_argument("--enroll", type=Path, help="可选的用户单人 48 kHz 单声道 WAV")
    args = p.parse_args()
    for key in ("chunk_hops", "batch_size", "epochs", "lr", "threads"):
        if getattr(args, key, 1) <= 0:
            p.error(f"{key} 必须为正")
    if getattr(args, "max_steps", 0) < 0 or getattr(args, "workers", 0) < 0:
        p.error("max-steps 与 workers 不可为负数")
    return args


def main():
    args = cli()
    if args.command == "generate":
        from .data.synthetic import generate

        return generate(args.root, args.seconds, args.count, args.seed)
    if args.command == "inspect":
        from .data.mmcsg import Recording, audio_files, speech_labels

        cfg = Config(channels=tuple(args.channels), use_imu=not args.no_imu)
        files = audio_files(args.root, args.split)
        for path in files:
            r = Recording(path, cfg, args.offset_ms)
            r.read(0, min(100, r.frames))
            label = (
                speech_labels(r.root, r.split, r.name, r.frames)[1] if args.labels else "unchecked"
            )
            print(
                f"{r.name}: 7ch @ 48000 Hz -> {cfg.channels}, {r.samples / RATE:.3f}s, IMU delta(ms)={r.deltas}, labels={label}"
            )
        print(f"OK: {len(files)} recordings. 时长检查不能证明绝对时间同步。")
        return
    from .runtime import device_for

    device = device_for(args.device, args.threads)
    if args.command == "doctor":
        import torch

        from .model.network import SoundBubble

        model = SoundBubble(Config(refine=True)).to(device)
        x = torch.randn(1, 2, 9600, device=device) * 0.1
        z = model(x, torch.zeros(1, 200, 6, device=device))
        (z["wave"].abs().mean() + z["interaction"].square().mean()).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
        print("OK: forward + backward", tuple(z["wave"].shape))
    if args.command == "train":
        from .training.engine import train

        train(args, device)
    if args.command == "infer":
        from .inference import infer

        infer(args, device)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, FileExistsError, RuntimeError) as exc:
        sys.exit(f"SBL: {exc}")
