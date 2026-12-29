"""离线文件重放流式推理。仅读取 WAV、IMU 与可选的独立注册音频。"""

import csv
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile

from .config import CONTROL, HOP, RATE
from .data.mmcsg import Recording, audio_files, pcm_float, wav
from .runtime import restore


@torch.inference_mode()
def infer(args, device):
    model, _ = restore(args.checkpoint, device)
    model.eval()
    report_distance = model.range_trained.item()
    paths = audio_files(args.root, args.split)
    if args.recording:
        paths = [p for p in paths if p.stem == args.recording]
        if not paths:
            raise ValueError("录音 ID 不存在。请传入不带 .wav 的文件名")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    enrollment = None
    if args.enroll:
        rate, ref = wav(args.enroll)
        if rate != RATE or ref.ndim != 1 or not np.any(ref):
            raise ValueError("注册音频需要非静音的 48 kHz 单声道 WAV")
        enrollment = model.enroll(torch.from_numpy(pcm_float(ref)).unsqueeze(0).to(device))
    for path in paths:
        record = Recording(path, model.cfg, args.offset_ms)
        state, pieces = {}, []
        result = out_dir / (record.name + "_enhanced.wav")
        if result.resolve() == path.resolve():
            raise ValueError("不能覆盖输入文件")
        with (out_dir / (record.name + "_tracks.csv")).open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "frame_end_s",
                    "slot",
                    "track_id",
                    "gain_applied",
                    "vad_p",
                    "owner_p",
                    "interaction_p",
                    "uncertainty",
                    "gain_next",
                    "speech_s",
                    "pause_s",
                    "distance_proxy_m",
                ]
            )
            for start in range(0, record.frames, args.chunk_hops):
                size = min(record.frames - start, args.chunk_hops)
                item = record.read(start, size)
                data = {k: torch.from_numpy(v).unsqueeze(0).to(device) for k, v in item.items()}
                out = model(**data, state=state, enrollment=enrollment)
                pieces.append(out["wave"][0].cpu().numpy())
                ticks = [i for i in range(size) if (start + i + 1) % CONTROL == 0]
                if not ticks:
                    continue
                ctrl = torch.stack((out["owner"], out["interaction"], out["risk"]), -1).sigmoid()
                obs = out["observations"][:, ticks]
                details = (
                    torch.cat(
                        (
                            out["gain"][:, ticks, :, None],
                            obs[..., 0:1].sigmoid(),
                            ctrl,
                            out["desired"][..., None],
                            out["durations"] * (HOP / RATE),
                            obs[..., 6:7],
                        ),
                        -1,
                    )[0]
                    .cpu()
                    .numpy()
                )
                identities = out["ids"][0, ticks].cpu().tolist()
                for j, i in enumerate(ticks):
                    for slot, row in enumerate(details[j]):
                        values = [round(float(v), 6) for v in row]
                        if not report_distance:
                            values[-1] = ""
                        writer.writerow(
                            [
                                round((start + i + 1) * HOP / RATE, 3),
                                slot,
                                identities[j][slot],
                                *values,
                            ]
                        )
        pieces.append(model.flush(state)[0].cpu().numpy())
        signal = np.concatenate(pieces)[HOP : HOP + record.samples]
        if not np.isfinite(signal).all() or len(signal) != record.samples:
            raise RuntimeError(f"{record.name} 输出无效")
        wavfile.write(result, RATE, np.rint(np.clip(signal, -1, 1) * 32767).astype("<i2"))
        print(f"{result}   {record.samples / RATE:.3f} s, 48000 Hz mono", flush=True)
