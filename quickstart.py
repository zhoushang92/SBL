"""独立运行一次最小训练和推理。只写入新建的 runs/quick-* 目录。"""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()
    project = Path(__file__).resolve().parent
    runs = project / "runs"
    runs.mkdir(exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="quick-", dir=runs))
    data = project / "data" / "mock"

    def run(*command):
        subprocess.run(
            [sys.executable, "-X", "utf8", "-m", "sbl", *command], cwd=project, check=True
        )

    run("doctor", "--device", args.device)
    if not (data / "audio" / "demo" / "sim_demo_000.wav").is_file():
        data = folder / "mock"
        run("generate", "--root", data)
    run("inspect", "--root", data, "--labels")
    run(
        "train",
        "--root",
        data,
        "--device",
        args.device,
        "--seconds",
        "1",
        "--max-steps",
        "1",
        "--out",
        folder,
    )
    run(
        "infer",
        "--root",
        data,
        "--device",
        args.device,
        "--checkpoint",
        folder / "last.pt",
        "--split",
        "demo",
        "--out",
        folder,
    )
    print(f"流程检查通过，示例结果位于 {folder}。单步训练只验证管线。")


if __name__ == "__main__":
    main()
