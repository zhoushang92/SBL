"""唯一的时间基准。所有切片在同一个采样时钟上计算。"""

from dataclasses import dataclass

RATE = 48_000
IMU_RATE = 1_000
HOP = 480  # 10 ms, 50% overlap
FFT = HOP * 2
IMU_HOP = HOP * IMU_RATE // RATE
CONTROL = 10  # 10 x 10 ms = 100 ms
BANDS = 61
SOURCES = 3  # U / A / 第三候选；噪声另设掩码
MIC_CM = (
    (9.95, -4.76, 0.68),
    (10.59, 0.74, 5.07),
    (9.95, 4.49, 0.76),
    (9.28, 6.41, 5.12),
    (9.93, -5.66, 5.22),
    (-0.42, -8.45, 3.35),
    (-0.48, 7.75, 3.49),
)


@dataclass(frozen=True)
class Config:
    channels: tuple[int, int] = (3, 4)
    width: int = 24
    blocks: int = 2
    memory: int = 50
    radius: float = 1.0
    refine: bool = False
    use_imu: bool = True

    def __post_init__(self):
        if len(set(self.channels)) != 2 or not set(self.channels) <= set(range(7)):
            raise ValueError("channels 必须为两个不同的 0–6 通道索引")
        if (
            self.width < 8
            or self.width % 4
            or self.blocks < 1
            or self.memory < 1
            or self.radius <= 0
        ):
            raise ValueError("width 必须是至少 8 的 4 的倍数，blocks、memory 和 radius 必须为正")
