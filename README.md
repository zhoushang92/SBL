# SBL 双麦动态声泡

本项目按照《算法流程图.png》和《双麦动态声泡_算法流程.html》实现 PyTorch 研究原型。输入为同一设备的双麦音频、三轴加速度和三轴角速度。输出为单声道语音与每个轨迹 ID 的控制记录。全部命令均在 SBL 目录的 PowerShell 中运行。

## 先跑一个例子

当前工作区已准备好 CPU 虚拟环境和 7 条 6 秒的模拟录音。执行下面的命令会检查设备、验证输入、训练一步、验证一步、导出 WAV 和 CSV。每次写入新的 runs/quick-* 目录。迁移电脑时需要重新建环境。

```powershell
.\.venv\Scripts\python.exe quickstart.py --device cpu
```

现成的示例可直接查看。

- [模拟训练和验证损失](runs/example/metrics.jsonl)
- [模拟场景的增强音频](runs/example/sim_demo_000_enhanced.wav)
- [模拟场景的轨迹及增益](runs/example/sim_demo_000_tracks.csv)
- [只用 MMCSG 常规标签的损失](runs/weak/metrics.jsonl)

这些录音是滤波谐波和噪声模拟的发声信号，没有自然语言。示例权重仅用于管线验证，不适合判断真实音质或验证切换准确率。

## 安装 CPU 或 RTX 5060 环境

推荐 64 位 Python 3.11 至 3.14。当前电脑已用 Python 3.14、PyTorch 2.11.0+cpu 验证。新机器可用下面任一组命令。虚拟环境无法直接复制到另一台电脑使用。

### CPU

```powershell
py -3 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements-cpu.txt
& $py -m sbl doctor --device cpu
```

### NVIDIA RTX 5060

先确认 nvidia-smi 能识别显卡，安装兼容 CUDA 12.8 的 NVIDIA 驱动。官方 PyTorch cu128 轮子包含运行时，正常使用无需自行编译 CUDA 算子。单独创建 .venv-gpu 可以保留 CPU 环境。

```powershell
nvidia-smi
py -3 -m venv .venv-gpu
$py = '.\.venv-gpu\Scripts\python.exe'
& $py -m pip install -r requirements-cu128.txt
& $py -m sbl doctor --device cuda
& $py quickstart.py --device cuda
& $py -m unittest discover -s tests -v
```

--device auto 有可用 CUDA 时选择 GPU，否则选择 CPU。--device cuda 要求 GPU，失败时给出错误。doctor 在所选设备执行 FFT、完整模型前向、C8 和反向传播。CUDA 单元测试还执行有监督与弱监督更新。显存紧张时先将 --batch-size 调到 1，再缩短 --seconds。当前开发机没有可用 CUDA，RTX 5060 性能与显存占用尚需实机验证。

## 从模拟数据切换到 MMCSG

依据 [CHiME-8 Task 3 官方格式说明](https://www.chimechallenge.org/challenges/chime8/task3/data)。真实数据只需解压，--root 指向包含 audio、accelerometer 和 gyroscope 的目录，不必将数据复制进项目。以下以 train 为例，dev 和 eval 结构相同。

```text
MMCSG/
  audio/train/<id>.wav              48 kHz，7 通道
  accelerometer/train/<id>.npy      1 kHz，三轴
  gyroscope/train/<id>.npy          1 kHz，三轴
  rttm/train/<id>.rttm              发言段，优先使用
  transcriptions/train/<id>.tsv     起点、终点、词、角色，RTTM 缺失时回退
  metadata/train/<id>.json          可选，当前不作为模型输入
```

WAV 和 NPY 必须同名。IMU 可用 N×3 或 3×N。RTTM 支持文本形式的 .rttm、.txt、.npy 或无扩展名文件。若 .npy 是二进制数组则回退到 TSV。角色为 0/SELF 和 1/OTHER。推理无需标注、元数据和视频。模拟数据不生成视频。

以下假设在当前电脑使用 CPU 环境。换用 GPU 时把 $py 改为上面的 GPU 环境路径。把 $root 替换成实际解压位置。建议先用一个批次核对数据与显存。

```powershell
$py = '.\.venv\Scripts\python.exe'
$root = 'D:\Datasets\MMCSG'
& $py -m sbl inspect --root $root --split train --labels
& $py -m sbl inspect --root $root --split dev --labels
& $py -m sbl train --root $root --weak-only --device auto --batch-size 1 --seconds 2 --max-steps 1 --out runs/mmcsg_check
& $py -m sbl infer --root $root --split dev --checkpoint runs/mmcsg_check/last.pt --out runs/mmcsg_check/audio --device auto
```

正式实验时使用新输出目录，省略 --max-steps，保留 dev 用于验证。以下示例使用 5 秒训练窗口，避免 2 秒的快速测试窗口限制历史长度。

```powershell
& $py -m sbl train --root $root --weak-only --seconds 5 --batch-size 1 --epochs 3 --out runs/mmcsg --device auto
& $py -m sbl train --root $root --weak-only --seconds 5 --batch-size 1 --epochs 1 --resume runs/mmcsg/last.pt --out runs/mmcsg --device auto
```

- --resume 恢复模型、优化器和计数，--epochs 是新增轮数。--initialize 只沿用网络配置和权重，重新建优化器。两者均沿用检查点中的通道、网络大小、IMU 与 C8 配置。需要进行消融时请新建训练。
- --channels 3 4 默认取零基索引的左右前麦，间距约 12.09 cm。第一路是输出参考。模拟数据的逐人参考固定在通道 3。选用其他第一通道时应启用 --weak-only 或重新生成相应的参考。
- --recording 可限制 infer 只处理一个文件，传入不带扩展名的 ID。--enroll 可以传入独立的 48 kHz 单声道用户注册语音。没有注册语音时，模型只通过所学的 SELF 角色提供身份线索。当前声纹特征为联合训练的轻量嵌入，未做真实说话人验证标定。
- --no-imu 用于禁用 IMU 的消融。--skip-dev 可跳过验证。--workers 默认 0，Windows 已测试 1 个数据加载进程。训练按不重叠窗口切片，丢弃每条不足一个窗口的尾段。推理保留所有采样点。

## 时间对齐与信号处理

1. 每个音频 hop 为 480 个采样点，每路 IMU 取对应的 10 个时刻。默认按同一录音 ID 和共同起点读取。假设惯性数据单位为 m/s² 和 rad/s，并且轴向已对齐麦克风阵列。真实文件需要核对坐标轴和单位。
2. inspect 检查采样率、维度、持续时间差及首秒有限值，可选检查整条标注。读入任意训练窗口也会检查 NaN 和 Inf。时长差超过 50 ms 时停止，缺失的短尾通过有效掩码排除。--offset-ms 2 表示音频 0 ms 对应 IMU 索引 2。必须在训练和推理使用相同的修正约定。时长一致不能证明硬件同步，当前没有自动漂移校正。
3. STFT 窗长 960 点，步长 480 点，平方根 Hann 窗，输出重叠相加。相对样本索引有 1 个 hop 的波形移位，导出时补尾并去掉开头 480 点。不能把这个数直接当成实际端到端延迟。实际延迟包含采集、帧缓冲和计算。
4. 模型允许一次送入任意整数个 hop。文件推理默认合批处理 20 个 hop。--chunk-hops 1 模拟每 10 ms 送入一次。每 100 ms 计算新增益，下一帧开始平滑使用。最近 50 个控制时刻参与注意力。不会等待满 5 秒才输出。

## 代码与原图的对应关系

| 图中编号 | 文件 | 实现 |
|---|---|---|
| A1～A4 | [acoustic.py](sbl/model/acoustic.py) | 双麦复谱、ILD/IPD、二维卷积、轻量 TF-GridNet 变体。61 个频带上做双向频率 GRU 和单向时间 GRU，输出 3 个语音掩码及噪声余量。 |
| A5～A7 | [acoustic.py](sbl/model/acoustic.py) | 声纹、能量、周期性与音高、发言活动、分离质量、掩码加权 GCC-PHAT 和学习距离代理。 |
| A8～A9 | [tracking.py](sbl/model/tracking.py) | 声纹与方向匹配，枚举 3 路排列，按 ID 重排，累计发言和停顿，持续不活动 2 秒后允许更新 ID。 |
| B1～B8 | [motion.py](sbl/model/motion.py) | 角速度积分、基线方向投影、置信度平滑、多时刻差分、运动 GRU、声源向量和有界历史。 |
| C1～C5 | [control.py](sbl/model/control.py) | 当前源查询所有人的历史，4 头因果注意力，交互与风险估计、1 米软先验、用户保护。 |
| C6～C8 | [network.py](sbl/model/network.py)、[control.py](sbl/model/control.py) | 按轨迹单次加权、流式 iSTFT。--refine 打开 C8 条件复掩码，未实现 MVDR。 |
| 数据与训练 | [mmcsg.py](sbl/data/mmcsg.py)、[losses.py](sbl/training/losses.py)、[engine.py](sbl/training/engine.py) | 文件配对、片段读取、整段最优排列匹配、分项损失、验证和权重保存。 |

## 模拟数据和训练边界

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m sbl generate --root data/mock_new --count 4 --seconds 6 --seed 42
& $py -m sbl train --root data/mock_new --out runs/new --epochs 2 --device auto
& $py -m sbl infer --root data/mock_new --split demo --checkpoint runs/new/last.pt --out runs/new --chunk-hops 17
& $py -m unittest discover -s tests -v
```

训练、开发、评测分区模拟两位交谈人和一位背景发声者，使用七麦坐标、传播延迟、距离衰减、设备转动及传感器噪声。demo 是额外的三人时序测试，U、A、B 的距离分别为 0.4、1.4、0.8 米，录音中段更换接话者。此分区不参与训练。生成器拒绝覆盖非空目录。

- **模拟强监督**使用独立 sbl_targets 目录的逐源波形、活动、距离和交谈关系，计算整段排列不变匹配、复谱重建、VAD、声纹、用户角色、交互、风险、增益、距离、质量和合成输出损失。
- **真实 MMCSG 弱监督**直接从发言段得到活动标签。只把已知 OTHER 当作交谈伙伴，忽略未知第三人的关系。没有真实逐源参考时，分离、输出、距离和质量损失为零。--weak-only 强制关闭模拟真值及距离软先验。该数据无法单独教会模型在三人间切换交谈对象，仍需额外多人标注和真实设备验证。
- **空间限制**双麦只观测沿基线方向的投影。角速度积分有漂移，未估计绝对设备平移。距离头输出为学习代理，未标定时不应视为物理测距。眼镜与手机的麦距、安装方向和运动规律均有差异。
- **输出解释**每个 CSV 在每 100 ms 记录每个候选槽的 ID、当前增益、发言与身份概率、交互概率、风险、下一目标增益、累计发言和停顿秒数。无距离监督时测距列为空。ID 是本条录音内的轨迹编号，不代表预先固定的 U、A、B。

## 从 Python 接入流式数据

```python
import torch
from sbl.model.network import SoundBubble

net = SoundBubble().eval()  # 这里只演示接口，实际推理应载入已训练的检查点
state = {}
with torch.inference_mode():
    for _ in range(10):
        audio = torch.zeros(1, 2, 480)
        imu = torch.zeros(1, 10, 6)
        result = net(audio, imu, state=state)
        block = result["wave"]
    tail = net.flush(state)
```

每条新录音重建 state。GPU 运行时需要将模型和所有输入移至同一 CUDA 设备。使用 sbl.runtime.restore 加载 last.pt，使用返回的模型执行 eval()。
