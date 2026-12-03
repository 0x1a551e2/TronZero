# TronZero

**用神经网络 + AlphaZero 自博弈解决 [meow-ai-arena](https://github.com/chen-006/meow-ai-arena) 第 7 集《光轮对战（Tron）》**

> 先监督学习强档陪练（`sparring_hard`），待 loss 稳定后切换为纯自博弈强化学习（14 轮 AlphaZero SM-MCTS），再配合显式 AVX-512 FMA 推理内核与跨回合子树复用，在官方 328 局正式模式完整评测（`challenge.py --full --require-cpu`）中以 **`+458.8`** 登顶强对手榜 **第 1 / 13 名**（领先强档陪练线 **+134.8 分**、领先原第 1 名 `AstraUF` **+145.8 分**），全程 **0 超时 / 0 不合法 / 0 崩溃**；仅靠 **0-ply 纯裸网络推理（无搜索、0.033 ms/步）** 亦达到 **`+167.5`（第 2 / 13 名）**。

---

## 核心成绩总览

固定终场强对手榜参照（豆包 = 0，差 400 分 ≈ 10:1），严格遵守官方 CPU 预算（首回合 2000 ms，之后每回合 50 ms，独立进程计时判罚）：

| 选手 / 版本 | 评测规模 | 加权总分 | 强对手榜排名 | 1v1 (50%) | 3～4 人 (30%) | 12 人 (20%) | 每步平均 / 最高 CPU | 超时 |
|---|---|---:|---|---:|---:|---:|---:|---:|
| **`TronZero`（AVX-512 + SM-MCTS，最终版）** | **328 局 `--full`** | **`+458.8`** | **第 1 / 13 名** | **`+683.2`** | **`+301.7`** | **`+133.4`** | **24.6 / 41.6 ms** | **0** |
| `TronZero`（标量通用版 + SM-MCTS） | 328 局 `--full` | `+407.4` | 第 1 / 13 名 | `+615.8` | `+261.5` | `+105.3` | 26.2 / 42.1 ms | 0 |
| `sparring_hard`（强档陪练参考线） | 终场官方 | `+324` | —（参考线） | `+487` | `+179` | `+135` | 6.0 / 21.8 ms | 0 |
| `GPT-6 Astra (AstraUF)` | 终场官方 | `+313` | 第 1 名 | `+418` | `+239` | `+162` | 17.2 / 42.5 ms | 0 |
| **`TronZero Pure`（AVX-512 0-ply 裸网络，无搜索）** | **82 局** | **`+167.5`** | **第 2 / 13 名** | **`+233.8`** | **`+90.6`** | **`+117.0`** | **0.033 / 0.7 ms** | **0** |
| `DeepSeek V4.1 Flash (DSNew)` | 终场官方 | `+128` | 第 2～3 名 | `+277` | `+9` | `-67` | 24.5 / 49.1 ms | 0 |
| `Mistral Large 4` | 终场官方 | `+120` | 第 2～3 名 | `+383` | `-160` | `-119` | 19.9 / 41.9 ms | 0 |

### 328 局正式完整评测逐对手战绩（`bots/tronzero_avx512.cpp`）

- **1v1（208 局，201 胜 0 平 7 负，胜率 96.6%）**：
  - 对 `AstraUF`：**14-0-2**（87.5%）
  - 对 `sparring_hard`：**13-0-3**（81.3%）
  - 对 `Mistral`、`DSNew`、`Doubao`、`Pangu`、`Hunyuan`、`Qwen27B`、`Mercury`、`Wenxin`、`Dots`：**全部 16-0-0 零封**
  - 对 `LongCat`、`Step`：各 **15-0-1**
- **3～4 人局（96 局，两两 257 胜 1 平 26 负，90.7%）**：对 `AstraUF` **10-0-5**，对 `sparring_hard` **14-0-6**，对 `Qwen27B` **30-0-0**。
- **12 人局（24 局，两两 201 胜 2 平 61 负，76.5%）**：与 `sparring_hard`（`+135`）打平（9-0-9），领先全部 10 位正式选手。

完整官方评测报告与 JSON 见 [`results/challenge_avx512_full_report.md`](results/challenge_avx512_full_report.md)、[`results/challenge_portable_full_report.md`](results/challenge_portable_full_report.md) 与 [`results/challenge_pure_rl13_report.md`](results/challenge_pure_rl13_report.md)。

---

## 对比可视化

### 1. 花费 / 代码行数 / 单步平均耗时 vs 总分

![花费、代码行数、每步平均毫秒 vs 总分](charts/chart1_cost_lines_ms.png)

### 2. 2010 年 Google AI Challenge 人类高手对照（双规则口径）

由于原仓库未附带 2010 年人类选手闭源源码，`TronZero` 的位置通过实测标定插值得到：
- **按本期规则（抢格轮流优先）**：基于 328 局正式评测 1v1 实力值 `+683.2`（较 `AstraUF` `+418` 高 `+265.2`）按 11 位共享 AI 选手的线性刻度（$R^2 = 0.9815$）插值。
- **按 2010 年判法重算（抢格算平局）**：在 156 局 1v1 实测中，`TronZero` 总计 152 胜 4 负，其中 **141 胜（92.8%）来自纯地盘/围杀**，仅 11 胜来自抢格；对 `AstraUF` 与 `sparring_hard` 均 **12-0 全胜且 0 次靠抢格获胜**，重算后较 `AstraUF` 仍领先 `+170 ~ +260` 分，稳居 2010 年冠军 `a1k0n` 一档。

![2010 年的故事：按这一期的规则 vs 按当年的判法重算](charts/chart2_2010_story.png)

---

## 方法与架构设计

### 1. 严格 $D_4$ 等变的统一多局型特征表示 (`src/nn_engine.hpp`)

同一个神经网络同时处理 1v1（21×21）、3～4 人（25×25）与 12 人（41×41）三种棋盘：
- **13×13 自身中心局部特征图（14 通道）**：障碍/轨迹、静态墙/界外、自身轨迹、本回合高优抢格威胁敌头、低优可击杀敌头、棋盘奇偶色、空格自由度、全盘多源 BFS 距离（己方/敌方）、精确抢格优先级 Voronoi 归属与前沿、Tarjan 割点（关节点）、上一格朝向。
- **32 维全局拓扑特征（严格 $D_4$ 不变）**：局型标识、存活率、回合进度、抢格优先级、连通敌人数、最近遭遇距离、奇偶受限 block-cut-tree 腔室容量、Voronoi 与腔室实时排名及差值。
- **4×10 方向特征（严格 $D_4$ 等变）**：合法性、直行惯性、落点出度、高优抢格死亡预警、低优抢格击杀机会、割点预警、前沿与贴墙标记。
- **多玩家共享缓存优化**：同一棋盘状态评估多位玩家时，仅运行一次全盘多源 Voronoi 与 Tarjan 割点/腔室计算（1v1 直接交换 `d_me`/`d_en`，数值误差 `0.0e+00`）。

### 2. 轻量金字塔深度可分离残差网络 `TronNet` (`src/model.py`)

- **空间金字塔主干**：`1×1 Stem (14→32)` → `2 × DW-ResBlock (13×13, C=32)` → `Stride-2 Downsample (7×7, C=48)` → `2 × DW-ResBlock (7×7, C=48)`。
- **全局融合 + 双头输出**：拼接粗尺度平均/最大/中心池化、细尺度中心特征与全局 MLP（240→128→64），分出价值头（预测期望名次分 $V \in [0, 1]$）与共享权重的 $D_4$ 等变策略头（为每个合法方向拼接主干 + 细尺度邻格 + 粗尺度邻格 + 方向特征）。
- **紧凑嵌入**：BatchNorm 精确折叠进卷积权重后共 **57,074 个浮点参数**；以 IEEE FP16 + Base85 字符串直接内嵌至单个 `bot.cpp`（约 219 KB），零外部依赖，与 PyTorch FP32 推理最大误差 `< 4e-6`。

### 3. AVX-512 FMA 推理加速

所有内部通道维（`32 / 48 / 64 / 128`）均精确对齐 512-bit 向量宽度（16 floats），通过函数级 `__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,fma")))` 在不修改官方 `-std=c++20 -O2 -static` 编译参数的条件下直接启用 4 像素寄存器分块 AVX-512 FMA 算子：

| 局型 | 标量 `-O2`（含特征提取） | AVX-512 FMA（含特征提取） | 加速比 | 35ms 内推理次数 |
|---|---:|---:|---:|---:|
| 1v1（21×21） | 72.2 µs | **16.7 µs** | **4.32×** | **2,101 次** |
| 4 人局（25×25） | 74.4 µs | **18.2 µs** | **4.09×** | **1,926 次** |
| 12 人局（41×41） | 91.8 µs | **33.4 µs** | **2.75×** | **1,047 次** |

仅凭 AVX-512 带来的 3～4× 有效搜索深度提升，同一份 `iter_013` 权重在 328 局官方评测中的总分直接从 **`+407.4` 跃升至 `+458.8`（+51.4 分）**。

### 4. 同时行动解耦 PUCT 搜索 (`SM-MCTS`)

- **同时行动建模**：在树节点同时建模己方 + 至多 2 位最紧迫连通对手（优先纳入本回合高优抢格威胁），每位玩家独立维护 PUCT 边缘统计并按精确 `tron::step` 同步结算。
- **KataGo 风格策略目标裁剪 + LCB 选招**：自博弈记录策略目标时按 $N_{\text{eff}}(a) = N(a)\exp(\min(0, 14(Q(a)-Q^*)))$ 过滤噪声探索着法；实战选招采用 LCB 下置信界避免高访次陷阱。
- **跨回合精确子树复用**：连续回合匹配实际走法后压缩保留对应子树，无需额外 CPU 耗时即可大幅增加有效模拟量。

---

## 训练轨迹

### 阶段一：监督学习强档陪练（SL）

- 多进程运行 `sparring_hard` 采集 **469,903 条训练样本** 与 **33,840 条独立种子验证样本**（57% 1v1 / 30% 4p / 13% 12p，含 30% 局开局 1–4 步随机扰动）。
- 启用 **8× $D_4$ 对称数据增强** 训练 35 个 epoch（余弦学习率 `3e-3 → 1e-4`），loss 平滑收敛：
  - 验证集策略 loss：`0.5874 → 0.4919`（多选局面 Top-1 准确率 **77.1%**，1v1 **77.9%** / 4p **76.3%** / 12p **76.2%**）
  - 验证集价值 BCE loss：`0.5041 → 0.4827`（MAE = `0.212`）
- 监督模型 + SM-MCTS 在同种子评测中对 `sparring_hard` 已达 1v1 **60.0%**、4p **0.458**、12p **0.457**。

### 阶段二：AlphaZero 自博弈强化学习（14 轮）

从收敛后的 SL 权重出发，执行 14 轮 **16 线程 C++ SM-MCTS 自博弈 + GPU 迭代训练**（采用 KataGo Playout Cap Randomization、历史对手池 20%、前 3 轮渐退 SL 锚点 `25%→12%→5%→0%`、以及第 9–14 轮 15% 开局扰动防偏分布盲区）：

| 迭代轮次 | SL 锚点 | 训练策略 Loss | 1v1 MCTS vs SL（64 局） | 4 人 MCTS vs SL（32 局） | 1v1 纯网络 0-ply vs SL（128 局） |
|---|---:|---:|---:|---:|---:|
| SL (Iter 0) | — | 0.479 | 50.0% (+0) | 0.500 | 50.0% (+0) |
| Iter 1 | 25% | 0.436 | 51.6% (+11) | 0.484 | 54.7% (+33) |
| Iter 4 | 0% | 0.384 | 60.9% (+77) | 0.474 | 54.3% (+30) |
| Iter 8 | 0% | 0.341 | 68.0% (+131) | 0.531 | 57.8% (+55) |
| Iter 9 | 0% | 0.337 | 75.8% (+198) | 0.568 | 60.2% (+72) |
| **Iter 13（冠军）** | **0%** | **0.310** | **67.2% (+124)** | **0.620** | **60.2% (+72)** |
| Iter 14 | 0% | 0.302 | 68.8% (+137) | 0.557 | 61.7% (+83) |

在全新独立种子（`850000`）淘汰赛中，**`iter_013`** 全面胜出：相对 SL 基线 1v1 MCTS **68.8%（+137 Elo，80 局）**、4p **0.592 vs 0.469（+0.122，40 局）**、12p **0.727 vs 0.479（+0.248，12 局）**、裸网络 0-ply 1v1 **57.3%（+51 Elo，200 局）**。

---

## 目录结构

```text
TronZero/
├── bots/
│   ├── tronzero_avx512.cpp       # 最终版单文件提交（AVX-512 FMA + SM-MCTS + 子树复用，+458.8）
│   ├── tronzero_portable.cpp     # 通用标量单文件提交（无需 AVX-512，+407.4）
│   └── tronzero_pure_avx512.cpp  # 纯神经网络 0-ply 对照版（无搜索，0.033ms/步，+167.5）
├── src/
│   ├── nn_engine.hpp             # 特征提取 + AVX-512/标量推理 + SM-MCTS + 子树复用
│   ├── model.py                  # PyTorch TronNet、D4 数据增强、BN 折叠与 FP16/Base85 导出
│   ├── collect_sparring.cpp      # 强档陪练数据采集器（C++）
│   ├── run_collect.py            # 多进程并行数据采集脚本
│   ├── train_sl.py               # 监督学习训练脚本
│   ├── selfplay.cpp              # 多线程 C++ AlphaZero 自博弈与评测引擎
│   ├── train_rl.py               # 迭代式自博弈强化学习驱动脚本
│   ├── export_bot.py             # 将任意 .pt 权重导出为单文件 bot.cpp
│   ├── eval_2010_and_ms.py       # 均耗与 2010 年“抢格算平局”规则重算脚本
│   └── render_charts.py          # 高清对比图渲染脚本
├── weights/
│   ├── sl_best.pt                # 监督学习最优权重
│   ├── rl_iter013.pt             # 14 轮自博弈冠军权重（PyTorch）
│   └── rl_iter013_fp16.bin       # 折叠后 FP16 二进制权重（114 KB）
├── results/
│   ├── challenge_avx512_full_report.md / .json
│   ├── challenge_portable_full_report.md / .json
│   ├── challenge_pure_rl13_report.md / .json
│   ├── sl_history.json
│   ├── rl_history.json
│   └── stats_2010_and_ms.json
└── charts/
    ├── chart1_cost_lines_ms.png
    └── chart2_2010_story.png
```

---

## 快速复现

### 1. 直接评测现成的单文件 Bot

克隆 [meow-ai-arena](https://github.com/chen-006/meow-ai-arena) 后，在 `meow-ai-arena/tron` 目录运行：

```bash
# 支持 AVX-512 的 CPU（如 AMD Zen 4/5、Intel 冰湖等）：
python challenge.py /path/to/TronZero/bots/tronzero_avx512.cpp --full --require-cpu

# 无 AVX-512 的通用 CPU：
python challenge.py /path/to/TronZero/bots/tronzero_portable.cpp --full --require-cpu

# 仅测 0-ply 纯裸网络（无搜索）：
python challenge.py /path/to/TronZero/bots/tronzero_pure_avx512.cpp --require-cpu
```

### 2. 从零复现训练流程

```bash
# 1) 编译数据采集器与自博弈引擎（需指定 meow-ai-arena/tron 路径）
g++ -std=c++20 -O2 -static -I<tron>/workspace -I<tron>/sparring -Isrc src/collect_sparring.cpp -o collect_sparring.exe
g++ -std=c++20 -O2 -static -pthread -I<tron>/workspace -Isrc src/selfplay.cpp -o selfplay.exe

# 2) 采集强档陪练数据（约 47 万训练 + 3.4 万验证样本）
python src/run_collect.py --exe collect_sparring.exe --out_dir data --workers 14

# 3) 阶段一：监督学习（需 PyTorch + CUDA）
python src/train_sl.py --train data/sparring_train.bin --val data/sparring_val.bin --out_dir checkpoints/sl --epochs 35

# 4) 阶段二：AlphaZero 自博弈强化学习
python src/train_rl.py --init_pt checkpoints/sl/best.pt --sl_bin checkpoints/sl/weights_sl.bin --iters 14 --threads 16

# 5) 导出独立单文件 bot.cpp
python src/export_bot.py checkpoints/rl_v2/iter_013.pt bots/my_tronzero.cpp --mode mcts --max_sims 2400 --stop_margin_ms 9.0
```

---

## 许可与致谢

- 本仓库原创代码、训练权重与评测数据采用 [MIT License](LICENSE)。
- 题目引擎、裁判与强对手榜参照来自 [chen-006/meow-ai-arena](https://github.com/chen-006/meow-ai-arena)（MIT）。
- `charts/` 中的两张对比图引用了原赛事可视化中的选手头像（出处见原仓库 `tron/renderer/assets/avatars/NOTICE.md`，涉及 [ZipZipPipe](https://space.bilibili.com/4168597)、上善无形、小叶子XIYZ 与节目组制作），**相关角色头像不适用本仓库的 MIT 许可，仅作非商业研究对照展示**。
