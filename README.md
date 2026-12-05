# TronZero

**用神经网络 + AlphaZero 自博弈解决 [meow-ai-arena](https://github.com/chen-006/meow-ai-arena) 第 7 集《光轮对战（Tron）》**

> **GPU 大模型突破（`TronZero-GPU` / `TronNet-XL`，234.6 万参数，41.1× v3.1）**：将网络从 57K（`13×13` 局部视野）扩容 41.1× 至 **234.6 万参数 SE-ResNet + `21×21×22` 全盘双尺度宏视野**（覆盖 `43×43` 完整 12 人大图），在 RTX 5080 上通过零拷贝共享内存 + 10 档 BF16 CUDA-Graph 与软虚拟损失批量 SM-MCTS 推理，严格自限 **≤ 44.5 ms 端到端墙钟预算（0 超时）**：**单卡无争抢正式 50 ms 直面对抗 `TronZero-v3.1 (+530.7)` 全模式全面压制**——1v1 **`24-2-14` (+88.7 Elo)**、4 人局 1v3 均分 **`0.7083`（14/24 夺冠 ≈ +154 Elo）**、12 人局 1v11 均分 **`0.6326`（≈ +94 Elo）**；即便在 `challenge.py --full` 4 路并行共享单卡条件下，**12 人局仍轰出 `+271.4`（232-0-32，87.88%，较 v3.1 暴涨 +104.0 Elo！）**；仅靠 **0-ply 纯裸网络（完全不搜索）** 即暴涨 `+122.3 Elo` 至 **`+289.8`**（1v1 **`+510.4`**，50-0-2 零搜索横扫 `AstraUF` / `sparring_hard` / `DSNew` `4-0-0`！）。
>
> **最新突破（`TronZero-v3.1`，`+530.7 Elo`）**：在 `v1 (+458.8)` 的 57K 轻量网络基础上，新增跨回合持久化孤立最长路求解器（小腔体精确 DFS + 大腔体 Pósa 旋转/双格侧插）、全模式（1v1 / 4p / 12p）数学认证割图 `check_secure_partition`、根节点 4×4 联合矩阵极小极大反制过滤、12 人未建模高优对撞盾与 14 轮 16 线程 AVX-512 深度自博弈（4.5× 更多 12p 数据）+ BN 重校准后期 SWA（`swa_9_14`）。在官方 328 局正式完整评测（`challenge.py --full --require-cpu`）中将总分推高至 **`+530.7`（较 v1 +71.9，较原第 1 名 `AstraUF` +217.6）**：**1v1 全部 208 局 205 胜 3 平 0 负（`+787.5`，99.28% 零败绩，触及 `challenge.py` 数学全胜上限 `+827.1` 的 95.2%）**、**3～4 人局 `+344.9`（92.88%，历史新高）**、**12 人局峰值 `+200.2`（`swa_top4`）**，全程 **0 超时 / 0 不合法 / 0 崩溃**；正式 CPU 预算直面对抗 **`Gemini 4 Hydrogen (+333.3)` 24-0-0 完封**、对 `TronZero-v1` 净胜 `+107.5 ~ +147.2 Elo`。
>
> **2010 年规则专题（`TronZero-2010`）**：专门针对 **2010 年 Google AI Challenge 规则**（两车冲入同一格判双死/平局、无轮流抢格优先权）额外训练了原生 2010 网络，并在真实 2010 规则裁判下与当年人类开源冠军 **`a1k0n`（#1）**、**`ebrahim`（#7）**、**`grogers`（#11）** 真枪实弹对决：**同为 50 ms 时以 `59-13-8`（`+261.9 Elo`）大胜 `a1k0n`**；让 `a1k0n` 拿 7.3 倍 CPU（250 ms）仍以 `13-8-3`（`+154.1 Elo`）压制；**双边均给 2010 年完整 1 秒（1000 ms）原版预算时仍以 `10-10-4`（`+88.7 Elo`，2.5:1）击败 `a1k0n`**。

---

## 核心成绩总览



固定终场强对手榜参照（豆包 = 0，差 400 分 ≈ 10:1），严格遵守官方 CPU 预算（首回合 2000 ms，之后每回合 50 ms，独立进程计时判罚）：



| 选手 / 版本 | 评测规模 | 加权总分 | 强对手榜排名 | 1v1 (50%) | 3～4 人 (30%) | 12 人 (20%) | 最高 CPU（50ms 预算） | 超时 |
|---|---|---:|---|---:|---:|---:|---:|---:|
| **`TronZero-GPU`（`TronNet-XL` 2.35M，单卡无争抢 H2H*）** | **76 局正式 vs v3.1** | **`~+640*`** | **全模式碾压 v3.1** | **`+88.7` vs v3.1** | **`0.7083` (1v3 14/24 冠)** | **`0.6326` (1v11)** | **≤ 44.5 ms 墙钟** | **0** |
| **`TronZero-GPU`（`TronNet-XL` 2.35M，`workers=4` 共享卡）** | **328 局 `--full`** | **`+517.1`** | **第 1 / 13 名** | `+734.2` *(203-2-3)* | `+318.8` *(91.7%)* | **`+271.4`** *(87.9% 新纪录!)* | **46.9 ms CPU / ≤44.5 墙钟** | **0** |
| **`TronZero-v3.1`（`swa_9_14`，终极冠军）** | **328 局 `--full`** | **`+530.7`** | **第 1 / 13 名** | **`+787.5`** | **`+344.9`** | **`+167.4`** | **45.0 ms** | **0** |
| `TronZero-v3`（`swa_top4`，12 人峰值版） | 328 局 `--full` | `+507.2` | 第 1 / 13 名 | `+775.8` | `+264.4` | **`+200.2`** | 44.9 ms | 0 |
| `TronZero-v3`（`rl_v3/iter_013`） | 328 局 `--full` | `+499.3` | 第 1 / 13 名 | `+743.9` | `+298.4` | `+188.9` | 44.9 ms | 0 |
| `TronZero-v1`（AVX-512 + SM-MCTS） | 328 局 `--full` | `+458.8` | 第 1 / 13 名 | `+683.2` | `+301.7` | `+133.4` | 41.6 ms | 0 |
| `TronZero-v1`（标量通用版 + SM-MCTS） | 328 局 `--full` | `+407.4` | 第 1 / 13 名 | `+615.8` | `+261.5` | `+105.3` | 42.1 ms | 0 |
| `sparring_hard`（强档陪练参考线） | 终场官方 | `+324.4` | —（参考线） | `+467.7` | `+212.1` | `+134.6` | 21.8 ms | 0 |
| `GPT-6 Astra (AstraUF)` | 终场官方 | `+313.1` | 第 1 名 | `+416.8` | `+240.3` | `+162.4` | 42.5 ms | 0 |
| **`TronZero-GPU Pure`（2.35M 0-ply 裸网络，无搜索）** | **82 局** | **`+289.8`** | **第 2 / 13 名** | **`+510.4`** *(50-0-2!)* | **`+103.6`** | `+17.3` | **11.0 ms** | **0** |
| **`TronZero Pure`（AVX-512 0-ply 裸网络，无搜索）** | **82 局** | **`+167.5`** | **第 2 / 13 名** | **`+233.8`** | **`+90.6`** | **`+117.0`** | **0.7 ms（均 0.033）** | **0** |
| `DeepSeek V4.1 Flash (DSNew)` | 终场官方 | `+128` | 第 2～3 名 | `+277` | `+9` | `-67` | 49.1 ms | 0 |
| `Mistral Large 4` | 终场官方 | `+120` | 第 2～3 名 | `+383` | `-160` | `-119` | 41.9 ms | 0 |
| *`challenge.py --full` 100% 全胜数学硬上限* | *328 局虚拟平局正则* | *`+723.5`* | *—* | *`+827.1`* | *`+621.1`* | *`+617.9`* | *—* | *—* |

### 328 局正式完整评测逐对手战绩（`bots/tronzero_v31_swa914_avx512.cpp`）

- **1v1（208 局，205 胜 3 平 0 负，胜率 99.28%，全榜零败绩）**：
  - 对 11 位对手（含 `DSNew`、`Mistral`、`LongCat`、`Doubao`、`Step`、`Pangu`、`Hunyuan`、`Qwen27B`、`Mercury`、`Wenxin`、`Dots`）：**全部 16-0-0 零封**
  - 对 `sparring_hard`：**15-1-0 不败**；对 `AstraUF`：**14-2-0 不败**
  - 已达到 `challenge.py --full` 理论 208-0-0 全胜硬上限（`+827.1`）的 **95.2%**
- **3～4 人局（96 局，两两 267 胜 1 平 20 负，92.88%）**：对 `Doubao / Hunyuan / Qwen27B / Mercury / Wenxin` 全部零败；对 `AstraUF` **12-0-3（4:1）**、对 `DSNew` **15-0-4**、对 `sparring_hard` **13-1-6**。
- **12 人局（24 局，两两 210 胜 1 平 53 负，79.73%）**：`+167.4` 超过 `AstraUF (+162.4)` 与 `sparring_hard (+134.6)`；同系列 `bots/tronzero_v3_swa_avx512.cpp` 在 12 人局达到 **`+200.2`**（对 `AstraUF 14-0-7`）。
- **正式 CPU 预算直面对抗（Formal H2H，`2000/50 ms`）**：
  - `TronZero-v3.1` vs `Gemini 4 Hydrogen (+333.3)`：1v1 **24-0-0（100.0% 完封）**
  - `TronZero-v3.1` vs `TronZero-v1 (+458.8)`：1v1 **25-2-13（`+107.5 Elo`）**，12p **0.541 vs 0.459**；`v3 (iter_013)` vs `v1` 1v1 **26-4-10（`+147.2 Elo`）**
  - `TronZero-v3.1` vs `[AstraUF, DSNew, sparring_hard]` 三强同桌 24 局 4 人压测：**86.11% 均分（17/24 夺冠）**

完整官方评测报告与 JSON 见 [`results/v3/challenge_v31_swa914_full_report.md`](results/v3/challenge_v31_swa914_full_report.md)、[`results/v3/challenge_v3_swa_full_report.md`](results/v3/challenge_v3_swa_full_report.md)、[`results/v3/challenge_v3_i13_full_report.md`](results/v3/challenge_v3_i13_full_report.md) 及 v1 报告 [`results/challenge_avx512_full_report.md`](results/challenge_avx512_full_report.md)。

---

## 对比可视化

### 0A. TronZero-GPU（235 万参数 SE-ResNet · RTX 5080）规模缩放、12 人局 +271.4 与单卡直面压制

![TronZero-GPU 规模缩放与全模式 Elo 突破](charts/chart5_gpu_scaling_elo.png)

### 0B. TronZero 全家族分模式 Elo 实力全景图（1v1 / 3～4 人 / 12 人）

![TronZero 全家族分模式 Elo 实力全景图](charts/chart6_full_elo_roadmap.png)

### 0. TronZero-v3.1 (`+530.7 Elo`) 演进阶梯、328 局逐对手战绩矩阵与归因总览

![TronZero-v3.1 极限冲榜全纪录：官方 328 局 +530.7 Elo](charts/chart4_v3_evolution.png)



### 1. 花费 / 代码行数 / 单步平均耗时 vs 总分



![花费、代码行数、每步平均毫秒 vs 总分](charts/chart1_cost_lines_ms.png)



### 2. 2010 年 Google AI Challenge 人类高手实测对照（双规则口径）



拉取 2010 年人类顶尖开源 C++ 源码——当年世界冠军 **`a1k0n`（#1）**、**`ebrahim`（#7）**、**`grogers`（#11）**——接入真实 2010 规则裁判（对撞同死 / 平局），与专门按 2010 规则训练的 **`TronZero-2010`** 进行对称换边实战：

- **移植标定校验**：`AstraUF` 对 `a1k0n`（50 ms）实测 `0-5-15`（`−338 Elo`）、对 `grogers`（#11）`10-15-15`（`−44 Elo`）、对 `ebrahim`（#7）`16-16-8`（`+70 Elo`），精准复现原视频坐标。

- **`TronZero-2010` 实测定位**：同 50 ms 下对 `a1k0n` 取得 **`59-13-8`（+261.9 Elo，胜负比 7.4:1）**；即使双边都给当年完整的 **1000 ms（1 秒/步）原版预算**，`TronZero-2010` 仍以 **`10-10-4`（+88.7 Elo，胜负比 2.5:1）** 击败 `a1k0n`。



![2010 年的故事：按这一期的规则 vs 按 2010 年规则实测](charts/chart2_2010_story.png)



### 3. 跨时代 2010 规则实战与 50 ms～1000 ms 算力缩放



![跨时代 2010 规则实测与算力缩放](charts/chart3_cross_era_2010.png)



#### A. 真实 2010 规则跨时代 1v1 对决全表（对称换边实测）



| 对阵（A vs B） | 预算配置 | 实际 CPU 比 | 局数 | 胜-平-负 | 胜分 | 实测 Elo 差 |

|---|---|---:|---:|---:|---:|---:|

| **`TronZero-2010` vs `a1k0n`（2010 #1 冠军）** | **50 ms vs 50 ms** | 1 : 1.5 | 80 | **59-13-8** | **81.9%** | **+261.9** |

| **`TronZero-2010` vs `a1k0n`（2010 #1 冠军）** | **50 ms vs 250 ms** | **1 : 7.3** | 24 | **13-8-3** | **70.8%** | **+154.1** |

| **`TronZero-2010` vs `a1k0n`（2010 #1 冠军）** | **50 ms vs 1000 ms** | **1 : 27.4** | 16 | **4-7-5** | **46.9%** | **−21.7** |

| **`TronZero-2010` vs `a1k0n`（2010 #1 冠军）** | **1000 ms vs 1000 ms** | **0.78 : 1** | 24 | **10-10-4** | **62.5%** | **+88.7** |

| `TronZero-2010-Nash` (`draw=0.50`) vs `a1k0n` | 50 ms vs 50 ms | 1 : 1.5 | 80 | 47-26-7 | 75.0% | +190.8 |

| `TronZero-2010` vs `ebrahim`（2010 #7） | 50 ms vs 50 ms | 1 : 1.7 | 40 | **28-11-1** | **83.8%** | **+284.9** |

| `TronZero-2010` vs `grogers`（2010 #11） | 50 ms vs 50 ms | 1 : 1.8 | 40 | **30-5-5** | **81.2%** | **+254.7** |

| `TronZero-v1`（旧规则）vs `a1k0n`（2010 #1） | 50 ms vs 50 ms | 1 : 1.5 | 40 | 14-16-10 | 55.0% | +34.9 |

| `sparring_hard` vs `a1k0n`（2010 #1） | 50 ms vs 50 ms | 1 : 7.3 | 40 | 4-16-20 | 30.0% | −147.2 |

| `TronZero-2010-Pure`（0-ply 裸网络）vs `ebrahim` | 0.03 ms vs 50 ms | 1 : 1380 | 40 | 16-1-23 | 41.2% | −61.4 |

| `TronZero-2010-Pure`（0-ply 裸网络）vs `a1k0n` | 0.03 ms vs 50 ms | 1 : 1280 | 40 | 6-5-29 | 21.2% | −227.6 |

| `AstraUF`（本期最强 LLM）vs `a1k0n` | 50 ms vs 50 ms | 1 : 1.5 | 20 | 0-5-15 | 12.5% | −338.0 |



#### B. 真实 2010 规则 328 局 13 对手全量擂台赛（同种子对比）



| 模型（均在 `judge_2010` 真实 2010 规则下实测） | 1v1 胜-平-负（均分） | 4 人局均分（BT） | 12 人局均分（BT） | 加权参考总分 | 多人对撞出局 | 最高 CPU / 超时 |

|---|---:|---:|---:|---:|---:|---:|

| **`TronZero-2010` (`draw=0.40`)** | **181-21-6（0.9207）** | **0.8385（+192.1）** | 0.7879（+157.1） | **+372.2** | **10 次** | **41.5 ms / 0** |

| `TronZero-2010-Nash` (`draw=0.50`) | 175-25-8（0.9014） | 0.8056（+150.7） | **0.8220（+195.7）** | +348.1 | 13 次 | 41.4 ms / 0 |

| `TronZero-v1`（旧规则版） | 181-22-5（0.9231） | 0.7656（+106.1） | 0.7311（+99.9） | +337.5 | 28 次 | 41.6 ms / 0 |

| `TronZero-2010-Pure`（0-ply 裸网络） | 121-28-59（0.6490） | 0.7222（+62.4） | 0.6269（+8.3） | +101.2 | 12 次 | 0.1 ms / 0 |



> **关键发现**：

> 1. **原生 2010 规则训练的价值**：在真实 2010 规则下，原版 `TronZero-v1` 对 `a1k0n` 仅微弱领先 `+34.9 Elo`，而专为 2010 规则训练的 `TronZero-2010` 直接暴涨至 **`+261.9 Elo`（净增 +227 Elo）**；多人局中的双向对撞同归于尽次数也从 28 次降至 **10 次（下降 64%）**。

> 2. **1v1 轻度厌和（Contempt `draw=0.40`）**：纯纳什版（`draw=0.50`）在 120 局直接对决中以 `40-63-17`（`+68 Elo`）压制 `TronZero-v1`，但在均势局面容易与弱对手和平对撞；将 1v1 搜索内平局估值设为 `0.40`（落后时依然积极抢平局，均势时拒绝早段求和）后，对 `a1k0n` 胜率再涨 `+71 Elo`（`59-13-8`），Top-5 单循环总胜分升至 81.9% 登顶第一。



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
│   ├── tronzero_gpu.cpp               # GPU 大模型批量 MCTS 版（TronNet-XL 2.35M，单卡全面压制 v3.1，12p +271.4）
│   ├── tronzero_gpu_pure.cpp          # GPU 0-ply 纯裸网络版（零搜索 1v1 +510.4，总分 +289.8）
│   ├── tronzero_v31_swa914_avx512.cpp # 终极冠军单文件提交（v3.1 + swa_9_14，+530.7，1v1 205-3-0 零负）
│   ├── tronzero_v3_swa_avx512.cpp     # 12 人局峰值版（v3 + swa_top4，+507.2，12p +200.2）
│   ├── tronzero_v3_iter013_avx512.cpp # v3 单点强化冠军（+499.3，对 v1 1v1 +147.2 Elo）

│   ├── tronzero_avx512.cpp            # 本期规则最终版（AVX-512 + SM-MCTS + 子树复用，+458.8）

│   ├── tronzero_portable.cpp          # 本期规则通用标量版（无需 AVX-512，+407.4）

│   ├── tronzero_pure_avx512.cpp       # 本期规则 0-ply 裸网络版（0.033ms/步，+167.5）

│   ├── tronzero_2010_avx512.cpp       # 2010 规则冠军版（SWA 9-10 + draw=0.40，50ms，胜 a1k0n +262 Elo）

│   ├── tronzero_2010_nash_avx512.cpp  # 2010 规则纯纳什版（draw=0.50，12p +195.7）

│   ├── tronzero_2010_pure.cpp         # 2010 规则 0-ply 裸网络版（0.033ms/步）

│   └── tronzero_2010_1000ms.cpp       # 2010 原版 1 秒预算版（950ms / 40K sims，胜 1s a1k0n 10-10-4）

├── src/

│   ├── nn_engine.hpp                  # 本期规则特征提取 + AVX-512 推理 + SM-MCTS

│   ├── model.py                       # PyTorch TronNet、D4 增强、BN 折叠与 FP16/Base85 导出

│   ├── collect_sparring.cpp / run_collect.py / train_sl.py

│   ├── selfplay.cpp / train_rl.py / export_bot.py

│   ├── eval_2010_and_ms.py / render_charts.py

│   ├── gpu/                           # TronZero-GPU（TronNet-XL 2.35M + RTX 5080 CUDA-Graph 服务 + 批量 MCTS）
│   │   ├── model_xl.py                # 234.6 万参数 21×21×22 全盘双尺度 SE-ResNet + BN 折叠
│   │   ├── gpu_server.py              # 零拷贝共享内存 BF16 CUDA-Graph 动态微批推理服务
│   │   ├── nn_engine_gpu.hpp          # C++ 双尺度特征 + 软虚拟损失批量 SM-MCTS + 严格墙钟双预算
│   │   ├── collect_v31_teacher.cpp / selfplay_gpu.cpp / train_gpu.py / export_bot_gpu.py / render_gpu_charts.py
│   ├── v3/                            # TronZero-v3 / v3.1 引擎、深度自博弈训练与制图脚本
│   │   ├── nn_engine_v3.hpp           # 孤立最长路求解器 + 全模式认证割图 + 4×4 反制 + 12p 对撞盾 + AVX-512
│   │   ├── selfplay_v3.cpp            # 16 线程 v3 自博弈与评测引擎（内嵌孤立求解器）
│   │   ├── train_rl_v3.py             # 14 轮 4.5× 12p 深度自博弈强化学习脚本
│   │   ├── export_bot_v3.py           # 单文件 v3.1 Bot 导出器
│   │   └── render_v3_charts.py        # chart4_v3_evolution.png 渲染脚本
│   └── rule2010/

│       ├── build_2010.py              # 生成精确 2010 规则裁判与引擎源码（两阶段对撞判定）

│       ├── nn_engine_2010.hpp         # 2010 对称 Voronoi + step_2010 + AVX-512 SM-MCTS

│       ├── selfplay_2010.cpp          # 16 线程 2010 规则 AlphaZero 自博弈引擎

│       ├── train_rl_2010.py           # 12 轮 2010 规则强化学习训练脚本

│       ├── export_bot_2010.py         # 导出 2010 规则单文件 bot（支持自定义 draw_val_2p）

│       ├── eval_true_2010.py          # 真实 2010 规则 H2H & 328 局全量评测脚本

│       ├── build_human_2010.py        # 2010 人类开源 Bot 适配器生成器（不含第三方源码）

│       └── render_2010_charts.py      # 2010 实测升级图与跨时代算力缩放图渲染脚本

├── weights/

│   ├── sl_best.pt                     # 监督学习最优权重

│   ├── rl_iter013.pt / _fp16.bin      # 本期规则 14 轮自博弈冠军权重

│   ├── tronnet_xl_swa_top4_fp16.pt    # TronNet-XL 2.35M 冠军权重（FP16 紧凑格式，4.7 MB）
│   ├── rl_v3_swa_9_14.pt / _fp16.bin  # v3.1 终极冠军权重（+530.7，BN 重校准 SWA [9,10,12,13,14]）
│   ├── rl_v3_swa_top4.pt              # v3 12 人局峰值权重（+507.2，12p +200.2）
│   └── rl_2010_swa_9_10.pt / _fp16.bin # 2010 规则 12 轮自博弈 + BN 重校准 SWA 冠军权重

├── results/

│   ├── challenge_*_full_report.md / .json

│   ├── sl_history.json / rl_history.json / stats_2010_and_ms.json
│   ├── gpu/                           # TronZero-GPU 官方 328 局、0-ply 82 局报告与 8 轮 RL 日志
│   │   ├── challenge_gpu_full_report.md / .json
│   │   ├── challenge_gpu_pure_report.md / .json
│   │   └── rl_gpu_history.json
│   ├── v3/                            # v3 / v3.1 官方 328 局报告、JSON 与 14 轮训练日志
│   │   ├── challenge_v31_swa914_full_report.md / .json
│   │   ├── challenge_v3_swa_full_report.md / .json
│   │   ├── challenge_v3_i13_full_report.md / .json
│   │   └── rl_v3_history.json

│   └── rule2010/

│       ├── rl_2010_history.json

│       ├── gauntlet_2010_final_c40.json / gauntlet_2010_nash.json / gauntlet_v1_on_2010.json

│       ├── round_robin_top5_2010.json

│       └── human2010_benchmarks.json  # 全部 50ms / 250ms / 1000ms 对人类冠军实测数据

└── charts/

    ├── chart1_cost_lines_ms.png

    ├── chart2_2010_story.png

    ├── chart3_cross_era_2010.png
    ├── chart4_v3_evolution.png
    ├── chart5_gpu_scaling_elo.png
    └── chart6_full_elo_roadmap.png

```



---



## 快速复现



### 1. 直接评测现成的单文件 Bot



克隆 [meow-ai-arena](https://github.com/chen-006/meow-ai-arena) 后，在 `meow-ai-arena/tron` 目录运行：



```bash

# 支持 AVX-512 的 CPU（如 AMD Zen 4/5、Intel 冰湖等）：

python challenge.py /path/to/TronZero/bots/tronzero_v31_swa914_avx512.cpp --full --require-cpu

# 运行 TronZero-GPU（先在一个终端启动 GPU 推理服务，再运行评测）：
python src/gpu/gpu_server.py --weights weights/tronnet_xl_swa_top4_fp16.pt
python challenge.py /path/to/TronZero/bots/tronzero_gpu.cpp --full --require-cpu

# 12 人局峰值版 TronZero-v3（+507.2，12p +200.2）：
python challenge.py /path/to/TronZero/bots/tronzero_v3_swa_avx512.cpp --full --require-cpu

# v1 AVX-512 基线版（+458.8）：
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





### 3. 复现 2010 年规则训练与跨时代评测



```bash

# 1) 生成 2010 规则头文件并编译真实 2010 规则裁判与自博弈引擎

python src/rule2010/build_2010.py --workspace /path/to/meow-ai-arena/tron/workspace

g++ -std=c++20 -O2 -static -Isrc/rule2010 src/rule2010/judge/judge.cpp -o src/rule2010/judge_2010.exe

g++ -std=c++20 -O3 -static -pthread -Isrc/rule2010 src/rule2010/selfplay_2010.cpp -o src/rule2010/selfplay_2010.exe



# 2) 运行 12 轮 AVX-512 2010 规则自博弈强化学习

python src/rule2010/train_rl_2010.py --init_pt weights/rl_iter013.pt --iters 12 --threads 16



# 3) 运行 328 局真实 2010 规则全量擂台赛或 1v1 镜像对决

MEOW_TRON_DIR=/path/to/meow-ai-arena/tron python src/rule2010/eval_true_2010.py gauntlet bots/tronzero_2010_avx512.cpp --full

```



- 跨时代人类对手评测所使用的第三方开源源码（[`a1k0n/tronbot`](https://github.com/a1k0n/tronbot)、[`ebrahim/tronbot`](https://github.com/ebrahim/tronbot)、[`grogers0/grogers-tron-ai`](https://github.com/grogers0/grogers-tron-ai)）**未打包进本仓库**，需自行从上游克隆后使用 `src/rule2010/build_human_2010.py` 生成本地适配层。



---



## 许可与致谢



- 本仓库原创代码、训练权重与评测数据采用 [MIT License](LICENSE)。

- 题目引擎、裁判与强对手榜参照来自 [chen-006/meow-ai-arena](https://github.com/chen-006/meow-ai-arena)（MIT）。

- `charts/` 中的两张对比图引用了原赛事可视化中的选手头像（出处见原仓库 `tron/renderer/assets/avatars/NOTICE.md`，涉及 [ZipZipPipe](https://space.bilibili.com/4168597)、上善无形、小叶子XIYZ 与节目组制作），**相关角色头像不适用本仓库的 MIT 许可，仅作非商业研究对照展示**。

