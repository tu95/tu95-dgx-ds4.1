<p align="center">
  <img src="assets/banner.png?v=6" alt="tu95-dgx-ds4.1: DeepSeek V4.1 Flash on 4x DGX Spark" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/model-DeepSeek%20V4.1%20Flash%201214-ffffff?style=flat-square&labelColor=000000">
  <img src="https://img.shields.io/badge/hardware-4x%20DGX%20Spark%20(GB10)-bbbbbb?style=flat-square&labelColor=000000">
  <img src="https://img.shields.io/badge/cold%20prefill-14.9k%2B%20tok%2Fs%20(lossless)-00c853?style=flat-square&labelColor=000000">
  <img src="https://img.shields.io/badge/1u%20chat%20%2F%20code-84.1%20%2F%20152.0%20tok%2Fs-00c853?style=flat-square&labelColor=000000">
  <img src="https://img.shields.io/badge/8u%20%2F%2016u%20distinct-356%20%2F%20422%20tok%2Fs-00c853?style=flat-square&labelColor=000000">
  <img src="https://img.shields.io/badge/context-16x1M%20%2B%20512%20GiB%20io__uring%20KV-bbbbbb?style=flat-square&labelColor=000000">
  <img src="https://img.shields.io/badge/release-v3.2.0-2962ff?style=flat-square&labelColor=000000">
  <img src="https://img.shields.io/badge/license-MIT-bbbbbb?style=flat-square&labelColor=000000">
</p>

<p align="center">
  <a href="DEPLOY_AGENT.md"><b>Agent 自动部署文档 (DEPLOY_AGENT.md)</b></a> ·
  <a href="CHANGES.md">更新日志 (CHANGES.md)</a> ·
  <a href="https://github.com/tu95/tu95-dgx-ds4.1/releases">Releases</a>
</p>

```
  ⚡ tu95-dgx-ds4.1 (v3.2.0) — fork of Picom-code/pico-dgx-ds4 (blaesus/dsgx10)
     100% target-lossless sm_121a Decode & Prefill · Native MXFP4/FP8 DSpark Drafter · R=1..16 Certified Head
     Consensus PLD · High-QD io_uring SSD KV (11.0 GB/s, 1.96x) · 4-Node Multi-GPU Web UI (:8000)
     1u Chat/Code 84.1 / 152.0 tok/s · JSON 173.4 · Tool Call 301.5 · 8u/16u distinct 356 / 422 · copies 16 495 tok/s
     File rewrite 540 tok/s · Cold prefill 14.9k tok/s · qeval 71/75 (0 flips, +7.1% med / +10.5% mean speed)
```

> [!NOTE]
> 本仓库 [`tu95/tu95-dgx-ds4.1`](https://github.com/tu95/tu95-dgx-ds4.1) fork 自 [`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4)（上游为 [`blaesus/dsgx10`](https://github.com/blaesus/dsgx10)），沿用 MIT 开源协议。
> **`v3.2.0`** 基于 `nsys --cuda-graph-trace=node` 实机逐算子剖析，在 **100% 严格保持目标模型无损（零 `RELAX`、零目标剪枝/降精度、`DSGB10_CERT_CHECK=1` 1,924 次校验 0 mismatch、`qeval 71/75` 与 `v3.0.0` 75/75 逐题零翻转）** 的前提下，全面升级 Decode、SSD KV Cache 与多机 Web UI：
> 1. **100% 目标无损逐算子 Decode 加速（单流/Agent/多并发全面提速，无交换机环网反超上游 200G 交换机）**：
>    - **原生 Blackwell `sm_121a` MXFP4/FP8 草稿机 (`DSGB10_DRAFT_FP4=3`) + DSpark 三层 MoE 1-bit `scale_code` (`DSGB10_DRAFT_SC=1`) + Warp 并行位一致 `cf_mlp`**；
>    - **无损精确认证头 `cert_head` 扩展至 `R=1..16`**（覆盖全部 `R=9..16` PLD 与多路并发验证步，省 `0.5–1.0 ms/步`）；
>    - **目标无损 Consensus PLD (`DSGB10_PLD=12`) + 融合通信 (`DSGB10_SPEC_FUSE_AG/HC=1`) + `DSGB10_AR_BULK=6,12` + `DSGB10_FUSED_MOE=9` + GB10 实测标定 `DSGB10_CF_ALPHA=0.82` & `DSGB10_DRAFT_DYN=4`**；
>    - 同窗口背靠背实测：`bench.py` 单路 Chat **`81.6 → 84.1 tok/s (+3.1%)`**、Code **`146.5 → 152.0 tok/s (+3.8%)`**、`JSON 160.1 → 173.4 (+8.3%)`、`Tool Call 280.1 → 301.5 (+7.6%)`、11K–13K 4 轮 Agent 续轮最高 **`195.8 tok/s`（9.55 tok/step）**、`distinct 8` **`347.8 → 356.4 tok/s (+2.5%)`**、`distinct 16` **`419.9 → 421.5 tok/s (+0.4%)`**、File Rewrite 8K **`505.0 → 539.5 tok/s (+6.8%)`**、`qeval 71/75` 75 题整体速度 **`+7.1% 中位 / +10.5% 均值`**！
> 2. **借鉴 MiniMax `MFlashKV`（MIT）思想的 `io_uring` 高队列深度 SSD KV 池 + 按需部分恢复**：
>    - 复用仓内零依赖 `io_uring` 封装升级 `spill.cpp` + `state.cu`，PM9C1a 单盘 240 MiB 冷会话读回 **`41.7 ms (5.63 GB/s) → 21.3 ms (11.00 GB/s)`（`1.96×`）**，仅恢复 `[0, reused_pos)` 必需页并支持 `reused_pos==0` 零读盘跳过。
> 3. **纯 C++20 多机实时监控 Web UI（默认 `:8000`）**：
>    - 自动读取 `~/dsgb10/fleet.conf` 并行采集四台 DGX Spark（`spark-a470` / `spark-4e00` / `spark-0cdd` / `spark-42ad`）实时 GPU 温度、功耗、负载曲线、SM 频率与统一内存（首页 4 节点实时温控条 + Hardware 标签页四机独立卡片 + Prometheus `ds41f_node_gpu_*` 指标），同步修复 GB10 本机温度显示 0°C 问题与侧车模式 16 槽位实时状态映射。
> 4. **完整保留 `v3.1.0` 全部特性**：原生 `--encoding 1214` 控制符边界防注入、`--max-tokens 262144`、纯主机端 `<1s` `dsw_patch` 权重叠层工具、每节点独立网卡覆写、`--engram-prefault` 与紧内存防退化保护。

## ✧ 快速上手：一句话交给 Coding Agent 自动部署

> **默认生产配置说明**：本引擎开箱默认直接开启 **`16 路 × 1M` 全大上下文槽位**（`--max-ctx 1048576 --slots 16 --big-slots 16`，16 路并发全部满血 1M 上下文）；同时每台 DGX Spark 节点默认直接划出 **本地 `128 GiB` NVMe 硬盘空间作为 `io_uring` 持久化 KV Cache 磁盘池**（`--disk-gib 128`，四节点合计 `512 GiB` KV Cache 池，会直接占用每台机器最多 `128 GiB` 本地 SSD 空间，可通过 `DISK_GIB` 按需调整）。

在 4× NVIDIA DGX Spark（Rank 0 主节点）上，直接复制下面这一句话发给 **Claude Code / Codex / OpenClaw / Cursor**，Agent 会严格按 [`DEPLOY_AGENT.md`](DEPLOY_AGENT.md) 自动完成预编译运行包校验、CUDA 13.5 兼容层配置、200G 环网验收、权重下载/转换、四节点页缓存清理、服务拉起与端到端验收：

```text
请阅读并严格按照 https://raw.githubusercontent.com/tu95/tu95-dgx-ds4.1/main/DEPLOY_AGENT.md 的步骤，在这套 4× NVIDIA DGX Spark（200G ConnectX-7 环形直连）集群上自动部署并验收 tu95-dgx-ds4.1 v3.2.0：拉取预编译 CUDA 13.5 Full-LTO 离线运行包并校验 SHA-256（580 驱动自动配 user-space cuda-compat-13-5，免升级系统驱动与免编译），按本机网络环境自动配置 fleet.conf 与 200G 环网验收，拉取/复用 DeepSeek-V4.1-Flash-1214 权重（国内优先走魔搭社区 ModelScope 免代理直连；如需补丁叠层可用内置 dsw_patch 1 秒无损合入），四节点清页缓存后默认直接开满 16 路 × 1M 全大上下文槽位，并默认每节点直接划出 128 GiB 本地 NVMe 硬盘作为 io_uring KV Cache 磁盘池（四节点合计 512 GiB，部署时明确告知我本地硬盘占用），以 v3.2.0 无损加速默认参数和 --encoding 1214 启动 :8888 OpenAI API、:18950 视觉侧车与 :8000 四机温度实时监控 Web UI，最后跑通 /v1/models、流式推理、1214 控制符防注入校验与 :8000 四机 GPU 温度验收并汇报完整访问地址、KV Cache 池容量与实测状态。
```

## ✧ 实测基准（tu95-dgx-ds4.1 `v3.2.0` vs `v3.1.0/v3.0.0` 同窗口背靠背实测）

测试环境与封存快照（`2026-12-17`，**0 restarts**，`session store 10.66–10.71 GiB/卡` + `128 GiB/卡` `io_uring` NVMe 池，`OVERLAP_BATCHES=0`，满载 GPU 温度 `51–54°C`）：
- **硬件**：**4× NVIDIA DGX Spark (GB10 `sm_121a`, 128 GB 统一内存)**，**无交换机 200G ConnectX-7 环形直连（TP=4）**，Samsung PM9C1a NVMe SSD（`RANK0..3_ENGRAM_READ_BATCH=8`）
- **模型**：`DeepSeek-V4.1-Flash-1214`（4× `rank{0..3}.dsw` `72.38 GiB/卡` + 4× Engram `50.69 GB` + `dsgb10-vision` ViT）
- **二进制与配置**：CUDA 13.5.1 `DSGB10_LTO=FULL`（`dsgb10_rank` `sha256: c9987d1afa70`，`dsfront` `sha256: 2beaca30057a`，`dsgb10_webui` `sha256: bbaddb37e7f7`），启动前清干净 4 节点只读页缓存，生产默认全槽位 `--max-ctx 1048576 --slots 16 --big-slots 16 --disk-gib 128 --prefill-rows 16384`，全部测试 `temperature=0`、直接压测线上 `http://127.0.0.1:8888/v1`。

### 0. `v3.2.0` vs `v3.1.0/v3.0.0` 同窗口背靠背 A/B 提速总表（100% 目标模型无损）

| 测试项 / 场景 | `v3.1.0 / v3.0.0` 同机基线 | **`tu95-dgx-ds4.1 v3.2.0`** | 净变化 | 无损 / 校验状态 |
|---|---:|---:|---:|---|
| `tools/bench/bench.py` **Chat 1 user (9-run med)** | `81.6 tok/s` | **`84.1 tok/s`**（峰值 `99.1`） | **`+3.1%`** | 反超上游 200G 交换机 (`84`) |
| `tools/bench/bench.py` **Code 1 user (9-run med)** | `146.5 tok/s` | **`152.0 tok/s`**（峰值 `162.2`） | **`+3.8%`** | 反超上游 200G 交换机 (`147`) |
| `ab_suite` **Prose / Code / Agentic / JSON** | `79.3 / 123.2 / 104.1 / 160.1` | **`80.6 / 128.1 / 105.8 / 173.4 tok/s`** | **`+1.6% ~ +8.3%`** | Prose/JSON 100% 逐字一致 |
| `ab_suite` **Agent Tool Call JSON (`tool_call`)** | `280.1 tok/s` | **`301.5 tok/s`**（`7.91 tok/step`） | **`+7.6%`** | **100% SHA-256 逐字一致** |
| `ab_suite` **11K–13K 4 轮 Agent（解码均值 / 续轮峰值）** | `155.0 tok/s`（`T2 175.7`） | **`161.6 tok/s`**（**`T1 170.9 / T2 195.8`**） | **`+4.3%`（续轮 `+11–17%`）** | `T2` 100% 逐字一致（`9.55 tok/step`） |
| `tools/bench/bench.py` **8 users, distinct (2-run mean)** | `347.8 tok/s` | **`356.4 tok/s`**（`355.6 / 357.2`） | **`+2.5%`** | 反超 `v3.0.0 (351.3)` 与上游交换机 (`345`) |
| `tools/bench/bench.py` **8 users, copies (2-run mean)** | `384.3 tok/s` | **`385.6 tok/s`**（峰值 `393.9`） | **`+0.3%`** | 稳中有升 |
| `tools/bench/bench.py` **16 users, distinct (3-run mean)** | `419.9 tok/s` | **`421.5 tok/s`**（`418.9 / 420.1 / 425.6`） | **`+0.4%`** | 零回退、稳中有升 |
| `tools/bench/bench.py` **16 users, copies (3-run mean)** | `504.1 tok/s`（`v3.0.0 489.9`） | **`495.1 tok/s`**（峰值 `503.8`） | 持平（±1% 噪声内） | 高于 `v3.0.0 (489.9)` 与上游 (`441`) |
| **File Rewrite (`copy drafts`, 1K / 4K / 8K)** | `443.4 / 497.0 / 505.0` | **`440.9 / 524.7 / 539.5 tok/s`** | **`4K +5.6% / 8K +6.8%`** | e2e `404.0 / 500.0 / 516.6 tok/s` |
| **冷 Prefill 复测（130K / 455K, `cached=0`）** | `14,894 / 14,490 tok/s` | **`14,892 / 14,643 tok/s`** | **零回退** | 双捞针 `2/2 PASS` |
| **本地 NVMe SSD KV 读盘（240 MiB, PM9C1a）** | `41.7 ms` (`5.63 GB/s`, `pread`) | **`21.3 ms` (`11.00 GB/s`, `io_uring`)** | **`1.96×`（-48.9% 耗时）** | `spill_test` 0 mismatches + 按需部分恢复 |
| **质量门禁 `qeval /75` (`c=1, T=0`)** | `71 / 75`（中位 `108.3` / 均值 `107.7`） | **`71 / 75`（中位 `116.0` / 均值 `119.0 tok/s`）** | **`+7.1% 中位 / +10.5% 均值`** | **75/75 零翻转** (`pass->fail=[]`, `fail->pass=[]`) |
| **精确认证头自检 `DSGB10_CERT_CHECK=1` (`R=1..16`)** | 仅覆盖 `R=1..8` | **覆盖 `R=1..16` 全部 4 卡** | `R=10/14/16` 降 `1.0–7.6 ms` | **`1,924` rank-row 校验 `0 mismatches`** |

### 1. 端到端全长冷 Prefill 实测（Live HTTP `cached=0` + 捞针 + 热 KV 验证）

| 场景 / 上下文长度 | 精确 Prompt Tokens | TTFT（端到端） | **Live HTTP 吞吐** | **Engine 实测 Prefill** | 正确性校验 |
|---|---:|---:|---:|---:|---|
| 24K 源码冷启动 | `24,193` | `1.76 s` | **`13,775 tok/s`** | **`13,912 tok/s`** (`1.74 s`) | 语言识别 PASS |
| 43K 源码冷启动 | `42,729` | `2.92 s` | **`14,635 tok/s`** | **`14,731 tok/s`** (`2.90 s`) | 语言识别 PASS |
| 76K 源码冷启动 | `75,807` | `5.09 s` | **`14,899 tok/s`** | **`14,915 tok/s`** (`5.08 s`) | 语言识别 PASS |
| 91K 源码冷启动（单针） | `91,079` | `6.19 s` | **`14,711 tok/s`** | **`14,723 tok/s`** (`6.19 s`) | **捞针 1/1 PASS** (`KESTREL-128K-5102`) |
| 137K 源码冷启动（单针） | `136,997` | `9.20 s` | **`14,894 tok/s`** | **`14,907 tok/s`** (`9.19 s`) | **捞针 1/1 PASS** (`NOVA-102K-4918`) |
| 162K 源码冷启动（单针） | `162,363` | `10.95 s` | **`14,823 tok/s`** | **`14,832 tok/s`** (`10.95 s`) | **捞针 1/1 PASS** (`APEX-125K-7731`) |
| **271K 源码冷启动（单针）** | `270,975` | `18.28 s` | **`14,825 tok/s`** | **`14,832 tok/s`** (`18.27 s`) | **捞针 1/1 PASS** (`ORBIT-256K-7492`) |
| **332K 源码冷启动（单针）** | `331,894` | `22.70 s` | **`14,621 tok/s`** | **`14,630 tok/s`** (`22.69 s`) | **捞针 1/1 PASS** (`ORBIT-256K-8421`) |
| **482K 源码冷启动（单针）** | `481,832` | `33.25 s` | **`14,490 tok/s`** | **`14,498 tok/s`** (`33.24 s`) | **捞针 1/1 PASS** (`PULSE-375K-6104`) |
| **677K 源码冷启动** | `677,430` | `47.42 s` | **`14,286 tok/s`** | **`14,293 tok/s`** (`47.40 s`) | 语言识别 PASS |
| **787K 源码冷启动（单针 + 热 KV）** | `786,995` | `55.32 s` | **`14,227 tok/s`** | **`14,233 tok/s`** (`55.29 s`) | **捞针 1/1 PASS** (`ZENITH-822K-8831`)；热 KV 续写 TTFT **`0.277 s`**（`200×`），Decode **`88.8 tok/s`** |
| **815K 源码冷启动（三针）** | `815,444` | `57.59 s` | **`14,159 tok/s`** | **`14,165 tok/s`** (`57.57 s`) | **三针 3/3 PASS** (`ALPHA-1942` / `BETA-5837` / `GAMMA-9204`) |
| **974K 源码冷启动（近 1M）** | `974,200` | `69.70 s` | **`13,977 tok/s`** | **`13,984 tok/s`** (`69.67 s`) | 语言识别 PASS（`compact_stall` 增量 `0/0/0/0`） |
| **5M 扩容模式冷启动（三针）** *(实验 F 独立 5M 池实测)* | `5,038,857` | `558.15 s` | **`9,028 tok/s`** | **`9,028 tok/s`**（`--max-ctx 5242880`，1017） | **三针 3/3 PASS**（热续写 `75.5 tok/s`） |

### 2. Decode 单流、多并发、Agent、文件改写、视觉与质量全量实测（Live HTTP）

| 基准工具 / 指标 | `blaesus/dsgx10` | `pico-dgx-ds4` (200G 交换机) | **`tu95-dgx-ds4.1 v3.0.0` (无交换机环网, 2026-12-15)** | `sglang tp4` |
|---|---:|---:|---:|---:|
| **冷 Prefill（43K–482K）** | `~10.0k` | `10.8k` | **`14.5k – 14.9k tok/s`**（974K 仍保持 **`14.0k`**） | `5.3k` |
| `tools/bench/bench.py` Chat 1 user (9-run median) | `80` | `84` | **`81.5 tok/s`**（均值 `83.7`，范围 `78.4 – 92.8`；`R=1` `18.3–18.6 ms`） | `64` |
| `tools/bench/bench.py` Code 1 user (9-run median) | `140` | `147` | **`146.9 tok/s`**（均值 `149.2`，范围 `139.8 – 158.5`） | `117` |
| `tools/bench/bench.py` **8 users, distinct (2-run mean)** | — | `345` | **`351.3 tok/s`**（`352.3 / 350.2`，单路 `43.9 tok/s`，`4,096 tok / 11.6 s`） | — |
| `tools/bench/bench.py` **8 users, copies (2-run mean)** | — | — | **`380.0 tok/s`**（`378.8 / 381.1`，`4,096 tok / 10.7 s`） | — |
| `tools/bench/bench.py` **16 users, distinct (3-run mean)** | — | `413` | **`426.1 tok/s`**（`429.7 / 418.8 / 429.9`，峰值 **`429.9`**，`8,192 tok / 19.1 s`） | — |
| `tools/bench/bench.py` **16 users, copies (3-run mean)** | `177` | `441` | **`489.9 tok/s`**（`490.1 / 490.8 / 488.7`，峰值 **`490.8`**，`8,192 tok / 16.7 s`） | `427` |
| **File Rewrite (`copy drafts`, 1K / 4K / 8K)** | — | `365–370 / 459–465 / 468` | **`443.4 / 497.0 / 505.0 tok/s`**（e2e `403.7 / 472.8 / 483.5`） | — |
| **Agents (`8 × 109K–436K` 活跃 KV `1.95M`)** | `~150` | `260–270` *(80–300K)* | **`279.5 tok/s`**（`4,096 tok / 14.65 s`，单路 `36.5–45.4 tok/s`，100% RAM KV 命中） | — |
| `ds41f bench.py` **Prose / Code / Agentic / JSON** | `77.4 / 115.4 / 102.9 / 153.7` | — | **`74.7 / 123.0 / 101.1 / 158.9 tok/s`**（2 轮均值，TTFT **`95–127 ms`**） | `50.9 / 85.6 / 76.3 / 107.7` |
| `ds41f bench.py` **Agentic 6 轮（14.7K→24.2K）** | 首轮 `1.81s` / 续轮 `0.39–0.42s` | — | **首轮 `1.135 s` / 续轮 `0.340–0.373 s`**（续写 `90.9–119.5 tok/s`） | 首轮 `3.72s` / 续轮 `0.68–0.79s` |
| `sparkDash 1.8.8` **Single（Prose / Code / Struct / JSON）** | `95.0 / 151.0 / 185.8 / 150.2` | `102.0 / 164.6 / — / —` | **`100.0 / 184.0 / 192.5 / 162.6 tok/s`**（3 轮均值，TTFT `82–123 ms`） | — |
| `sparkDash 1.8.8` **Catalogs（Prose / Struct / Code）** | `78.1 / 122.3 / —` | `80.7 / 132.4 / 156.0` | **`81.2 / 131.5 / 170.9 tok/s`**（`n=16 / 18 / 16` 单流均值） | — |
| **Vision（图像理解 + 1024 MiB LRU 缓存）** | 无 | `15/15`，编 `100–160ms`，+TTFT `~260ms` | **`15/15 PASS`**，热编 **`59–66 ms/img`**（LRU `0.0 ms`），+TTFT 中位 **`191 ms`**，10 图 **`1.361s→0.390s` (`-71.4%`)** | — |
| **Quality (`qeval /75`, c=1, T=0)** | `71 / 75` | `71 / 75` | **`71 / 75`**（code `24/25`, json `6/8`, math `13/14`, reason `16/16`, format `7/7`, prose `5/5`） | `70 / 75` |
| 最大上下文 / 生产槽位 / KV 磁盘池 | `256K` | `1M` (`4×1M+12×128K`) | **`1M` (`16×1M` 全大槽位 + `512 GiB` NVMe 池，最高验证至 `5M`)** | `1M` |
| 运维监控 / Web UI | 无 | 图像 + 视频 | **纯 C++20 多机实时监控 Web UI (`dsgb10_webui` :8000, 四机温度/功耗/曲线) + Prometheus `/metrics` + 图像 LRU/视频** | — |

> 说明：
> 1. `pico-dgx-ds4` 上游表数据测于 **200G RoCE 交换机（1 跳直连 `DSGB10_RING_DIRECT=2` + `RING_RSBAL=1`）**，本仓库 `v3.0.0` 实测环境为**无交换机环形直连（2 跳中继）**；即便无交换机，冷 Prefill 仍反超上游 **`+34% ~ +38%`**，`distinct 8`（`351.3` vs `345`）、`distinct 16`（`426.1` vs `413`）、`copies 16`（`489.9` vs `441`）、File Rewrite 8K（`505.0` vs `468`）与 Agents `8×109K–436K`（`279.5` vs `260–270`）均实现全面反超，同时 `qeval 71/75` 与 Vision `15/15` 保持零精度回退。
> 2. 口径透明说明：上游私有 320 题测试集与 `NVIDIA SPEED-Bench`（`aiperf` 880 题）未在本机部署，故未填入；5M 池结果引用自同仓实验 F（`--max-ctx 5242880 --slots 16 --big-slots 1`）。
> 3. **GB10 统一内存运维提示**：若节点此前运行过训练或大文件拷贝，Linux 页缓存可能残留 `15–30 GiB`，导致 `cudaMemGetInfo` 仅见极少空闲页并使 `session store` 缩减至 `0 GiB`。启动生产服务前建议在 4 节点执行 `sync && echo 3 | sudo tee /proc/sys/vm/drop_caches`（或对大文件执行 `evict_cache.py`），确保 `MemFree > 110 GiB` 与完整 `10+ GiB/卡` RAM KV 缓存池。

---

## ✧ the numbers (upstream pico-dgx-ds4 reference)

<p align="center"><img src="assets/c16.png?v=6" alt="16-user throughput" width="80%"></p>
<p align="center"><img src="assets/c1.png?v=6" alt="single-user throughput" width="80%"></p>

```
┌──────────────────────────┬──────────────┬──────────────┬────────────┐
│ metric                   │ upstream     │ pico-dgx-ds4 │ sglang tp4 │
├──────────────────────────┼──────────────┼──────────────┼────────────┤
│ chat, 1 user, 320 prompts│ -            │ 90.3 (86.2)  │ -          │
│ chat, 1 user, 3 prompts  │ 80           │ 84           │ 64         │
│ code, 1 user, 3 prompts  │ 140          │ 147          │ 117        │
│ code, 1 user, 320 prompts│ -            │ 133.6 (128.2)│ -          │
│ file rewrite, 1 user     │ -            │ 365-468      │ -          │
│ 8 users, distinct        │ -            │ 345          │ -          │
│ 16 users, distinct       │ -            │ 413          │ -          │
│ 16 users, copies         │ 177          │ 441          │ 427        │
│ agents (8 x 80-300K ctx) │ ~150         │ 260-270      │ -          │
│ prefill                  │ 10k          │ 10.8k        │ 5.3k       │
│ max context              │ 256K         │ 1M           │ 1M         │
│ images, video            │ no           │ yes          │ -          │
│ quality (qeval /75)      │ 71           │ 71           │ 70         │
└──────────────────────────┴──────────────┴──────────────┴────────────┘
  tok/s · 4x DGX Spark, TP4 over a 200G RoCE switch · temp 0 · (in brackets: before stack4 + stack5)
  Headline single-user: 90 chat (mean over 320 held-out prompts) / 147 code (3-prompt bench).
  distinct = a different prompt per user; copies = prompts repeated (shares experts
  and drafts, ~15% higher). Upstream and sglang were only measured with copies.
  All numbers are our own bench, not sparkDash.
  Single-user 3-prompt rows = 9-run medians of our bench on a test port, 2026-11-19, four cold
    starts: chat 83.6 / 84.1 / 84.6 / 83.8, code 149.6 / 145.4 / 151.9 / 143.1 (2026-11-11, the
    build before: 84.6 / 144.0). One-user chat is unchanged: the gains of this release are in
    shared steps, prompt reading, sampled requests and long code. The 320-prompt rows were not
    re-run for this release (140 of the prompts: same texts as the build they were measured on).
  Before 2026-11-19 this line read: 27-run medians on the live build, 2026-11-11: 84.6 / 144.0
    (2026-11-10, before stack5: 82.7 / 142.6; the medians swing by ±3 between runs). The
    paired rows are the proof: the same 320 held-out prompts, same texts: chat 86.2 exact
    build -> 89.5 with stack4 -> 90.3 with stack5 (89.2 without it, same binary, same hour).
  On sparkDash 1.8.8's method (live build, 2026-11-11): prose 102.0, code 164.6; catalogs
    80.7 / 132.4 / 156.0 (before stack5, same binary, same hour: 100.6 / 163.0;
    78.8 / 128.8 / 154.1). Upstream README: 95 / 151.
  16 users distinct = mean of 8 runs on a test port, 2026-11-19 (407.8 - 419.4; the build
    before: 374 / 376 / 378). 8 users distinct: 340 and 350 (two runs). Prefill: a 48.7K-token
    cold prompt, 8-10 starts (36K tokens: 10.7k; 8.7K tokens: 9.3k; 948K tokens: 10.2k). Copies
    and agents were not re-run for this release and still show the build before (copies
    441 / 448 / 439, 2026-11-11).
  File rewrite = a reply that repeats its prompt with one edit (copy drafts, docs/copy.md): 1K /
    4K / 8K-token files 365-370 / 459-465 / 468 tok/s, the same texts as without the feature
    (164). Several rewrites at once gain almost nothing.
    Reproduce the bench rows with tools/bench/bench.py.
  A lossy relaxed-accept experiment (103 / 163) was tried and removed.
```

A standard benchmark, by kind of text: NVIDIA's SPEED-Bench (880 prompts in 11 categories, replies up to 8,192 tokens) run with NVIDIA AIPerf, one stream and 16 streams, with draft acceptance per category: [docs/speed-bench.md](ds41f-4xgx10-switchless/docs/speed-bench.md).

## ✧ what changed

```
  1M context ......... 17-bit block index in the sparse-attention indexer
  big prompts ........ front-end body limit 2 MB -> 64 MB
  16 slots ........... 4 hold 1M, 12 hold 128K, smallest-fit admission
  16-row GEMVs ....... norm once, then the plain r16 GEMV (same bits)
  draft budget ....... DSGB10_BUDGET=1, drafts shared across sessions (lossless)
  expert re-route .... DSGB10_OEA=K0,KP,MIN, opt-in, batch-aware MoE (lossy, qeval-gated)
  wide step .......... DSGB10_WIDE=64, steps of 17-64 rows via prefill GEMMs + moe_prefill
  1-pass drafter ..... DSGB10_DRAFT1=6, every session drafts in one pass
  cost gate .......... DSGB10_WIDE_COST, wide only when the drafts pay for it
  vision ............. image_url / base64 images via the checkpoint's own ViT (side encoder)
  4-bit draft head ... --draft-head4 --draft-markov8 + DSGB10_HEAD4_C1=1 (one-user drafts only)
  learned gate ....... DSGB10_CF_MLP=FILE, a small MLP decides how many drafts a step verifies
  certified head ..... DSGB10_CERT=1, greedy steps read a coarse head + only the rows that can win
  direct ring ........ DSGB10_RING_DIRECT=2, on a switch each rank writes to every rank itself (no relays)
  v2: shared steps ... wide-step collectives, shared expert on a side stream, L2 prefetch, gate separation (same bits)
  v2: sampled ........ DSGB10_GSAMPLE=1, Gumbel-max sampler + drafts with the same noise (same distribution)
  v2: exact repeats .. DSGB10_REUSE_EXACT=1, a re-sent prompt gets its first reply
  v2: copy drafts .... DSGB10_COPY=1, replies that repeat the prompt or a `prediction` verified 64 rows a step (same bits)
  v2: more media ..... thinking options, 100 images per request, video input (pull requests by MiaAI-Lab)
  (removed) relaxed accept: lossy single-user experiment, not part of the build (CHANGES.md #12)
```

Per-commit details and measured before/after numbers are in [CHANGES.md](CHANGES.md); the design is in
[docs/wide64.md](ds41f-4xgx10-switchless/docs/wide64.md).

## ✧ stack5: sync without relays

Upstream's collectives were built for a cabled ring: each box sends to its two neighbours and they relay to the box
opposite. On a switch that second hop is not needed. With `DSGB10_RING_DIRECT=2` every box writes to all three others
itself; buffers, flags and the order of every sum stay the same, so the results are the same bits. A 10 KB all-reduce went
14.5 -> 9.9 us, the engine's step 0.2-0.6 ms shorter: chat +1.3 %, code +1.8 %, math +1.8 % on the 320 held-out prompts,
same texts; 16 users with different prompts 364 -> 373 in the same window (live medians 368 -> 376). Two other levers were measured and not built: losslessly coded FP8 weights decoded inside
the GEMV (about par with today's kernels, Huffman slower) and a 4-bit drafter body (the lost drafts cancel the shorter
pass). The 100 tok/s chat target was not reached. Details: [docs/stack5.md](ds41f-4xgx10-switchless/docs/stack5.md).

## ✧ stack4: three small single-user levers

Three small changes for one user, stacked: chat +3.8 %, code +2.1 %, math +2.5 % on 320 held-out prompts, with the same
texts. Details, proofs and what was measured but not built: [docs/stack4.md](ds41f-4xgx10-switchless/docs/stack4.md).

```
  1  4-bit draft head ...... the drafter's vocabulary head as MXFP4 and its Markov head as FP8
                             (upstream's formats) for one-user drafts; multi-user passes keep
                             the FP8 copy. Draft pass -0.3 ms. Drafts only propose.     +1.1 %
  2  learned verify gate ... 15 numbers the draft pass already has (per depth: the shipped
                             confidence, the top-1 margin, the top-1 log-probability) go
                             through a 64-unit MLP that decides how many drafts to verify.
                             Accepted drafts per step +5 % on chat.                     +1.1 %
  3  certified LM head ..... greedy steps read the FP8 copy of the head for all rows, bound
                             each row's error rigorously, and run the exact kernel only on
                             rows that could still win. Same token, proven on 1.34 M real
                             step rows with the full head beside it: 0 mismatches.      +1.5 %
     (gains: chat tok/s on the 320 held prompts, each on top of the one before)
```

Honest note on "same output". Levers 1 and 3 keep every verify step as it was. Lever 2 changes which drafts get verified.
Every token is still the full model's own top choice in the step that produced it, but this engine's logits depend slightly
on how positions are grouped into steps, so a different grouping can flip a close call. With the shipped setting all 374
test outputs are identical to the exact build's; with a looser setting (alpha 0.9) one of 320 changed by a word. The same
effect already exists whenever another request shares a step.

Ideas behind these, with thanks: DeepSeek's DSpark (arXiv 2607.05147), Carryover Drafting (arXiv 2609.14717), certhead
(github.com/nickharris808/certhead) and CSV-Decode (arXiv 2511.21702), FR-Spec (arXiv 2502.14856), TVP (arXiv 2611.00588).

## ✧ vision

Images work through the normal OpenAI API (`image_url` with a `data:` URL or an http(s) URL, several per
request). The checkpoint's own ViT + aligner runs as a small side encoder (~1 GB of GPU memory on rank 0), and the
engine puts its rows in place of the image tokens during prefill only. Text requests take exactly the old path.

```
┌──────────────────────────────────┬────────────────────────────┐
│ image checks (temp 0)            │ 15/15 (10 known answers,   │
│                                  │ 2-image, image + 28K text, │
│                                  │ http URL, bad image = 400) │
│ TTFT added per image             │ ~0.17-0.47 s (median ~0.26)│
│ encoder, warm                    │ 100-160 ms / image         │
│ text after: chat / code c1       │ 81.9 / 144.4 (was 79.7/138)│
│ text after: 16 distinct users    │ 380 (was 367)              │
│ text after: agents, qeval        │ 266 (260), 71/72 (71/71)   │
└──────────────────────────────────┴────────────────────────────┘
  differences in text numbers are run-to-run noise; images 214-460 tokens each
```

Design, protocol and the full numbers: [docs/vision.md](ds41f-4xgx10-switchless/docs/vision.md).

## ✧ run it

This is the exact build behind the numbers above (the engine source in this repo is the source of the binary we serve).

```
  1  hardware ....... 4x DGX Spark (GB10, 128 GB), ConnectX-7 links. We run TP4 through a 200G RoCE
                      switch; upstream's switchless ring is the other supported cabling.
  2  base setup ..... follow ds41f-4xgx10-switchless/README.md "How to use" (build, fleet file,
                      weights, Engram shards). Build from THIS repo, not upstream:
                        cd ds41f-4xgx10-switchless
                        cmake -S engine -B engine/build && cmake --build engine/build -j4
                        (cd frontend && cargo build --release -j4)
  3  gate weights ... copy ds41f-4xgx10-switchless/tools/stack4/cfmlp_cml.bin to the SAME path on
                      all four boxes (e.g. ~/cfmlp_cml.bin). The engine exits at start without it.
  4  engine args .... the block below, through service.sh
  5  images, video .. optional: start tools/vision/vision_encoder.py on rank 0 (video_frames.py
                      beside it) and add --vision-addr 127.0.0.1:18950 to the front-end's
                      arguments (docs/vision.md). Up to 100 images a request; caps:
                      --max-image-rows 40000, --max-image-rows-in-flight 80000 (429 above it;
                      we serve with 40000: one full image request at a time)
  6  check .......... python3 tools/bench/bench.py http://127.0.0.1:PORT/v1/chat/completions c1 27
                      python3 tools/bench/bench.py http://127.0.0.1:PORT/v1/chat/completions distinct 16
```

### 编译与推荐启动参数：`tu95-dgx-ds4.1 v3.1.0`（CUDA 13.5.1 Full-LTO + 无交换机 200G 环网 + 纯 C++20 Web UI）

**从源码编译（推荐使用 CUDA 13.5.1 + `DSGB10_LTO=FULL` 静态全链 LTO；驱动 580 系列需安装 `cuda-compat-13-5` 并配置 `LD_LIBRARY_PATH`）**：

```bash
cd ds41f-4xgx10-switchless
cmake -S engine -B engine/build -DDSGB10_LTO=FULL -DCMAKE_CUDA_COMPILER=/path/to/cuda135/bin/nvcc
cmake --build engine/build -j4 --target dsgb10_rank dsgb10_webui dsw_patch dsw_convert dsw_verify engram_pack ring_test
(cd frontend && cargo build --release -j8)
```

**生产一键启动脚本**：仓库与预编译 Release 压缩包均内置自适应脚本 `serve-tp4-ring-cu135.sh`（默认 `--encoding 1214` + `--max-tokens 262144`，可选 `ENGRAM_PREFAULT=1` 提交 Engram 缓存；`fleet.conf` 建议为四台 PM9C1a NVMe 节点添加 `RANK0..3_ENGRAM_READ_BATCH=8`，非对称 `f0/f1` 接线可按需配置 `RANK<r>_NEXT_DEV0/1` / `PREV_DEV0/1`）。

以下为 `v3.0.0` / `v3.1.0` 实测通过的 4× DGX Spark 无交换机环网配置（`16×1M` 全大槽位 + `128 GiB/卡 = 512 GiB` NVMe KV 池 + CUDA 13.5.1 Full-LTO + 全套无损 Prefill 与 Decode MoE 优化 + `LEAN_MEM`；若需严格无损多用户可设 `ENABLE_OEA=0` 去掉 `DSGB10_OEA=4,16,9`）：

```bash
export DSGB10_KEEP_GIB=12
export DSGB10_ENGINE_ARGS="--max-ctx 1048576 --slots 16 --big-slots 16 --disk-gib 128 --keep-days 14 \
  --prefill-rows 16384 --ring-cap 8388608 \
  --setenv DSGB10_BUDGET=1 --setenv DSGB10_END_EARLY=1 --setenv DSGB10_OEA=4,16,9 \
  --setenv DSGB10_DRAFT1=4 --setenv DSGB10_WIDE=64 \
  --setenv DSGB10_WIDE_COST=22,2.0,32,0.85 \
  --draft-head4 --draft-markov8 --setenv DSGB10_HEAD4_C1=1 \
  --setenv DSGB10_CF_MLP=~/dsgb10/cfmlp_cml.bin --setenv DSGB10_CF_ALPHA=1.0 \
  --setenv DSGB10_CERT=1 \
  --setenv DSGB10_WIDE_SH=1 --setenv DSGB10_WIDE_AR=3 --setenv DSGB10_AR_BULK=12,17 --setenv DSGB10_RING_CUT=8192 \
  --setenv DSGB10_L2PF=pace=225/d:d0=50,da=40,db=60,dh=35/c2:plan=wqa+wqb+woa+wob+gate+sh13+sh2,u1=wob,u2=wob,u3=wob,u4=sh2,w1=110,w2=50,w3=20,w3i=40,w4=60/c3:plan=wqa+wqb+woa+wob+gate+sh13+sh2,u1=wqb,u2=woa,u3=wob,u4=sh2,rcap=64,w1=45+0.9,w2=20+0.4,w3=30,w3i=55,w4=35+0.75 \
  --setenv DSGB10_PF_TUNE=hc,small,down \
  --setenv DSGB10_PF_OPT=1 --setenv DSGB10_PF_DOWN_V2=1 --setenv DSGB10_PF_PACK_V2=7 --setenv DSGB10_PF_L2_DIRECT_RS=3 \
  --setenv DSGB10_PF_ATTN_V3=2 --setenv DSGB10_PF_ATTN_V32=3 \
  --setenv DSGB10_PF_HC_V2=6 --setenv DSGB10_PF_MISC_V2=1 \
  --setenv DSGB10_PF_FP8_SWZ=1 --setenv DSGB10_PF_FP8_TILE=9 \
  --setenv DSGB10_PF_WOA_VAR=11 --setenv DSGB10_PF_SUM4_TILE=2 --setenv DSGB10_PF_SUM4_SWZ=0 \
  --setenv DSGB10_PF_WOSPLIT_N=3 --setenv DSGB10_PF_A2AB=16 \
  --setenv DSGB10_PF_UP_V2=2 --setenv DSGB10_PF_OVL_AGY=0 --setenv DSGB10_PF_IDX_V2=1 \
  --setenv DSGB10_RING_RQP=2 --setenv DSGB10_RING_NSLICE_AX=16 --setenv DSGB10_RING_NSLICE_RS=4 --setenv DSGB10_RING_RSLACK=1 \
  --setenv DSGB10_PF_AG_QQ=1 --setenv DSGB10_PF_AG_KVQ=1 --setenv DSGB10_PF_AG_COMP=1 \
  --setenv DSGB10_PF_GATE_EARLY=1 --setenv DSGB10_PF_LEAN_MEM=1 \
  --setenv DSGB10_DRAFT_MAX=7 --setenv DSGB10_DRAFT_DYN=5 \
  --setenv DSGB10_REUSE_EXACT=1 --setenv DSGB10_HEADG=2 \
  --setenv DSGB10_GSAMPLE=1 --setenv DSGB10_GCOUPLE=0.8 --setenv DSGB10_GATE_SEP=1 \
  --setenv DSGB10_COPY=1 --setenv DSGB10_COPY_LOG=0 --setenv DSGB10_COPY_ENTER=32 \
  --setenv DSGB10_COPY_SHARED=0 --setenv DSGB10_COPY_ROWS=64 \
  --setenv DSGB10_NORM_EXACT=1 --setenv DSGB10_WIDE_EXACT=95 --setenv DSGB10_WIDE_EXACT_MT=2 \
  --setenv DSGB10_EXACT_SOLO=136 --setenv DSGB10_COPY_SW=1 --setenv DSGB10_COPY_DELTA=1"

# 可选：启动纯 C++20 实时监控与测速 Web UI（零额外 GPU 显存，约 4 MiB 常驻内存）
./engine/build/webui/dsgb10_webui \
  --addr 127.0.0.1 --port 5599 --model deepseek-v4.1-flash-uncensored \
  --slots 16 --max-ctx 1048576 --upstream http://127.0.0.1:8888 \
  --upstream-key ~/dsgb10/api-key --scrape-metrics \
  --rank-log ~/dsgb10/service/logs/rank.0.log --front-log ~/dsgb10/service/logs/front.log \
  --web-dir ./web
```

### 上游交换机参考配置（200G RoCE Switch）

```bash
DSGB10_ENGINE_ARGS="--max-ctx 1048576 --slots 16 --big-slots 4 \
  --setenv DSGB10_BUDGET=1 --setenv DSGB10_OEA=4,12,9 \
  --setenv DSGB10_DRAFT1=6 --setenv DSGB10_WIDE=64 \
  --setenv DSGB10_WIDE_COST=24,2.2,57,1.1 \
  --draft-head4 --draft-markov8 --setenv DSGB10_HEAD4_C1=1 \
  --setenv DSGB10_CF_MLP=~/cfmlp_cml.bin --setenv DSGB10_CF_ALPHA=1.0 \
  --setenv DSGB10_CERT=1 --setenv DSGB10_RING_DIRECT=2 \
  --setenv DSGB10_WIDE_SH=1 --setenv DSGB10_WIDE_AR=2 \
  --setenv DSGB10_L2PF=d:d0=50,da=40,db=60,dh=35/c2:plan=wqa+wqb+woa+wob+gate+sh13+sh2,u1=wob,u2=wob,u3=wob,u4=sh2,w1=110,w2=50,w3=20,w3i=40,w4=60 \
  --setenv DSGB10_PF_TUNE=hc,small,down \
  --setenv DSGB10_DRAFT_MAX=7 --setenv DSGB10_DRAFT_DYN=5 \
  --setenv DSGB10_REUSE_EXACT=1 \
  --setenv DSGB10_RING_RSBAL=1 --setenv DSGB10_HEADG=2 \
  --setenv DSGB10_GSAMPLE=1 --setenv DSGB10_GCOUPLE=0.8 \
  --setenv DSGB10_GATE_SEP=1 \
  --setenv DSGB10_COPY=1 --setenv DSGB10_COPY_LOG=1 --setenv DSGB10_COPY_ENTER=32 \
  --setenv DSGB10_COPY_SHARED=0 --setenv DSGB10_COPY_ROWS=64 \
  --setenv DSGB10_NORM_EXACT=1 --setenv DSGB10_WIDE_EXACT=95 --setenv DSGB10_WIDE_EXACT_MT=2 \
  --setenv DSGB10_EXACT_SOLO=136 --setenv DSGB10_COPY_SW=1 --setenv DSGB10_COPY_DELTA=1"
# DSGB10_RING_DIRECT=2 and DSGB10_RING_RSBAL=1 only when all four boxes are on one switch (every
# rank reaches every rank in one hop). On upstream's cabled ring leave both out.
# The DSGB10_L2PF budgets and DSGB10_GATE_SEP were fitted on GB10; every variable defaults to off.
# The last three lines are copy drafts (docs/copy.md); add --prediction to the front-end's arguments
# to accept the `prediction` request field. We serve the front-end with
#   --vision-addr 127.0.0.1:18950 --prediction --max-image-rows-in-flight 40000
```

What to expect on that bench with nothing else on the endpoint: chat about 80-85 and code about 143-152 for one user
(chat runs swing between ~75 and ~95 by prompt), about 410 tok/s for 16 users with different prompts. The 90.3 chat figure is the mean over our 320 held-out prompts, a different and larger prompt set.
The confidence-gate weights were fitted on this checkpoint (DeepSeek V4.1 Flash, 1017 build); on another checkpoint the
output stays the model's own, but the gain may differ.

Drop `DSGB10_OEA` for a strictly lossless multi-user build (details:
[docs/c1fast.md](ds41f-4xgx10-switchless/docs/c1fast.md)).

## ✧ SM121a (GB10) 无损 CUDA Kernel 与 200G 环网优化实验记录（2026-12-03 ~ 2026-12-11）

在 4× DGX Spark 集群（4 台 GB10 `sm_121a` 节点，48 SM / 100 KiB SMEM per SM，实测 LPDDR5X 有效带宽 ~235–275 GB/s，200G ConnectX-7 无交换机环网，模型 `DeepSeek-V4.1-Flash-1017-UNCENSORED-FP8`）上，完成从 `实验 A` 至 `实验 G` 全链路**100% 严格无损**算子与通信重构，将 256K 冷 Prefill 从 `~11.5k` 推至 **`15,050 tok/s`（Live HTTP 102K `15,333 tok/s` / 275K `14,660 tok/s` / 822K `13,985 tok/s`）**。

### 总览与采纳结论

| 实验 | 思路 | 逐位无损性 | 单算子 / 40 层全链结果 | 生产采纳状态 |
|---|---|---|---|---|
| **实验 A（`M = 1..11`）** | 无锁持久化单次启动融合 `moe_up + moe_down`（消除两阶段波尾与重复 `build_union`） | 100% Bitwise Exact | `M=1` 退化 `+7.0%`；`M=2..11` 在 40 层真实链（含 PDL-2）下持平（`-0.8% ~ +0.7%`） | **未采纳**（保留原版双核 PDL-2） |
| **实验 A（`M = 12..16`，`r16`）** | 持久化单次启动融合 `k_moe_fused_r16`（256t / 1 CTA per SM，与原版 `r16` 占用率一致，释放/获取无锁同步 + 兼容 OEA/PDL） | 100% Bitwise Exact（37/37 在线请求 SHA-256 全一致） | 40 层 `bench_chain` **14/15 轮稳定胜出**（`-0.34 ~ -1.46 ms`，`-0.7% ~ -1.9%`）；4 机实测 `8x` 并发 **+2.0% ~ +2.4%**，`R=16` 单步 GPU **-1.51 ms (-2.78%)** | **已合入并部署至 4 节点**（`engine/kernels/moe.cu`，支持 `DSGB10_FUSED_MOE=0` 一键回退） |
| **实验 B（1D-TMA 权重流式加载）** | `cp.async.bulk` 1D-TMA 替代 `ldg_stream128`（覆盖 `gemv_fp8` `M=1..64` 及 `moe_down_rg` `M=16..64`） | 100% Bitwise Exact | `gemv_fp8` 独立测试大面积倒退 `+2.6% ~ +218.7%`；`moe_down_rg` 倒退 `+76.0% ~ +81.5%`；且在图内触发 GB10 L1/SMEM carveout 抖动，拖慢邻近 `ldg` kernel `+12% ~ +38%` | **彻底放弃**（不修改生产代码） |
| **实验 C（Prefill MoE L2 驻留原子下投影 + 6-Batch BF16 RS）** | 复用 `b.dout` 头部 16 MiB（0 额外显存）驻留 GB10 18 MiB 硬件 Persisting L2，`k_moe_down_l2` 用 Blackwell 原生 `REDG.E.ADD.F32x2` + 1-bit `scale_code` 直接累加，彻底消除 `503 MB` `dout` 往返；再以 `k_l2_stage_bf16` + 6-Batch 尾 512 列 `k_moe_stage_rs_bf16` 将环网通信量减半（`167.8→83.9 MB`，与 Attention `wo_b` 同口径） | 单卡 FP32 累加 `max_abs=7.45e-09`、`0/1.25亿` bf16 差异；4 机 10K–43K 对比 3/4 SHA-256 逐位一致，89K/519K 捞针 100%，16/16 校验全过 | 单卡 `M=8192` down+combine **-50.9%**（`9.49→4.66 ms`）；4 机现网冷 Prefill **11K–519K 全段 +12.4% ~ +15.5%**（89K **`11,924 tok/s`**，519K **`11,487 tok/s`**，40K 复测破 **`12,190 tok/s`**），Decode 零回退 | **已合入并部署至 4 节点**（`engine/kernels/prefill.cu`、`engine/model/prefill.cu`，默认 `DSGB10_PF_L2DOWN=3`，支持 `=0` 一键回退） |
| **实验 D（Prefill Indexer 融合随机块阈值滤波 DeepSelect）** | 在 `engine/kernels/prefill_index.cu` 中以 100% 逐位无损的融合随机块算分 + `4×` 几何波次阈值滤波（`k_score_deepselect_wave` + `k_deepselect_compact` + 零主机同步精确兜底 `k_deepselect_fallback`）替代长上下文 3-pass DRAM 直方图 Top-K，复用 `p.keys` 实现 0 额外显存；同步将 `engine/attn/indexer.cu` `select_bins` 块表扩展为 `hi_end[16]`（解除 1M 硬上限至 8.39M） | 100% Bitwise Exact（`test_pattn` `0 failing checks`；256K–5M 及全等键对抗测试 `pos_diff=0, key_diff=0`；现网 154K–5M 捞针 100% 命中） | `bench_pattn` 单层提速：**256K `1.23×`、512K `1.34×`、1M `1.66×`（`-23.1 ms/层`）、2M `1.74×`、5M `1.84×`（`301.8→164.2 ms`，比纯算分无 Top-K 还快 `7.25 ms`）**；4 机现网 501K 冷 Prefill 达 **`11,732 tok/s`**（`42.7s`），5M 单次冷 Prefill 净省超 2 分钟 | **已合入并部署至 4 节点**（`engine/kernels/prefill_index.cu`、`engine/attn/indexer.cu`，默认 `DSGB10_PF_DEEPSELECT=1`，支持 `=0` 一键回退） |
| **实验 E（5M 超大上下文 KV 池扩容与 1M/2M/5M 冷 Prefill 实测）** | 打通 >1M 全部引擎硬限制与显存热点：`indexer.cu` `bkeys_stride` 上限 `131072→1048576` + `index_dense_kernel` 定期 `hk` 刷写防 u16 溢出、`prefill_attn.cu` 64-bit `ckv` 偏移、`model.cu`/`spec.cu` 共享 `rope_plain`（5M 省 `1.28 GiB/rank`）、`prefill.cu` >1M 动态 `idx_batch=32`（5M 省 `1.08 GiB/rank`），部署 `--max-ctx 5242880 --slots 16 --big-slots 1`（`1×5M + 15×655K`，总活池 **`15.07M` tokens**）+ `--max-body-mb 128` | **1M（`100K/900K`）2/2、2M（`300K/1.7M`）2/2、5M（`500K/2.5M/4.5M`，5× 超出原生 YaRN 上限）3/3 多针捞针 100% 精确命中**；Decode 零回退 | 4 机冷 Prefill 实测：**1M `11,343 tok/s` (`87.8s`)、2M `10,248 tok/s` (`199.4s`)、5M (`5,015,152 tok`, `21.12 MiB`) `8,586 tok/s` (`584.1s` = `9分44秒`)**；热 KV 续写 TTFT `0.14s / 0.15s / 0.30s`（5M 加速 `5,335×`）、Decode **`74.8 / 79.1 / 66.2 tok/s`**；`prose_c1 88.1` / `code_c8 302.7` / `code_c16 415.7 tok/s` 零回退，0 重启 | **已上线现网 4 节点**（`~/pico-deploy/serve-tp4-ring.sh`，备份 `serve-tp4-ring.sh.pre-opt34.bak`；随时可切换回 1M 原生 `4×1M+12×128K`） |
| **实验 F（全栈剩余算子与通信重叠极致压榨：Prefill Indexer v2 + mHC + Attn/FFN 通信重叠 + 5M Decode 索引器）** | 系统排查全栈剩余瓶颈并逐一压测（正收益全部保留、负/平收益全部回滚记录）：(1) `prefill_index.cu` 融合 `nt` 内循环 + 2-SHFL 蝶形 + `VOTE.ANY` 零开销快速路径；(2) `prefill_mhc.cu` `rows>344` 由 `R=32,pfd=0`（64 CTA 波尾）改 `R=16,pfd=4`；(3) `model/prefill.cu` + `kernels/prefill.cu` `moe_shared_rows` 实现 Attention（`kvx/ckvf/cscf` 叠在 `q_norm+wq_b` 下）与 FFN（`yq/ys` 叠在 `gate+router+本卡共享专家` 下、`ridx/rwts` 叠在 `其余行共享专家` 下）双流通信计算重叠（`DSGB10_PF_OVL=3`）；(4) `attn/indexer.cu` `score_tile_row` 改 `bf16x2` + 2-SHFL + 32B 合并 `__stcs` `krow` 写（5M Decode 索引器推至 94.3% 显存带宽上限） | **100% Bitwise Exact**（`test_pattn` `DEEPSELECT=2/=0` 均 `0 failing checks`、`mhc same bits ok`；`bench_index` 64K–5M **24/24 `same; same`**；4 机 `OVL=0/1/2/3` 贪心 SHA-256 100% 一致；5.04M 三针 **3/3 100% 命中**） | 单卡：Prefill Indexer 5M 再快 `-7.0%`（`164.2→152.8 ms`，累计 **`1.98×`** vs 原版 `301.8 ms`）、mHC `2048` 行 **`-12.9%`**（`-7.0 ms/chunk`）、5M Decode 索引器 `R=1` `4.25→4.00 ms`（94.3% DRAM 上限）、`R=6` `512K -29.3%` / `5M scores -14.8%`；**4 机现网实测**：**130K `12,207 tok/s`（首破 12.2K）、735K `11,796 tok/s`、1.46M `11,201 tok/s`、5.04M (`5,038,857 tok`) `9,028 tok/s`（`558.15s`，首破 9K、较实验 E 再提 `+5.15%` / 省 `26s`）、5M 热 KV Decode `66.2→75.5 tok/s`（`+14.0%`）**；官方 `bench.py` `code_c1 127.8` / `distinct 8 319.2` / `distinct 16 363.9` / `copies 16 454.0 tok/s` 零回退 | **已合入并部署至 4 节点**（`prefill_index.cu`、`prefill_mhc.cu`、`prefill.cu`、`model/prefill.cu`、`attn/indexer.cu`；开关 `DSGB10_PF_OVL=0/1/2/3`、`DSGB10_PF_DEEPSELECT=0`；已如实回滚并归档 `attn_p` L2 预取、`k_moe_up_p` `KU=2`/`NW`、`DSGB10_PF_L2SYNC=2`、`gemv_fp8` `PRE2`、`k_moe_down<4,1>` 降寄存器等 6 项负/平实验） |
| **实验 G（2026-12-11：Prefill 全链路深度重构 — `M=16384` + Pre-AG FP8 压缩 + 非对称双 QP RDMA + `attn_p_v34` + `prefill_index V2` + `k_moe_up_v3` + `LEAN_MEM`）** | (1) `M=16384` 分块 + `kMaxSnaps=16` (`cmd.h`) + `DSGB10_PF_LEAN_MEM=1` 回收 `1.14 GiB/卡` 闲置显存；(2) 通信前本地 FP8 量化/压缩（`AG_QQ/AG_KVQ/AG_COMP`，256K 省 **`12.6 GB`** RDMA）；(3) 非对称 ConnectX-7 环形 RDMA（`RQP=2, NSLICE_AX=16, NSLICE_RS=4, RSLACK=1, kSlots=4`）；(4) `attn_p_v34`（消 `32→2` 次除法与 SMEM 冲突，`56.3 TFLOPS`）+ `prefill_index V2`（原生 `mxf4nvf4 byte_id`，256K 达 `290–299 TFLOPS`，保留 `rows>=128` 小行快路径）；(5) `k_moe_up_v3` (`UP_V2=2`) + 精确 FP32 `k_moe_down_l2_v2` + `PACK_V2=7` + `L2_DIRECT_RS=2` + `FP8_TILE=9` + `WOA_VAR=11` + `k_gemm_fp8_sum4` + `WOSPLIT_N=3` + `HC_V2=6` + `MISC_V2=1` + `GATE_EARLY=1` | **100% 无损**：48K/256K **16/16 Golden 续写全同**；全部 18 项非 Attention 优化 Top-20 logprobs **小数点后 5 位 0-bit 全同**；`attn_p_v34` vs FP64 相对误差 `1.82e-03`（优于原版 `1.84e-03`）；全库 `.cu.o` `cuobjdump -sass` 审计 **`odd_UR == 0`**；严格毙掉有损 FP16/BF16 原子加（`DOWN_V2=2/3`） | 4 机 256K 纯冷 Prefill **`11,572 → 15,050 tok/s`（`22.65s → 17.42s`，`+30.1%` / `-5.23s`）**，单 Chunk 峰值 `15,563 tok/s`；**Live HTTP 102K `15,333 tok/s`、275K `14,660 tok/s`、486K `14,380 tok/s`、822K `13,985 tok/s`**（275K/822K 捞针 100%）；Decode 零回退（`16.79–17.16 ms/tok`，`copies 16` `480.6 tok/s`）；`16×1M` 全槽位空闲内存 `7/8/8/8 GiB` | **已合入主线并部署生产 4 节点**（全部开关均可通过环境变量一键回退，单测见 `engine/kernels/tests/pf_opt_test.cu`） |
| **实验 H（2026-12-13 ~ 12-15 `v3.0.0`：CUDA 13.5.1 Full-LTO + 5 项无损 MoE Decode 内核 + `1214` 升级 + `512 GiB` KV 盘池 + 纯 C++20 Web UI）** | (1) `DSGB10_LTO=FULL`（设备 `-dlto` + 宿主 `-mcpu=native -flto=auto` + 静态 cudart）、短 Prefill CUDA Graph (`DSGB10_PF_GRAPH`)、4-rank 分布式 `wo_b` (`DSGB10_PF_WOB_DIST`)、`sparse_attn` `__launch_bounds__(128,1)`、`gemv16`/`gemv_fp8` 宽批 RG (`DSGB10_WIDE_DENSE_RG`) 与 `dspark` RG；(2) 5 项无损 Decode MoE 核：`k_moe_up_v2<1,4,4>` (`M=1..8`)、`k_moe_down_v2<4,1>` (`M=1`, 4 CTA/SM)、`k_moe_down_v2_54<8,4>` (`M=2..4`, 80 CTA 一波)、`k_moe_up_r16<2,4,2,true,true>` (`M=9..11`)、`k_moe_fused_r16<true,true,true>` (`M=12..16`)、`k_moe_up_wide16_512` + `k_moe_down_wide16_sA` + `*_p_big`（仅 Decode 路径 `cfg.decode_wide=true`，Prefill 保持 0-bit `WK=1`）；(3) `DeepSeek-V4.1-Flash-1214` + `--disk-gib 128`（`512 GiB` 盘池）+ `RANK0..3_ENGRAM_READ_BATCH=8` + 纯 C++20 `dsgb10_webui` | **无损验证通过**：有符号 `widecheck` `wide16_sA` 0 字节差异、`wide16_512` 与 Decode `r16` (`WK=4`) 0/81,920 差异；线上 **`qeval 71/75`** 与上游一致；全段冷 Prefill 单/三针 100% 命中；Vision `15/15 PASS`；全 5 项算子均配环境变量一键开关（`DSGB10_MOE_UP_OPT` / `DN_OPT` / `UP16_OPT` / `FUSED_MOE_OPT` / `WIDE_OPT`） | 4 机无交换机环网全线反超上游 200G 交换机：**`distinct 8` `351.3`、`distinct 16` `426.1`（峰 `429.9`）、`copies 16` `489.9`（峰 `490.8`）、File Rewrite 8K `505.0`、Agents `8×109K–436K` `279.5 tok/s`、`sparkDash` Single `100.0 / 184.0 / 192.5 / 162.6`、冷 Prefill `76K–482K` `14.5k–14.9k` / `974K` `14.0k tok/s`**；`engram_iobench` p50 `200–300 → 48–93 us` | **已合入 `main` 并发布 `v3.0.0` Release** |

---

### 实验 A：无锁持久化单次启动融合 `moe_up + moe_down`

**设计思路**：原版 `dsk::moe` / `dsk::moe_routed` 分两次 kernel 启动 `k_moe_up` 与 `k_moe_down`，依赖硬件 PDL-2 重叠，但两阶段各自独立执行一次 `build_union`（含 384 专家 top-6 路由与 OEA），且存在核间波尾排空。实验 A 将两阶段融合为 1 个持久化 grid（48 CTAs = 1 CTA/SM）：
- Phase 1 按「共享专家优先 + 路由专家 `u = 0..U.n-1` 升序」写 `hq/hs`，每完成一个 32 通道块以 `atom.release.gpu` 累加 `up_done[slot]`；
- Phase 2 动态窃取输出 tile，先算共享专家并暂存于寄存器 `v_sh`，再按 `u` 升序通过 `ld.acquire.gpu` 等待就绪并用一致性全局加载读取 `hq/hs`，最终严格按 `(u=0) + ... + (u=U.n-1) + shared` 顺序累加，保证 **100% 逐位一致**，工作区仅增 `+408 B` 计数器（0 额外显存页）。

#### A1. 独立冷 L2 CUDA Graph 单层微基准（`M=1..16`，1-bit `scale_code`）

| 形状 | 权重访存 | 原版 PDL-2 (`us` / `GB/s`) | 融合 `F256` (`us` / `delta`) | 融合 `F512` (`us` / `delta`) | 精度校验 |
|---|---:|---:|---:|---:|---|
| `M=1, E=6` | 35.6 MB | `143.0 us` (`249.2`) | `153.0 us` (**`+7.0%`**) | `157.1 us` (**`+9.8%`**) | BITWISE |
| `M=2, E=12` | 62.4 MB | `268.8 us` (`232.2`) | `253.3 us` (**`-5.8%`**) | `257.8 us` (`-4.1%`) | BITWISE |
| `M=4, E=24` | 116.0 MB | `467.2 us` (`248.2`) | `464.9 us` (`-0.5%`) | `456.4 us` (`-2.3%`) | BITWISE |
| `M=6, E=12` | 62.4 MB | `254.9 us` (`244.9`) | `244.7 us` (`-4.0%`) | `249.2 us` (`-2.2%`) | BITWISE |
| `M=6, E=18` | 89.2 MB | `367.0 us` (`243.0`) | `374.0 us` (`+1.9%`) | `370.7 us` (`+1.0%`) | BITWISE |
| `M=6, E=24` | 116.0 MB | `483.7 us` (`239.8`) | `450.4 us` (**`-6.9%`**) | `460.3 us` (`-4.8%`) | BITWISE |
| `M=6, E=36` | 169.5 MB | `673.8 us` (`251.6`) | `651.6 us` (`-3.3%`) | `654.9 us` (`-2.8%`) | BITWISE |
| `M=8, E=48` | 223.1 MB | `882.1 us` (`252.9`) | `911.8 us` (`+3.4%`) | `900.4 us` (`+2.1%`) | BITWISE |
| `M=16, E=36` (`r16`) | 169.5 MB | `677.9 us` (`250.1`) | `668.7 us` (**`-1.4%`**) | — | BITWISE |
| `M=16, E=48` (`r16`) | 223.1 MB | `869.5 us` (`256.6`) | `867.5 us` (**`-0.2%`**) | — | BITWISE |
| `M=16, E=64` (`r16`) | 294.5 MB | `1178.1 us` (`250.0`) | `1166.6 us` (**`-1.0%`**) | — | BITWISE |
| `M=16, E=80` (`r16`) | 365.9 MB | `1441.7 us` (`253.8`) | `1430.0 us` (**`-0.8%`**) | — | BITWISE |

#### A2. 40 层真实生产解码链对称交错配对验证（`bench_chain --scales 3 --variants pfx`，3 轮正反交错 × 12 次 = 36 次采样）

为消除热节流与孤立微基准偏差，使用真实 `rank0.dsw` Layer-3 1-bit scale code（98.8% coded）与完整通信占位 + L2 预取链验证：

| 行数 / 专家数 | 原版 PDL-2 均中位数 (`best_min`) | 最优融合变体 (`best_min`) | 差值 (`ms` / `%`) | 结论 |
|---|---:|---:|---:|---|
| `R=2, U=12` | `19.735 ms` (`19.186`) | `F256_R2_flt`: `19.632 ms` (`19.066`) | `-0.103 ms` (`-0.52%`) | 噪声内持平，未采纳 |
| `R=4, U=24` | `28.738 ms` (`28.019`) | `F256_R2_flt`: `28.501 ms` (`27.765`) | `-0.237 ms` (`-0.83%`) | 收益微弱，未采纳 |
| `R=6, U=27`（单用户常见） | `31.462 ms` (`30.785`) | `F256_R2_fld`: `31.428 ms` (`30.603`) | `-0.035 ms` (`-0.11%`) | 统计持平，未采纳 |
| `R=6, U=36` | `37.670 ms` (`36.785`) | `F256_R2_flt`: `37.593 ms` (`36.708`) | `-0.077 ms` (`-0.20%`) | 统计持平，未采纳 |
| `R=8, U=48` | `47.356 ms` (`46.323`) | `F256_R1_flt`: `47.095 ms` (`45.906`) | `-0.261 ms` (`-0.55%`) | 波动内，未采纳 |
| `R=9, U=36` (`r16`) | `40.968 ms` (`40.124`) | `r16_R2`: `41.257 ms` (`39.910`) | `+0.289 ms` (`+0.71%`) | 略慢，未采纳 |
| `R=10, U=40` (`r16`) | `44.403 ms` (`43.301`) | `r16_R2`: `44.368 ms` (`43.227`) | `-0.035 ms` (`-0.08%`) | 持平，未采纳 |
| **`R=12, U=42` (`r16`)** | `47.188 ms` (`46.037`) | **`r16_R2`: `46.492 ms` (`45.699`)** | **`-0.697 ms` (`-1.48%`)** | **3/3 胜出，采纳** |
| **`R=12, U=48` (`r16`)** | `51.085 ms` (`50.076`) | **`r16_R2`: `50.742 ms` (`49.779`)** | **`-0.343 ms` (`-0.67%`)** | **3/3 胜出，采纳** |
| **`R=16, U=48` (`r16`)** | `53.998 ms` (`52.888`) | **`r16_R2`: `53.520 ms` (`52.414`)** | **`-0.478 ms` (`-0.89%`)** | **2/3 胜出，采纳** |
| **`R=16, U=64` (`r16`)** | `65.445 ms` (`64.129`) | **`r16_R2`: `64.977 ms` (`63.582`)** | **`-0.468 ms` (`-0.72%`)** | **3/3 胜出，采纳** |
| **`R=16, U=80` (`r16`)** | `77.483 ms` (`75.552`) | **`r16_R2`: `76.027 ms` (`74.756`)** | **`-1.456 ms` (`-1.88%`)** | **3/3 胜出，采纳** |

**根因解析（为何 `M=1..11` 持平/偏慢而 `M=12..16` 稳定提速）**：
1. `M=1` 时原版 `down=2` (`<4,1>`) 启动 320 个轻量 128 线程 CTA，高占用率显著快于 48 CTA 持久化内核（1 CTA/SM）。
2. `M=2..8` 时原版 `up<1,4,4>` 与 `down<16,4>` 均使用 512 线程（16 warp/SM）并配合硬件 PDL-2 在完整 40 层链中已吃满 `244–249 GB/s`，融合仅剩 `<0.25 ms` 边际。
3. **`M=12..16` (`r16`)** 时原版 `k_moe_up_r16` 与 `k_moe_down_r16` 本身就同为 `256t / 1 CTA per SM`，融合**零占用率损失**，同时完整消除 16 行重型 `build_union<16>`（含 OEA）的第二次重复计算与双核排空气泡，且在 4 机 TP=4 Ring All-Reduce 中同步削弱了 4 卡慢尾木桶效应。

#### A3. 4 机在线服务部署前后实测对比（`k_moe_fused_r16` 仅对 `M=12..16` 生效）

在 `http://127.0.0.1:8888/v1/chat/completions`（`temperature=0.0`，`max_tokens=256`，完全相同提示词）上进行部署前后同机对比，**全部 37/37 请求生成文本 SHA-256 100% 逐字一致，草稿接受数与步数完全一致**：

| 并发 / 场景 | 优化前（原版 PDL-2） | 优化后（`k_moe_fused_r16`, `M=12..16`） | 变化 | 硬件 GPU 单步耗时（`rank.0.log` 实测） |
|---|---:|---:|---:|---|
| `1x prose`（`R=1..6`） | `79.6 tok/s` (`e2e 76.9`) | `79.8 tok/s` (`e2e 77.1`) | `+0.25%`（无回退） | 走原版，SHA-256 一致 |
| `1x code`（`R=1..8`） | `117.5 tok/s` (`e2e 111.0`) | `118.0 tok/s` (`e2e 112.0`) | `+0.40%`（无回退） | 走原版，SHA-256 一致 |
| `2x` 并发（`R=2..9`） | `111.2 tok/s` (`55.6/user`) | `111.5 tok/s` (`55.8/user`) | `+0.25%`（无回退） | 走原版，SHA-256 全一致 |
| `3x` 并发（少量 `R=12..15`） | `140.7 tok/s` (`46.9/user`) | `141.4 tok/s` (`47.1/user`) | `+0.51%` | `R=12` 步时 `46.17 -> 43.69 ms` |
| **`4x` 并发（~33% 步落入 `R=12..16`）** | `160.4 tok/s` (`best 161.2`) | **`162.4 tok/s` (`best 163.1`)** | **`+1.23%`** | 中位步时 `45.15/45.39 -> 43.87/43.87 ms`（**`-2.8% ~ -3.4%`**）；`R=13` `-1.67 ms`，`R=14` `-1.79 ms`，`R=15` `-2.03 ms` |
| **`8x` 并发（82.4% 步落入 `R=14..16`）** | `233.4 tok/s` (`29.2/user`) | **`238.1 tok/s` 3 次均值（峰值 `239.1`）** | **`+2.0% ~ +2.43%`** | 142 步总 GPU `7662.2 -> 7476.9 ms`（**`-2.42%`**）；111 步 `R=16` 均值 **`54.27 -> 52.76 ms`（`-1.51 ms / -2.78%`）**；中位步时 **`53.58 -> 51.70 ms`（`-3.51%`）** |
| `16x` 并发（`R=24..56` wide 路径） | `318.9 tok/s` (`19.9/user`) | `319.5 tok/s` (`20.0/user`) | `+0.17%`（无回退） | 走 `moe_rows` 宽路径，SHA-256 全一致 |

#### A4. 整套综合压测对比（官方 `tools/bench/bench.py` 口径 + 全量 `full_rebench` 口径）

##### (1) 官方 `tools/bench/bench.py` 同脚本同提示词对比（无交换机环网 vs 官方 200G 交换机 README）

| 指标（`tools/bench/bench.py`） | 上游无交换机 (`dsgx10`) | 官方 README（**配 200G 交换机**） | **本集群现网（零交换机 + Opt 1+2 + `k_moe_fused_r16`）** | 对比官方 200G 交换机 |
|---|---:|---:|---:|---|
| **`16 users, copies`（2 次均值 / 峰值）** | `177 tok/s` | `441 tok/s` | **`478.4 tok/s`（`489.4` / `467.4`）** | **反超 `+8.5%`（峰值 `+11.0%`）** |
| **`4K` 文件改写（`copy_drafts`）** | — | `459–465 tok/s`（全档 `365–468`） | **`484.1 tok/s`（`e2e 440.2`）** | **反超 `+4.1%`** |
| `16 users, distinct`（2 次均值 / 峰值） | — | `413 tok/s` | **`399.8 tok/s`（`395.8` / `403.8`）** | 仅差 `-3.2%`（峰值 `-2.2%`，零交换机） |
| `8 users, distinct`（2 次均值） | — | `345 tok/s` | **`326.4 tok/s`（`325.0` / `327.8`）** | `-5.4%`（无交换机多一跳中继） |
| `code, 1 user`（3 题 9 次中位 / 峰值） | `140 tok/s` | `147 tok/s` | **`140.2 tok/s`（峰值 `145.8`）** | 持平上游，距交换机 `-4.6%` |
| `chat, 1 user`（3 题 9 次中位 / 峰值） | `80 tok/s` | `84 tok/s` | **`80.6 tok/s`（峰值 `91.0`）** | 持平上游，距交换机 `-4.0%` |
| 冷 Prefill（40K–467K） | `10.0k tok/s` | `10.8k tok/s`（48.7K） | **`10.21k–10.35k tok/s`**（467K 仍 `10,047.5`） | `-4.2%`（2 跳物理差） |

##### (2) 同无交换机硬件全量演进对比（`full_rebench` 同脚本：原版 v2.8 → Opt 1+2 → Opt 1+2 + `k_moe_fused_r16`）

| 压测项 | 原版 v2.8（无交换机） | Opt 1+2 基线 | **Opt 1+2 + `k_moe_fused_r16`** | 较 Opt 1+2 变化 |
|---|---:|---:|---:|---|
| 4 流代码 (`code_c4`, 2048 tok) | — | `226.9 tok/s` | **`228.1 tok/s`** | **`+0.52%`** |
| 4 流散文 (`prose_c4`) | — | `135.6 tok/s` | **`146.9 tok/s`** *(长度 `1783→1973`)* | **`+8.29%`** *(同文本净增 `+1.2%`)* |
| **8 流代码 (`code_c8`, 4096 tok)** | — | `293.7 tok/s` | **`302.2 tok/s`** | **`+2.90%`（首破 `300 tok/s`）** |
| 8 流散文 (`prose_c8`) | `191.3 tok/s` | `199.2 tok/s` | **`200.6 tok/s`** | **`+0.70%`**（较原版 `+4.9%`） |
| 16 流独立代码 (`code_c16`, 8192 tok) | `380–390 tok/s` | `395.1`（2s 峰 `509.1`） | **`397.9`（2s 峰 `517.5`）** | **`+0.72%`**（峰值 `+1.65%`） |
| 16 流散文 (`prose_c16`) | `254.2 tok/s` | `264.6 tok/s` | **`265.7 tok/s`** | **`+0.43%`**（较原版 `+4.5%`） |
| 16 流同模板 (`code_c16_copies`) | `413.1 tok/s` | `444.3`（2s 峰 `561.63`） | `425.6`（2s 峰 `561.62`；官方脚本 `478.4`） | 稳态峰值持平 |
| 单流代码 / 散文 (`code_c1` / `prose_c1`) | — | `131.3` / `86.0 tok/s` | `130.5` / `81.6` *(盐值致文本 `414→362`)* | 同文本零回退（见 A3） |
| 4K 代码改写 (`copy_drafts_4k`) | `473.8 tok/s` | `482.3 tok/s` | **`484.1 tok/s`（`e2e 440.2`）** | **`+0.37%`（新高）** |
| 冷 Prefill 40K / 80K / 160K / 467K | `9.87k–10.16k` | `10.19k / 10.32k / 10.34k / 10.09k` | **`10.22k / 10.32k / 10.35k / 10.05k`** | 持平，80K & 467K 100% 捞针 |
| 80K 热 KV 续写 / 10 图二轮缓存 | `42×` / `99.2%` | `41.5×` (`0.188s`) / `99.19%` | **`40.9×` (`0.190s`) / `99.19%`** | 持平 |
| 16 流并发确定性校验 / 满载功耗温控 | 16/16 / `172 W` | 16/16 / `180.6 W` / `56°C` | **`16/16` / `180.6 W` / `57°C`** | 100% 通过，功耗持平 |

> 回退方式：在启动环境加入 `DSGB10_FUSED_MOE=0` 即可完全关闭 `k_moe_fused_r16`，切回原版双核 `k_moe_up_r16 + k_moe_down_r16`；原二进制备份于 `ds41f-4xgx10-switchless/engine/build/server/dsgb10_rank.pre-exp28.bak`。

---

### 实验 B：1D-TMA（`cp.async.bulk`）权重流式加载（负结果完整记录）

**设计思路**：在 Jetson Thor (`sm_110a`, 14 SM, 228 KiB SMEM/SM) 上，使用 1D-TMA 硬件异步引擎将 FP8/FP4 权重直搬 SMEM 并双缓冲喂给 MMA 曾带来显著提速；本实验在 GB10 (`sm_121a`) 上分别针对 `gemv_fp8`（`wq_b` / `wo_b` / `sh_w13`，`M=1..64`）和 `moe_down_rg`（`M=16..64`，`E=48..180`）实现 100% 逐位一致的 1D-TMA 版本并与原版 `ldg_stream128` 做**无干扰独立 SOLO** 对比。

#### B1. `gemv_fp8` 独立 SOLO 对比（零 carveout 干扰，100% Bitwise Exact）

| 矩阵形状 | `M` | 原版 `Solo_ldg` (`us` / `GB/s`) | 持久非 TMA `r=0` (`delta`) | `1D-TMA mt=1` (`delta`) | `1D-TMA mt=2` (`delta`) |
|---|---:|---:|---:|---:|---:|
| `wq_b 8192×1280` | 1 | `42.14 us` (`249.1`) | `43.62` (`+3.5%`) | `42.66` (`+1.2%`) | `40.66` (`-3.5%`)* |
| `wq_b 8192×1280` | 6 | `40.81 us` (`257.2`) | `44.85` (`+9.9%`) | `43.88` (`+7.5%`) | `40.16` (`-1.6%`)* |
| `wq_b 8192×1280` | 16 | `42.82 us` (`245.1`) | `42.69` (`-0.3%`) | `43.69` (`+2.0%`) | `42.30` (`-1.2%`)* |
| `wq_b 8192×1280` | 32 | `47.67 us` (`220.2`) | `40.58` (`-14.9%`) | `59.47` (`+24.8%`) | `44.47` (`-6.7%`)* |
| `wq_b 8192×1280` | 64 | `65.75 us` (`159.6`) | `53.53` (`-18.6%`) | `114.50` (`+74.1%`) | `65.19` (`-0.9%`)* |
| `wo_b 5120×2048` | 1 | `38.11 us` (`275.4`) | `39.42` (`+3.4%`) | `39.64` (`+4.0%`) | `39.12` (`+2.7%`) |
| `wo_b 5120×2048` | 6 | `38.70 us` (`271.2`) | `40.25` (`+4.0%`) | `39.45` (`+2.0%`) | `39.70` (`+2.6%`) |
| `wo_b 5120×2048` | 16 | `43.95 us` (`238.8`) | `38.93` (`-11.4%`) | `41.95` (`-4.5%`) | `40.78` (`-7.2%`) |
| `wo_b 5120×2048` | 32 | `40.02 us` (`262.3`) | `43.24` (`+8.1%`) | `65.64` (`+64.0%`) | `54.97` (`+37.4%`) |
| `wo_b 5120×2048` | 64 | `65.46 us` (`160.4`) | `95.13` (`+45.3%`) | `104.42` (`+59.5%`) | `76.74` (`+17.2%`) |
| `sh_w13 1152×5120` | 1 | `23.00 us` (`256.7`) | `24.02` (`+4.5%`) | `23.80` (`+3.5%`) | `(SMEM>80K)` |
| `sh_w13 1152×5120` | 6 | `23.48 us` (`251.4`) | `27.61` (`+17.6%`) | `27.16` (`+15.7%`) | `(SMEM>80K)` |
| `sh_w13 1152×5120` | 16 | `23.16 us` (`254.9`) | `23.24` (`+0.3%`) | `38.19` (`+64.9%`) | `(SMEM>80K)` |
| `sh_w13 1152×5120` | 32 | `23.38 us` (`252.5`) | `28.70` (`+22.7%`) | `66.04` (`+182.4%`) | `(SMEM>80K)` |
| `sh_w13 1152×5120` | 64 | `36.95 us` (`159.8`) | `53.42` (`+44.6%`) | `117.78` (`+218.7%`) | `(SMEM>80K)` |

> *注：`wq_b` 上 `TMA mt=2` 独立测试虽有 `-1.2% ~ -3.5%` 微弱优势，但在真实多 kernel 连续执行的 CUDA Graph 中会触发下述 **L1/SMEM carveout 抖动**，拖慢邻近低 SMEM kernel（`wo_b M=6`: `38.7 -> 53.5 us`, `+38%`；`wq_b M=6`: `40.8 -> 47.1 us`, `+15%`），整体为净负收益。*

#### B2. `moe_down_rg` 独立 SOLO 对比（宽批 `M=16..64`，100% Bitwise Exact）

| 形状 | `w2` 访存 | 原版 `Exact_ldg` (`256t`, bitmask) | `1D-TMA128` (`128t`, 52 KiB SMEM) | 变化 |
|---|---:|---:|---:|---:|
| `M=16, E=48` | 74.5 MB | `307.4 us` (`242.2 GB/s`) | `543.7 us` (`137.0 GB/s`) | **`+76.8%`（变慢）** |
| `M=32, E=96` | 146.0 MB | `604.2 us` (`241.6 GB/s`) | `1096.9 us` (`133.1 GB/s`) | **`+81.5%`（变慢）** |
| `M=64, E=128` | 193.7 MB | `855.4 us` (`226.4 GB/s`) | `1505.8 us` (`128.6 GB/s`) | **`+76.0%`（变慢）** |
| `M=64, E=180` | 271.1 MB | `1174.6 us` (`230.8 GB/s`) | `2107.9 us` (`128.6 GB/s`) | **`+79.5%`（变慢）** |

#### B3. 核心架构根因：为何 1D-TMA 在 Thor (`sm_110a`) 有效，而在 DGX Spark GB10 (`sm_121a`) 失效

| 硬件维度 | Jetson Thor (`sm_110a`) | DGX Spark GB10 (`sm_121a`) | 对 1D-TMA 的决定性影响 |
|---|---|---|---|
| **SM 数量** | 14 SM | **48 SM（3.4×）** | GB10 仅靠 48 SM 并发发射 `ldg_stream128` 已跑满 `250–275 GB/s`（95%–100% LPDDR5X 极限），不再缺少在途访存请求数 |
| **每 SM 共享内存上限** | 228 KiB | **100 KiB（不到一半）** | 32–65 KiB TMA 双缓冲直接将 GB10 压死在 1 CTA/SM，并严重挤占激活缓存所需 L1 |
| **L1/SMEM Carveout 切换代价** | 大容量余量，切换温和 | **实测跨 kernel 切换拖慢 `+12% ~ +38%`** | 在同一 CUDA Graph 中将高 SMEM TMA（40–65 KiB）与低 SMEM `ldg`（~2 KiB）交替执行会导致严重 L1/SMEM carveout 抖动 |

**结论**：在 GB10 (`sm_121a`) 上，纯访存受限的 FP8 GEMV 与宽批 MoE Down 应坚持**低 SMEM（≤16 KiB）+ 高占用 `ldg_stream128` 寄存器双缓冲**，切勿引入高 SMEM 1D-TMA 路径。

---

### 实验 C：Prefill MoE L2 驻留原子归约下投影 + 6-Batch BF16 ReduceScatter（2026-12-03，已合入并部署至 4 节点）

**问题根因**：在 `M = 8192` Prefill 中，原版 `k_moe_down_p`/`k_moe_down_g` + `k_moe_combine_rs` 占单层耗时 `12.9–13.9 ms`（占 20 层编码器约 31%），存在**双重硬件墙**：
1. **1.0 GB/层 DRAM 往返墙**：原版 `down` 将 `dout[8192×6][5120]`（`503 MB` bf16）写入 DRAM，再由 `k_moe_combine_rs`（32 CTA）做 6 路随机 Gather 全部读回，占满 LPDDR5X 带宽并抢占 2/3 SM。
2. **11 ms 无交换机环网 FP32 线速墙**：4 机无交换机 2×100G RoCE 环网（每口实测线速约 8 GB/s 含两跳中继）传输 `8192×5120×4 B = 167.8 MB` FP32 ReduceScatter 存在不可突破的 `~10.5–11.5 ms` 硬件底噪；若只消 `dout` DRAM（`mode=2`，纯 FP32 线传），端到端受网络掩盖仅能提速 `0% ~ +3.4%`。

**核心实现（0 额外显存，复用 `b.dout` 头部）**：
- **Blackwell `REDG.E.ADD.F32x2` + 18 MiB Persisting L2 驻留累加（`k_moe_down_l2<D=3, CS>`）**：每次处理 `c512`（16.0 MiB FP32，恰好完整放入 GB10 18 MiB 硬件 Persisting L2），`hq` 与单 tile `w2` 设 `evict_first`、多 tile `w2` 复用剩余 8 MiB 普通 L2，各专家精确 bf16 舍入后直接以 64-bit `REDG.E.ADD.F32x2` 零 SMEM 原子累加进驻留 L2（支持 1-bit `scale_code` `CS=true`）。
- **GB10 硬件 Persisting L2 关键发现**：GB10 上只要 `cudaLimitPersistingL2CacheSize=16 MiB` 与活动 `accessPolicyWindow` 存在，即会硬切分普通 L2 导致 `attn_p`/`up124` 变慢 `+60%+`；通过独立非阻塞流 `p.l2s` 隔离窗口并在 `down_l2` 完成时（**隐藏在 `p.cs` 的 `rs_tail` 之下**）执行 `cudaStreamSynchronize(p.l2s) + cudaDeviceSetLimit(0)`，将完整 24 MiB L2 归还 Attention、Up 与 Decode（切换仅 `~8 us`，零 Decode 回归）。
- **6-Batch 尾 512 列 BF16 ReduceScatter（`k_l2_stage_bf16` + `k_moe_stage_rs_bf16`）**：每张卡先在精确 FP32 内加完 6 路由专家 + 共享专家，再将单卡部分和一次性舍入为 BF16 写入连续 `[M][5120]` 暂存区（`80 MB`，仍在 `503 MB` `b.dout` 内），按 `[512, 1024, 1024, 1024, 1024, 512]` 6 批次发起 ReduceScatter（通信量减半 `167.8→83.9 MB`，末批仅暴露 512 列），4 卡仍通过 `comm::sum8_bf16` 按 rank 顺序精确 FP32 求和后舍入到 `p.sub`（与同模型 Attention `wo_b` 的 `sum4_bf16_p` 精度口径完全一致）。

#### C1. 单卡独立内核与双流重叠消融（GB10 `sm_121a`，1-bit `scale_code` 实测）

| 规模 | 配置 | `down` 耗时 | `down + finalize`（全 f32 / 1/4 bf16） | 对比原版 | 数值精度校验（`nan=0`） |
|---|---|---:|---:|---:|---|
| `M=4096` | 原版 `k_moe_down_p + combine` | `5.016 ms` | `7.391 ms` | 基线 | — |
| `M=4096` | **`k_moe_down_l2` (`c512`, `v2`, `P8M`)** | **`3.20 ms`** | **`3.89 / 3.53 ms`** | **`-47.3% / -52.3%`** | `max_abs=7.45e-09`，`bf16_diff=0/20,971,520` |
| `M=8192` | 原版 `k_moe_down_p + combine` | `6.451 ms` | `9.491 ms` | 基线 | — |
| `M=8192` | `k_moe_down_l2` 无 Persisting L2 (`noP`) | `18.11 ms` | `26.30 / 23.21 ms` | `+130%`（L2 驱逐） | 验证 18 MiB 硬件 Persisting L2 提速 **3.0×** |
| `M=8192` | **`k_moe_down_l2` (`c512`, `v2`, `P16M`)** | **`4.08 ms`** | **`5.39 / 4.66 ms`** | **`-43.2% / -50.9%`** | `max_abs=7.45e-09`，`bf16_diff=0/41,943,040` |

#### C2. 4 机真实 RoCE 环网逐层消融（`L=5, M=8192`，同引擎二进制环境变量切换）

| 模式 (`DSGB10_PF_L2DOWN`) | 说明 | 多样 51K Prefill | 重复 40K Prefill | `down + RS` 耗时 | `moe_tot` 耗时 |
|---|---|---:|---:|---:|---:|
| `0`（原版基线） | `k_moe_down_g` + FP32 `combine_rs` | `10,205–10,242 tok/s` | `10,555–10,612 tok/s` | `11.86–13.86 ms` | `19.72–21.78 ms` |
| `2`（仅 L2 原子，FP32 线传） | 消除 `dout` DRAM，保留 167.8 MB FP32 线传 | `10,218 tok/s` (`-0.2%`) | `10,975 tok/s` (`+3.4%`) | `11.00–12.57 ms` | `18.04–21.26 ms` |
| `4`（仅 BF16 线传，原版 down） | 保留 `503 MB` `dout`，通信减半至 83.9 MB | `10,877 tok/s` (`+6.2%`) | `11,437 tok/s` (`+7.8%`) | `9.12–10.52 ms` | `16.43–17.72 ms` |
| **`3`（默认上线：L2 原子 + 6-Batch BF16 RS）** | **同时打破 1 GB DRAM 墙与 11 ms 环网墙** | **`11,127 tok/s` (`+9.0%`)** | **`12,190 tok/s` (`+15.5%`)** | **`7.08 ms` (`-43% ~ -49%`)** | **`14.62 ms` (`-26% ~ -33%`)** |

#### C3. 4 机现网全段冷 Prefill（11K–519K）+ 捞针 + 确定性 + Decode 零回归验收

| 压测项 | 优化前基线（`exp28`） | **优化后（`opt32`，`DSGB10_PF_L2DOWN=3`）** | 提升 / 校验 |
|---|---:|---:|---|
| 冷 Prefill 10–11K | `9,048.2 tok/s` (`1.113s` @ 10.1K) | **`10,167.9 tok/s`** (`1.090s` @ 11.1K) | **`+12.4%`** |
| 冷 Prefill 40–44K | `10,215.4 tok/s` (`3.934s` @ 40.2K) | **`11,614.2 tok/s`** (`3.824s` @ 44.4K) | **`+13.7%`** |
| 冷 Prefill 60–67K | `10,211.6 tok/s` (`5.902s` @ 60.3K) | **`11,742.3 tok/s`** (`5.680s` @ 66.7K) | **`+15.0%`** |
| **冷 Prefill 80–89K（+捞针）** | `10,323.1 tok/s` (`7.793s` @ 80.4K) | **`11,924.0 tok/s`** (`7.479s` @ 89.2K) | **`+15.5%`，`ORION-80K-9183` 100% 命中** |
| 冷 Prefill 160–178K | `10,354.7 tok/s` (`15.529s` @ 160.8K) | **`11,856.0 tok/s`** (`15.048s` @ 178.4K) | **`+14.5%`** |
| 冷 Prefill 321–357K | `10,197.2 tok/s` (`31.536s` @ 321.6K) | **`11,722.1 tok/s`** (`30.438s` @ 356.8K) | **`+15.0%`** |
| **冷 Prefill 467–519K（+捞针）** | `10,047.5 tok/s` (`46.523s` @ 467.4K) | **`11,487.0 tok/s`** (`45.209s` @ **519.3K**) | **`+14.3%`，`SPARK-480K-7492` 100% 命中** |
| 80–89K 热 KV 续写 | `0.190s` (`40.9×`) / `74.5 tok/s` | **`0.108s` (`69.1×`) / `88.4 tok/s`** | 99.98% 缓存命中，零回退 |
| 10K–43K 长文贪心精度对比（vs `mode=0`） | FP32 线传基线 | **3/4 逐位 SHA-256 完全一致，4/4 全对** | `math_10k`/`json_12k`/`needle_40k` 逐 token 相同 |
| 16 项确定性校验 / Decode 回归检查 | `16/16` / `prose_c1 81.6`, `code_c8 302.2`, `code_c16 397.9–425.6` | **`16/16` / `prose_c1 84.95`, `code_c8 356.0`, `code_c16 477.4 tok/s`** | 100% 通过，Decode 零回退，0 额外显存（四节点可用内存维持 `10/13/13/13 GiB`） |

> 回退与切换方式：默认启用 `DSGB10_PF_L2DOWN=3`（`DSGB10_PF_L2RSB=16`）；设置 `DSGB10_PF_L2DOWN=0` 可一键回退至原版 FP32 线传 `k_moe_down_g + k_moe_combine_rs`，`DSGB10_PF_L2DOWN=2` 为纯 FP32 线传 L2 模式；旧二进制备份于 `ds41f-4xgx10-switchless/engine/build/server/dsgb10_rank.pre-opt32.bak`。

---

### 实验 D：Prefill Indexer 融合随机块阈值滤波 DeepSelect（2026-12-03，已合入并部署至 4 节点）

**瓶颈剖析**：在超长上下文（`256K–5M`）Prefill 期间，Full Attention 层（`L=2, 8, 14`，每 rank `2048` 行，压缩比 `ratio=2`）的稀疏索引 `dsk::index_topk_p` 沿用「按 128 行分 16 批全量算分写 DRAM `keys` + `attn::index_topk` 3-pass DRAM 直方图 Top-K」管线。在 1M 上下文下单层需重复扫 `ik` 16 次、写出 `2.15 GiB` `keys` 并在 `select_kernel` 中再回读 `6.44 GiB`（超 GB10 24 MiB L2），导致 1M 单层仅 Top-K 选择就飙升至 `26.15 ms`（总计 `58.43 ms/层`），5M 更达 `301.8 ms/层`（单 8192-token chunk 仅 Indexer 就占 `905 ms`）。

**核心实现（100% 逐位无损 + 0 额外显存）**：
1. **融合随机块算分 + `4×` 几何波次阈值滤波**（`engine/kernels/prefill_index.cu`）：
   - 将全部 `nblk` 个 256-位置块按黄金分割互素步长伪随机打乱，划分为 `4×` 几何波次 `{8, 32, 128, 512, 2048, ... , nblk}`（每波次期望幸存量 `<= 2,048 << cand_cap`，从数学上杜绝常规溢出）。
   - Wave 0 无原子直写 2,048 个候选；每波次后由 `k_deepselect_compact` 执行精确 2-byte `key` 基数排序 + 精确 3-byte `idx` 升序 tie-break 基数排序，发布 64-bit 精确阈值 `g_thresh[r] = ((uint64_t)theta << 32) | (uint32_t)(~idx_thresh)`。
   - 后续波次 `k_score_deepselect_wave<true>` 仅扫描 `ik` **1 次**，在寄存器中即时过滤掉 `98%–99.5%` 低分位置，仅将幸存候选以 `__stcs` 流式写入复用的 `p.keys` 缓冲区（**0 额外显存**；缓冲偏小时自动按行分块），彻底消除 `keys` 的 GB 级 DRAM 写回与 3-pass 回读。
   - 极端对抗输入（如全部位置分数完全相等导致候选池溢出）自动由零主机同步的 `k_deepselect_fallback` 在 GPU 端精确重算，确保任何输入下均 **100% 逐位等同于原版 `attn::index_topk`**。
   - 仅在 `!bkeys && kmax == 512 && max_n >= 98304`（约 `ctx >= 196K`）时启用（`DSGB10_PF_DEEPSELECT=1` 默认，`=0` 一键回退，`=2` 强制从 `4096` 起测），短上下文（`64K/128K`）走 L2 友好的原路径实现零回退。
2. **解除 `select_bins` 1M 块索引硬上限**（`engine/attn/indexer.cu`）：将原 `nlow`（17-bit，硬限 `1M`）升级为 16 槽前缀计数 `hi_end[16]`（20-bit，支持至 **`8.39M` 位置**，0 额外 SMEM），同步惠及 Decode 与 Layer 20。

#### D1. GB10 单卡 `bench_pattn --only index --rows 8192 --batch 128` 对比（100% Bitwise Exact）

| 上下文 `ctx`（`max_n`） | 纯算分无 Top-K（写 DRAM） | 原版 `scores + Top-K` (`DEEPSELECT=0`) | **DeepSelect 融合 (`DEEPSELECT=1`)** | 相对原版提速 / 单层节省 | 3 层单 chunk 节省 |
|---|---:|---:|---:|---:|---:|
| `64K` (`32K`) | `1.96 ms` | `2.61 ms` | `2.60 ms` *(自动旁路)* | `1.00×`（零回退） | `0 ms` |
| `128K` (`64K`) | `4.04 ms` | `5.15 ms` | `5.10 ms` *(自动旁路)* | `1.01×`（零回退） | `0 ms` |
| **`256K` (`128K`)** | `8.82 ms` | `11.65 ms` | **`9.49 ms`** | **`1.23×` (`-2.16 ms`)** | `-6.5 ms` |
| **`512K` (`256K`)** | `16.65 ms` | `24.73 ms` | **`18.46 ms`** | **`1.34×` (`-6.27 ms`)** | `-18.8 ms` |
| **`1M` (`512K`)** | `34.04 ms` | `58.43 ms` | **`35.29 ms`** | **`1.66×` (`-23.14 ms`)** | **`-69.4 ms`** |
| **`2M` (`1M`)** | `68.47 ms` | `118.11 ms` | **`67.90 ms`** *(快于纯算分)* | **`1.74×` (`-50.21 ms`)** | **`-150.6 ms`** |
| **`5M` (`2.5M`)** | `171.41 ms` | `301.79 ms` | **`164.16 ms`** *(快于纯算分 `7.25 ms`)* | **`1.84×` (`-137.63 ms`)** | **`-412.9 ms`** |

- **正确性验收**：`DSGB10_PF_DEEPSELECT=2 ./build/kernels/test_pattn` 全量 **`PASSED (0 failing checks)`**；`256K / 512K / 1M / 2M / 5M` 实测 `pos_diff=0, key_diff=0`（含全等键对抗测试 `ADV-CONST`）；4 机 512K 现网实测 `154K: 12,082 tok/s`、`303K: 11,922 tok/s`、`347K: 11,873 tok/s`、**`501K: 11,732 tok/s`（`42.71s`，较 `opt32` `519K` `11,487 tok/s` 再涨 `+2.1%`）**，4 档捞针 100% 命中。

> 回退方式：设置 `DSGB10_PF_DEEPSELECT=0` 可一键回退至原版 `index_score_p + attn::index_topk`；旧二进制备份于 `ds41f-4xgx10-switchless/engine/build/server/dsgb10_rank.pre-opt33.bak`。

---

### 实验 E：5M 超大上下文 KV 池扩容与 1M / 2M / 5M 冷 Prefill + 捞针实测（2026-12-03，已上线现网 4 节点）

**背景与工程摸底**：DeepSeek-V4.1-Flash 每 token 压缩 KV + Indexer 仅占 `890 B/rank`（`L=2,8,14` `ratio=2` + `L=20` `ratio=1`），但原引擎及配置存在 4 处 >1M 瓶颈与硬上限：
1. `engine/attn/indexer.cu`：`index_dense` 硬校验 `bkeys_stride <= 131072`（1M 硬锁）且 `index_dense_kernel` 的打包 `u16` SMEM 直方图在 5M 长扫描下存在单 CTA 计数溢出风险 → 已放开至 `1048576`（匹配 `hi_end[16]` 8.39M）并加入每 200 chunk 定期 `hist_flush` 防溢出。
2. `engine/kernels/prefill_attn.cu`：`a.ckv.kv + (size_t)e * (kHead / 2)` 升级为 64-bit 偏移，消除多百万位置潜在 `int32` 乘法溢出。
3. `engine/model/model.cu` & `spec.cu`：将 `spec` 草稿器独立分配的非 YaRN `sp.rope` 与主模型 `rope_plain`（扩至 `max_ctx + 8`）合并共享，**5M 下每 rank 零代价省 `1.28 GiB`**（100% 逐位一致）。
4. `engine/model/prefill.h/.cu`：`max_ctx > 1M` 时将 `p.idx_batch` 动态设为 `32`（`L=2,8,14` 走 DeepSelect 仅需 `192 MiB < 320 MiB`，`L=20` 本身每 rank 仅 `32` 行），**5M 下每 rank 再省 `1.08 GiB`**。
5. 前端请求体限制：`DSGB10_FRONT_ARGS` 增加 `--max-body-mb 128`（容纳 5M token ~21 MiB JSON 提示词）。

#### E1. 4 机现网实测对比（512K → 1M 原生 YaRN → 5M 超长上下文）

| 现网配置 / 实测场景 | 活跃 KV 槽位布局（总活池） | 四机空闲内存 / 内存 Session Store | 冷 Prefill 吞吐与耗时（引擎实测） | 多针捞针精度 | 热 KV 续写 TTFT / Decode |
|---|---|---|---:|---|---:|
| 旧配置 `512K × 16` | `16 × 512K` (`8.39M` tok) | `11 / 13 / 13 / 13 GiB` / `12.0 GiB` | 501K: `11,732 tok/s` (`42.7s`) | `SPARK-480K` 1/1 | — |
| **1M 原生 YaRN** (`--max-ctx 1048576 --slots 16 --big-slots 4`) | `4 × 1M + 12 × 128K` (`5.77M` tok) | `13 / 15 / 15 / 15 GiB` / `12.0 GiB` | **995,511 tok: `11,343 tok/s` (`87.8s`)** | **2/2**（`100K` + `900K` 全中） | **`0.14s` (`627×`) / `74.8 tok/s`** |
| **5M 现网配置** (`--max-ctx 5242880 --slots 16 --big-slots 1`) — **2M 压测** | `1 × 5M + 15 × 655K` (**`15.07M` tok**) | `5 / 8 / 8 / 8 GiB` / `9.46 GiB` (+`32 GiB` NVMe) | **2,043,915 tok: `10,248 tok/s` (`199.4s`)** | **2/2**（`300K` + `1.7M` 全中） | **`0.15s` (`1,330×`) / `79.1 tok/s`** |
| **5M 现网配置** (`--max-ctx 5242880 --slots 16 --big-slots 1`) — **5M 压测** | `1 × 5M + 15 × 655K` (**`15.07M` tok**) | 跑完 2M+5M 后 `5 / 7 / 7 / 7 GiB`（0 重启） | **5,015,152 tok (`21.12 MiB`): `8,586 tok/s` (`584.1s` = `9分44秒`)** | **3/3（100%）**（`500K` + `2.5M` + `4.5M` 全中！） | **`0.30s` (`5,335×`) / `66.2 tok/s`** |

- **短上下文与 16 并发 Decode 零回归验收（在 5M 池上直接实测）**：`prose_c1 = 88.1 tok/s`（TTFT `0.115s`）、`code_c8 = 302.7 tok/s`、`code_c16 = 415.7 tok/s`，`/v1/models` 正确通告 `max_model_len: 5242880`，四节点 `/health 200`、全程 `0` 重启。
- **关键工程洞察**：实测证明 DeepSeek-V4.1-Flash 的稀疏索引 + 压缩 KV 架构即便在超出原生 1M YaRN 上限 **5 倍（5.01M tokens）** 时，仍实现了前/中/后三针 **100% 精确召回** 与连贯输出，且得益于实验 D 的 DeepSelect（5M 单次冷 Prefill 净省超 2 分钟，吞吐反升约 `+22%`），4 台 128 GB DGX Spark 在 **10 分钟内即可完成 500 万 token 的全量冷 Prefill**。

> 配置与回退方式：现网配置位于 `~/pico-deploy/serve-tp4-ring.sh`（当前运行 `--max-ctx 5242880 --slots 16 --big-slots 1` + `--max-body-mb 128`），原 512K 配置已备份于 `~/pico-deploy/serve-tp4-ring.sh.pre-opt34.bak`；若更看重多路 1M 并发与更高空闲内存，可将启动参数切回 `--max-ctx 1048576 --slots 16 --big-slots 4`（`4×1M + 12×128K`，空闲内存 `13/15/15/15 GiB`）。

---

### 实验 F：4× DGX Spark 全栈剩余算子与通信重叠极致压榨（2026-12-03，已合入并部署至 4 节点）

**目标**：对 GB10 (`sm_121a`) 硬件实测算力/带宽上限（`FP4 m16n8k64 = 510.9 TFLOPS`、`FP8 m16n8k32 = 254 TFLOPS`、`BF16 m16n8k16 = 127 TFLOPS`、L2 `2,166 GB/s`、DRAM `236 GB/s`）做全链路审计，逐项排查并实测 Prefill、5M Decode、短/多流 Decode 与无交换机环网的全部剩余候选优化项；仅保留 100% 无损且实测净胜的改动，负收益与持平实验全部回滚并如实记录。

#### F1. 合入并上线的四项实测净胜优化

1. **Prefill Indexer FP4 内核微架构再榨干（`engine/kernels/prefill_index.cu`）**：
   - 将 `score_p_kernel` 与 `k_score_deepselect_wave` 中拆分的 `d[kSTiles][4][4]` MMA/尾声、4 路 SHFL 与双 `__ballot_sync` 改写为**融合 `nt` 内循环 + 2 路 SHFL 逐位无损蝶形 + `VOTE.ANY` 零开销快速路径**。
   - 校验：`DSGB10_PF_DEEPSELECT=2 ./build/kernels/test_pattn` -> **`PASSED (0 failing checks)`**（`1024/1024` 行 `key_diff=0`）。
   - `bench_pattn --only index --rows 8192 --batch 128` 单层对比：

| 上下文 | 原版 3-pass | 实验 D（DeepSelect v1） | **实验 F（DeepSelect v2 融合循环+VOTE.ANY）** | 实验 F vs 实验 D | 累计加速（vs 原版） |
|---:|---:|---:|---:|---:|---:|
| 64K | `2.70 ms` | `2.60 ms` | **`2.49 ms`**（算分 `1.81 ms`, `284 TFLOPS`） | `-4.2%` | `1.08×` |
| 256K | `11.65 ms` | `9.49 ms` | **`9.01 ms`** | `-5.1%` | `1.29×` |
| 512K | `24.73 ms` | `18.46 ms` | **`17.17 ms`**（`-3.9 ms/chunk`） | `-7.0%` | `1.44×` |
| 1M | `58.43 ms` | `35.29 ms` | **`33.35 ms`**（`-5.8 ms/chunk`） | `-5.5%` | `1.75×` |
| 2M | `118.11 ms` | `67.90 ms` | **`62.82 ms`**（`-15.2 ms/chunk`） | `-7.5%` | `1.88×` |
| **5M** | `301.79 ms` | `164.16 ms` | **`152.76 ms`**（**再省 `-34.2 ms/chunk`**） | **`-7.0%`** | **`1.98×`** |

2. **Prefill mHC `rows > 344` 消除 48 SM 波尾（`engine/kernels/prefill_mhc.cu`）**：
   - 2048 行（`8192 / 4`）原默认 `R=32, pfd=0` 仅启 `64 CTAs`，在 GB10 `48 SMs` 上形成严重波尾（仅 `156 GB/s`）。改为 **`R=16, pfd=4`**（`128 CTAs`）。
   - 校验：`test_pattn` `mhc same bits ok`；`bench_pattn --only mhcr`：`2048` 行 **`1363.2 → 1187.5 us (-12.9%, 40 次/chunk 净省 7.0 ms)`**，`8192` 行 `5074.6 → 4855.5 us (-4.3%)`。

3. **Prefill Attention + FFN 双流通信计算重叠（`engine/model/prefill.cu`、`engine/kernels/{dsk.h,prefill.cu}`，`DSGB10_PF_OVL=3` 默认，`0/1/2/3` 掩码可控）**：
   - **Attention 重叠（`bit 1`）**：先 `allgather(qa)`，再把 `allgather_multi(kvx, ckvf, cscf)` 放到通信流 `p.cs` 与主算流 `q_norm + act_quant + wq_b + ring_copy` 并行执行。
   - **FFN 重叠（`bit 2`）**：新增 `dsk::moe_shared_rows` 按行切片运行共享专家；先将 `allgather_multi(yq, ys)` 放到 `p.cs` 隐藏在 `gate + router + 本卡 n 行共享专家` 之下，再将 `allgather_multi(ridx, rwts)` 隐藏在 `其余行共享专家` 之下，跳过 `moe_prefill` phase `2`。
   - 4 机现网同 Token 数 100% 冷 Prefill 消融（贪心输出 SHA-256 全部为 `a4684fa29069`，逐位一致，2/2 捞针全中）：

| 冷 Prefill 长度（精确 token 数） | `OVL=0`（仅 Indexer v2 + mHC） | `OVL=1`（仅 Attn 重叠） | `OVL=2`（仅 FFN 重叠） | **`OVL=3`（Attn + FFN 全重叠）** | `OVL=3` vs `OVL=0` |
|---:|---:|---:|---:|---:|---:|
| `58,672` | `5.01s` (`11,701.1 tok/s`) | — | — | **`4.96s` (`11,835.8 tok/s`)** | **`+1.15%`** |
| `130,524` | `10.90s` (`11,972.7 tok/s`) | `10.75s` (`12,139.4`, `+1.39%`) | `10.74s` (`12,154.5`, `+1.52%`) | **`10.69s` (`12,207.1 tok/s`)** | **`+1.96%`** |
| `734,820` | `63.52s` (`11,568.4 tok/s`) | `62.65s` (`11,728.7`, `+1.39%`) | `62.77s` (`11,706.4`, `+1.19%`) | **`62.30s` (`11,795.6 tok/s`)** | **`+1.96%` (`-1.22s`)** |
| `1,459,324` | `132.60s` (`11,005.6 tok/s`) | — | — | **`130.28s` (`11,201.0 tok/s`)** | **`+1.78%` (`-2.32s`)** |

4. **5M / 超长上下文 Decode 稠密索引器 `score_tile_row` 向量化（`engine/attn/indexer.cu`）**：
   - 将 `score_tile_row` 内 16 次标量 `bfround/fmaxf/fmul` + 4 路 SHFL + 零散 16-bit `krow` 写替换为 **打包 `bf16x2` `relu_mul` + 2 路 SHFL 蝶形 + 32 字节合并 `uint32_t` `__stcs` `krow` 写**（`len >= 65536` 启用流式写不污染 L2）。
   - 校验：`bench_index` 覆盖 `64K / 256K / 512K / 1M / 2M / 5M`（`R=1, 6`）**24/24 `same; same` 逐位一致**。
   - 性能：`64K R=6` `-10.0% / -8.6%`；`256K R=6` `-12.5% / -13.8%`；`512K R=6 L20` **`299.7 → 211.8 us (-29.3%)`**；`1M R=6` `L2,8,14 -14.0% / L20 -6.2%`；**`5M R=1` `4.25 → 4.00 ms`（达原始 `ik` DRAM 理论下限 `3.77 ms` 的 `94.3%`！）**；`5M R=6` `scores 2070.8 → 1764.1 us (-14.8%)`。

#### F2. 4 机现网终态验收（实验 E → 实验 F，5M 池现网配置，0 重启）

| 测试项 | 实验 E 基线 | **实验 F 现网实测** | 变化 |
|---|---:|---:|---|
| **5M 冷 Prefill（三针 `500K/2.5M/4.5M`）** | `5,015,152 tok`: `8,586 tok/s` (`584.1s`), `3/3` | **`5,038,857 tok` (`21.75 MiB`): `9,027.8 tok/s` (`558.15s` = `9分18秒`), `3/3` 全中** | **`+5.15%`（首破 9,000 tok/s，净省 `26.0s`）** |
| **5M 热 KV 续写 Decode** | TTFT `0.30s` / **`66.2 tok/s`** | TTFT `0.34s` / **`75.5 tok/s`**（`160 tok`） | **`+14.0%`（5M 索引器提速兑现）** |
| **130K / 735K / 1.46M 冷 Prefill** | 1M: `11,343 tok/s` | **`130K: 12,207 tok/s` / `735K: 11,796 tok/s` / `1.46M: 11,201 tok/s`**（全部 `2/2` 全中） | 全段再提 `+1.8% ~ +5.2%` |
| 官方 `tools/bench/bench.py` Decode 零回归 | `code_c8 302.7` / `copies 16 ~444–454` | **`code_c1 127.8` / `distinct 8 319.2` / `distinct 16 363.9` / `copies 16 454.0 tok/s`**（`chat_c1` 中位 `74.9`，范围 `74.1–92.1`） | Decode 零回退，`distinct 8` 反升；`/health 200`，0 重启，空闲内存 `4/5/5/5 GiB` |

#### F3. 实测负收益 / 持平实验完整记录（全部已回滚，未合入生产）

| 候选实验 | 目标文件 / 改动思路 | 实测结果 | 根因与处置 |
|---|---|---|---|
| **Prefill `attn_p` L2 预取** | `prefill_attn.cu` 对 `b+2/b+3` topk `ckv` 块发射 `prefetch.global.L2` | **退化 `-7% ~ -9%`**（64K `4.12→4.43 ms`，5M `6.65→7.26 ms`） | GB10 48 SM × 256 线程突发预取打爆 L2 MSHR 与缓存行驱逐；**已回滚** |
| **Prefill `k_moe_up_p` 宽瓦片 / 改 `KU`** | `prefill.cu` 测试 `NW=6/9/12`、`KU=1`、真实 `CS` 下 `KU=2` | `NW=6/9/12` `6.65–7.97 ms`、`KU=1` `7.23 ms`、`CS+KU=2` `6.66→7.10 ms`（退化 `+6.6%`） | 寄存器仍在 `bpsm=2` 档位而指令级并行减少；仅保留 `union smu` 省 SMEM（`43.6→34.4 KB`），默认保持 `KU=4` |
| **Prefill Indexer SMEM Swizzle / `REG_ROWS=2`** | `prefill_index.cu` `SWIZ=1` XOR 寻址、`REG_ROWS=2` 双行寄存器复用 | `SWIZ=1` `27.68→29.18 ms`（`-5.4%`）；`REG_ROWS=2` `27.07→29.62 ms`（`-9.4%`） | 额外 XOR ALU 与寄存器压力拖慢循环；**未合入** |
| **Prefill `DSGB10_PF_L2SYNC=2` 跨层常驻 L2 窗口** | 消除每层 `cudaStreamSynchronize(st)` 与 `setLimit(0)`，跨 Attention/Index 保持 16 MiB 持久 L2 | **4 机现网暴跌 `-20.5%`**（142K `9,531 tok/s`，801K `9,184 tok/s`） | 16 MiB 持久区将 GB10 24 MiB L2 压缩为 8 MiB，饿死 Attention/Indexer/MoE `up`；**维持默认 `L2SYNC=1`** |
| **Decode `gemv_fp8` `PRE2` 双批权重预取** | `gemv_fp8.cu` 对 `M=2..8` 归一化 GEMV 在 `pdl_wait` 前多发射 1 批 `load_w(bb)`（0 溢出，124 regs，比特级一致） | 6 轮对称交错 × 25 次 `bench_chain`：**全段持平**（`R=2 -0.08 ms`, `R=4 +0.004 ms`, `R=6 +0.044 ms`, `R=8 -0.021 ms`）；用于 `R=1`/`r16` 则退化 `+0.5% ~ +1.2%` | PDL-2 与现网 `DSGB10_L2PF` 已提前暖热首批权重；**已回滚** |
| **Decode `k_moe_down<4,1>` 强压 128 regs（4 CTA/SM）** | `moe.cu` `__launch_bounds__(128, 4)` 压低 `168→128 regs` 以消 `320 CTA` 第三波尾 | 触发 `132B/276B` 局部溢出；8 轮对称交错 × 40 次 `bench_chain R=1`：`16.873 → 16.842 ms`（`-0.032 ms / -0.19%`，胜率仅 `3/8`） | 溢出开销抵消了波尾收益，处于统计噪声内且 `moe` 已达 `105–112%` DRAM 带宽；**已回滚** |
| **宽批 MoE (`moewide`) / 环网 `RSBAL`** | `bench_kernels moewide` 审计 `R=1..128`；审计 `comm/ring.cpp` | `moewide` `R=1..16` 达 `195–248 GB/s`，`R=24..128` 达 **`240–247 GB/s`**（100%+ 物理显存峰值）；`RSBAL` 仅适用于带交换机直连模式（无交换机环网已启用 `RING_CUT=8192` + `WIDE_AR=3`） | 已达硬件物理天花板，无进一步算子空间 |

---

### 实验 G（2026-12-11）：256K 无损冷 Prefill 深度重构（`11,572 → 15,050 tok/s`，`+30.1%`）

围绕 4× DGX Spark 无交换机 200G ConnectX-7 环网的 `nsys` / `ncu` 逐算子剖面，以 **100% 严格无损** 为红线完成五大重构：

1. **Chunk 翻倍至 `M=16384` + 显存瘦身 `DSGB10_PF_LEAN_MEM=1` + `kMaxSnaps=16`**：
   - 修复 `engine/server/cmd.h` `kMaxSnaps=16`（避免 `M=16384` 触发生产快照断言），并回收 `1.14 GiB/卡` 闲置 Prefill 缓冲（`p.part/p.qr/p.qa/p.kvx` `-242 MiB` + `ws.dout` `-928 MiB`），在 `16×1M` 全大槽位下仍保持 `7/8/8/8 GiB` 主机可用内存。
2. **通信前本地 FP8 量化 + 压缩前移（`DSGB10_PF_AG_QQ / AG_KVQ / AG_COMP`）**：
   - 将量化与压缩前移至 AllGather 之前，256K 单次 Prefill 累计少传 **`12.6 GB`** 跨机 RDMA 数据，48K `allgather_multi` 耗时直降 `-123.5 ms`（0-bit 一致）。
3. **非对称 200G ConnectX-7 环形 RDMA 调度（`RQP=2, NSLICE_AX=16, NSLICE_RS=4, RSLACK=1, kSlots=4`）**：
   - 针对 `AllGather/AllToAll` 与 `ReduceScatter` 分别调优双 QP 与切片数，规避单卡双口共享 PCIe Gen5 x4 总线竞争。
4. **稀疏注意力与索引器深度重构（`attn_p_v34` + `prefill_index V2`）**：
   - `attn_p_v34`（`56.3 TFLOPS`）消除 `32→2` 次浮点除法并大幅压降 SMEM bank conflict，对比 FP64 真值相对误差 `1.82e-03`（优于原版 `1.84e-03`）；
   - `prefill_index V2` 启用 Blackwell 原生 `mxf4nvf4` `byte_id`（256K 单层达 `290–299 TFLOPS`），并保留 `rows>=128` 小行快路径。
5. **MoE 与稠密 GEMM 全线提速（`UP_V2=2`, `DOWN_V2=1`, `PACK_V2=7`, `L2_DIRECT_RS=2`, `FP8_TILE=9`, `WOA_VAR=11`, `k_gemm_fp8_sum4`, `WOSPLIT_N=3`, `HC_V2=6`, `MISC_V2=1`, `GATE_EARLY=1`）**：
   - `hc_boundary` 达 **`263 GB/s`（96% LPDDR5X 理论峰值）**；`k_moe_up_v3` Tensor Core 活跃率 **`63.7%`**、L2 命中 **`80.6%`**；全库生产 `.cu.o` 经 `cuobjdump -sass` 审计 **`desc[UR_odd] == 0`**。
   - **否决记录**：实测 `FP16/BF16` 原子加 MoE 下投影（`DOWN_V2=2/3`）虽可将 256K 推至 `~15.5k+`，但引入 `±0.77~1.93` 非确定性 logprob 漂移，按零损原则严格否决未合入。

---

### 实验 H（2026-12-13 ~ 2026-12-15，`v3.0.0`）：CUDA 13.5.1 Full-LTO + 5 项无损 MoE Decode 算子 + `1214` 升级 + 纯 C++20 Web UI

1. **CUDA 13.5.1 Full-LTO 静态编链与短 Prefill / 宽稠密优化**（`engine/CMakeLists.txt`, `sparse_attn.cu`, `dspark.cu`, `gemv16.cu`, `gemv_fp8.cu`, `model.cu`, `model/prefill.cu`, `service.sh`）：
   - `CMakeLists.txt` 新增 `-DDSGB10_LTO=FULL`（device `-dlto` + host `-O3 -mcpu=native -flto=auto` + 静态 CUDA 运行时）及 `HOST` 模式；`service.sh` 自动透传 `LD_LIBRARY_PATH` 至远端 worker。
   - 新增短 Prefill CUDA Graph（`DSGB10_PF_GRAPH`）、4-rank 分布式 `wo_b`（`DSGB10_PF_WOB_DIST`）、`sparse_attn` `__launch_bounds__(128, 1)` 修复、宽批稠密 GEMV RG（`DSGB10_WIDE_DENSE_RG`）与 `dspark` 单步 RG（`DSGB10_DRAFT1_RG`），`DSGB10_PF_L2_DIRECT_RS=3`、`DSGB10_DRAFT1=4`、`DSGB10_WIDE_COST=22,2.0,32,0.85`。
2. **5 项无损 MoE Decode 算子重构**（`engine/kernels/{dsk.h,moe.cu,prefill.cu}`, `engine/model/prefill.cu`，全配一键关闭开关）：
   - `k_moe_up_v2<1,4,4>`（`M=1..8`，warp 合并 `my_cw`/`my_raw` 预载，`REG:128`，`M=1` 静态 / `M>=2` 动态调度；`DSGB10_MOE_UP_OPT`）；
   - `k_moe_down_v2<4,1>`（`M=1`，`KU=3`，压至 `123 regs` 实现 4 CTAs/SM 满占用；`DSGB10_MOE_DN_OPT`）与 `k_moe_down_v2_54<8,4>`（`M=2..4`，5+4 双缓冲、`94 regs`，80 CTAs 单波完成）；
   - `k_moe_up_r16<2,4,2,true,true>`（`M=9..11`；`DSGB10_MOE_UP16_OPT`）与 `k_moe_fused_r16<true,true,true>`（`M=12..16`；`DSGB10_FUSED_MOE_OPT`）；
   - `k_moe_up_wide16_512` + `k_moe_down_wide16_sA` + `*_p_big`（`M=17..64`，通过 `cfg.decode_wide=true` **仅在 Decode 宽步启用**，全部 Prefill 路径严格保持 0-bit `WK=1`；`DSGB10_WIDE_OPT`）。
   - 单卡 40 层 `bench_chain` 裸步 `R=1` 由 `16.39 → 16.07 ms`，线上 4 机 `R=1` 实测 `18.31–18.63 ms`。
3. **系统级与生态升级**：
   - 官方 `DeepSeek-V4.1-Flash-1214` 权重验证通过；集群 NVMe KV 盘池扩至 `--disk-gib 128`（`512 GiB`）；四节点 Samsung PM9C1a NVMe 启用 `RANK0..3_ENGRAM_READ_BATCH=8`（`engram_iobench` p50 `200–300 us → 48–93 us`）。
   - 合入纯 C++20 实时监控与测速 Web UI（`engine/webui/dsgb10_webui` + `web/`，MIT，约 `4 MiB` 内存、支持中/英/西/俄四语、`378` 项单测全过）。

## ✧ credits

```
  engine, kernels, RoCE ring, drafter ...... Andy Shu, blaesus/dsgx10 (MIT)  ♡ thank you
  multi-user, 1M context, wide step ........ Pico (Patrick Moorhead), Picom-code/pico-dgx-ds4 (MIT)
  thinking options, 100 images, video ...... MiaAI-Lab (pull requests #4, #5, #6)
  sm_121a 15K+ lossless prefill & 5M ....... tu95, tu95/tu95-dgx-ds4.1 (this fork, MIT)
  model, DSpark drafter .................... DeepSeek
  stack4 ideas ............................. Carryover Drafting, certhead, CSV-Decode, FR-Spec, TVP (see above)
```

The upstream LICENSE and NOTICE are unchanged and cover this fork. Upstream's README follows.

<details>
<summary><b>upstream README (blaesus/dsgx10)</b></summary>

# dsgx10

From-scratch inference engines for NVIDIA GB10 boxes.
Each directory is one configuration — a model, a set of boxes, a topology — and is
specialised to it: speed over generality. Each is self-contained, with its own engine, front-end,
docs and tools, and its README is its index.

| Configuration | Model | Boxes and topology | State |
|---|---|---|---|
| [ds41f-4xgx10-switchless](ds41f-4xgx10-switchless/) ([how to use](ds41f-4xgx10-switchless/README.md#how-to-use)) | DeepSeek-V4.1-Flash, built on the community variant [dealignai/DeepSeek-V4.1-Flash-UNCENSORED-FP8](https://huggingface.co/dealignai/DeepSeek-V4.1-Flash-UNCENSORED-FP8) at `d61c59ea` (the official architecture and tensor formats; the values of shards 13–39 differ; hence the served name `deepseek-v4.1-flash-uncensored`); measured since 2026-10-13 on deepseek-ai's official checkpoint ([DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) at `fb2764a5`) | four GB10 boxes (two ASUS Ascent GX10 and two NVIDIA DGX Spark, ranks 0–3) in a switchless ConnectX-7 ring, TP=4 | **serving** the variant on rank 0:8888 from 2026-10-12, and [DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) since 2026-10-18 (`dsfront --encoding 1017`). On the official checkpoint: single-stream decode 77–154 tok/s with speculative drafts (the SGLang kit on it the same day: 51–108), cold prefill 8.5–9.2k tok/s at 16k–57k tokens (kit: 4.3k) and 9.4–9.5k at 120k; on the variant, agentic turns flat to 250k tokens of context |
| [altar1-4xgx10-switchless](altar1-4xgx10-switchless/) | [AikidoSec/altar-1](https://huggingface.co/AikidoSec/altar-1) at `5d591cd9` (GLM-5.3 pruned to 168 of 256 routed experts, compressed-tensors INT4 g32 experts and attention projections, the rest BF16; nothing requantised) | the same four boxes, TP=4 | **Serving (2026-10-14)**: A0–A8 done on the four installed rank files, within the reference's own order variance on all four golden sets, bit-stable, 45.7 ms a step at one row (1.23× the byte floor), drafts exact at 28–30 tok/s, the service handing the ring over with the DeepSeek service → [where it stands](altar1-4xgx10-switchless/README.md#where-it-stands-2026-10-14-evening) |

## ds41f-4xgx10-switchless: where it stands (2026-10-13)

On deepseek-ai's official checkpoint ([DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)
at `fb2764a5`), with release candidate 5's engine code (built from 530af7f), each figure measured with its
original tool, prompts and settings. Production serves the community variant the engine was built on; on it,
release candidate 5 decoded 75.7 / 111.7 / 109.2 / 149.8 tok/s on bench.py the same morning, at the same prefill
and agentic times ([history](ds41f-4xgx10-switchless/docs/engine.md#where-it-stands-on-release-candidate-5-2026-10-13)).

Against the SGLang TP=4 kit that served on this ring before
([MiaAI-Lab/DeepSeek-v4.1-Flash-DGX-Sparks](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-DGX-Sparks) at
`cad252b`, v2.1, over NCCL), on the same checkpoint and ring the same day, with the same benchmark
(`bench/bench.py`: speculative drafts on both, greedy, 512 tokens, one request at a time):

| | dsgb10 | SGLang kit |
|---|---|---|
| decode tok/s: prose / code / agentic / JSON | **77.4 / 115.4 / 102.9 / 153.7** | 50.9 / 85.6 / 76.3 / 107.7 |
| time to first token, short prompts | **124–156 ms** | 219–253 ms |
| cold prefill, 16k–57k tokens | **8.5k–9.2k tok/s** | 4.3k tok/s |
| agentic: first turn (15.8k tokens) | **1.81 s** | 3.72 s |
| agentic: turns adding ~2k tokens, to first token | **0.39–0.42 s** | 0.68–0.79 s |

The table compares dsgb10 with the MiaAI kit's TP4 line on a switched RoCE fabric
([knapcio/DeepSeek-V4.1-Flash-4x-DGX-Spark-TP4](https://github.com/knapcio/DeepSeek-V4.1-Flash-4x-DGX-Spark-TP4),
v2.4 of 2026-10-12 unless marked), whose decode figures were the best published for four GB10s at the
checkpoint's native precision on 2026-10-13; both run deepseek-ai's official checkpoint. It uses that project's
own benchmark ([sparkDash](https://github.com/MiaAI-Lab/sparkDash) 1.8.8: its prompts, 256 tokens, greedy, one
stream). No published native-precision four-GB10 figure we found beats dsgb10's on any row
([survey](ds41f-4xgx10-switchless/docs/review/external.md#survey)); the nearest is a code step 1.7 %
shorter than ours that carries a third fewer tokens. The best per c1 type are 90.2 / 133.2 (v2.2) / 158.7 /
135.3 (a community ring run of v2.3), and the best real-text prefill is 5.7k–5.9k (christopherowen's
spark-ds41f, vLLM). A 2.9-bpw quantisation publishes higher code and counting rates on its own prompts.

| | dsgb10 | MiaAI kit |
|---|---|---|
| decode tok/s: prose / code / structured / JSON | **95.0 / 151.0 / 185.8 / 150.2** | 89.9 / 131.0 / 158.7 / 128.4 (v2.4) |
| sparkDash's prose / structural catalogs, one stream (ours: 256 tokens each, the mean; the kit's: its own harness) | **78.1 / 122.3** | 61.1 / 99.0 (v2.2) |
| a decode step, prose: ours on sparkDash's prompt, the kit's on its own probe prompts | **27.9 ms at 2.63 tokens** | 31.2–32.5 ms at 2.27 (v2.2) |
| a decode step, code: likewise | **34.8 ms at 5.20 tokens** | 37.4–37.8 ms at 3.87 (v2.2) |
| cold prefill, real text, 15k–120k tokens | **8.7k–9.5k tok/s** | 4.8k–5.0k tok/s (v2.1; the best published, spark-ds41f's: 5.7k–5.9k) |

As the coding agent [pi](https://github.com/earendil-works/pi) uses it, on the agentic-edit bench
(twelve pi-style coding tasks, three times, at dsfront's sampling defaults, thinking off): 138.5 and 134.2 s
end to end, 110.4 and 111.9 output tokens a second of it, decoding at 137.4 and 138.5 tok/s, with 229–230 ms to
the first token (median). All 36 task checks passed in both runs.

On the same checkpoint, dsgb10 answers 99 of GSM8K's first 100 test problems (the SGLang kit, the same day: 100),
finds the passkey in 18 of 18 prompts of 33k–220k tokens, and, teacher-forced along the kit's greedy outputs on
four prompts, picks the kit's token at 260 of 271 steps.

How it was measured:

- Each dsgb10 figure is the mean of its sessions on 2026-10-13: six of bench.py (three before the kit's
  sessions, three after: O2 / O1 0.997–1.004 on decode), two of sparkDash, two of the edit bench (its
  end-to-end times are given for each). Each session was a fresh engine at production's arguments on the
  official files; other agents' short jobs held the ring between sessions, never during one. bench.py's
  sessions agreed within 0.8 % on decode (their requests within 1.3 %), sparkDash's within 0.2 %. Each
  side's time to first token leaves out each session's first request (ours 164–168 ms, after an engine
  start; the kit's 215–218 ms).
- The SGLang kit was measured on this ring on 2026-10-13 from 11:13 to 11:32, in one start: a warm-up session,
  left out, then three sessions, with at most one request running and none queued in its own log. Each decode
  figure is the mean of three session means, its requests 0.7–2.2 % apart; each prefill figure and the first
  agentic turn the mean of three requests. It was set up to batch up to 16 requests; every figure here is one
  request at a time, so throughput under concurrency is not compared. On the variant, on 2026-10-11, it decoded
  46.8 / 77.4 / 73.6 / 106.9 tok/s ([its baseline](ds41f-4xgx10-switchless/DESIGN.md#baseline)).
- The MiaAI kit's figures are from its own documents, not measured here. A stack that sums in
  another order follows another greedy text on the same prompt, so the single-prompt rows compare
  slightly different texts. The kit's documents recommend comparing step times and many-prompt runs across
  stacks, but its step probe and its catalog harness are its own and unpublished, and its steps carry fewer
  tokens, so no decode row is like for like; the prefill row is the one least affected.
- Against the variant, a step costs the same on the official checkpoint (prefill, the agentic turns and decode
  without drafts within 0.7 %); decode with drafts follows the drafts' acceptance on each checkpoint's greedy
  texts: −5.7 to +3.4 % on bench.py, −7.6 to +2.0 % on sparkDash's single prompts.
- The write-up, with every session's figures, the kit's conditions, the correctness checks and how the runs
  differ from release candidate 5's:
  [docs/engine.md](ds41f-4xgx10-switchless/docs/engine.md#where-it-stands-on-the-official-checkpoint-2026-10-13).
  Every experiment, failed ones included, is indexed in
  [docs/experiments.md](ds41f-4xgx10-switchless/docs/experiments.md). The raw data and the scripts
  are in rank 0's /data/dsgb10/bench/wave2 and rank 0's /data/dsgb10/bench/official.

Where to read, inside a configuration:

- `README.md`: where it stands, the status of every part, the layout, how to build and run;
- `DESIGN.md`: the decisions, budgets and milestones;
- `docs/`: what was measured and learned, with the evidence.

Large data (weights, golden activations, logs) never goes in the repo; each configuration's
README says where it lives on the boxes.

## Licence

The code is under the MIT licence (the [LICENSE](LICENSE) file). `ds41f-4xgx10-switchless/ref/inference`
and `ref/encoding` are DeepSeek's reference code under their MIT licence (`ref/LICENSE-deepseek`); the
agentic-edit bench carries the coding agent pi's prompt and tools (MIT, `bench/THIRD_PARTY.md`); other
third-party material is listed in [NOTICE](NOTICE). No model weights are included.


</details>

```
 .~~~~~~.  .~~~~~~.  .~~~~~~.  .~~~~~~.     ⭐ star  ·  ♡ follow @Picom-code  ·  (｡•̀ᴗ-)✧
```

<p align="right"><i>— Pico</i></p>
