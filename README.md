<p align="center">
  <img src="assets/banner.png?v=6" alt="tu95-dgx-ds4.1: Fastest Full-Precision DeepSeek V4.1 Flash on 4x DGX Spark" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/model-DeepSeek%20V4.1%20Flash%201214%20(满血原模)-ffffff?style=flat-square&labelColor=000000">
  <img src="https://img.shields.io/badge/precision-0%20新增量化%20%C2%B7%200%20剪枝%20%C2%B7%200%20有损路由-00c853?style=flat-square&labelColor=000000">
  <img src="https://img.shields.io/badge/cold%20prefill-14.8k%20tok%2Fs%20(3x%20avg)-00c853?style=flat-square&labelColor=000000">
  <img src="https://img.shields.io/badge/1u%20chat%20%2F%20code-83.8%20%2F%20148.2%20tok%2Fs-00c853?style=flat-square&labelColor=000000">
  <img src="https://img.shields.io/badge/context-16x1M%20%2B%20512%20GiB%20io__uring%20KV-bbbbbb?style=flat-square&labelColor=000000">
  <img src="https://img.shields.io/badge/release-v0.0.1-2962ff?style=flat-square&labelColor=000000">
  <img src="https://img.shields.io/badge/license-MIT-bbbbbb?style=flat-square&labelColor=000000">
</p>

<p align="center">
  <a href="DEPLOY_AGENT.md"><b>Agent 自动部署文档 (DEPLOY_AGENT.md)</b></a> ·
  <a href="CHANGES.md">更新日志 (CHANGES.md)</a> ·
  <a href="https://github.com/tu95/tu95-dgx-ds4.1/releases">Releases (v0.0.1)</a>
</p>

# 最快的满血 DeepSeek-V4.1-Flash（4× NVIDIA DGX Spark）

> **100% 满血 DeepSeek，绝不妥协精度**：基于官方 `DeepSeek-V4.1-Flash-1214` 原生权重（官方原生 FP8/BF16 存储格式，4 卡共 `289.5 GiB` 完整权重 + `202.8 GiB` Engram），**0 新增量化、0 专家剪枝、0 有损专家重路由（默认 `ENABLE_OEA=0`）、0 放宽接受（`RELAX=0`）**。单路与 16 路并发全链路严格由满血原模逐 token 校验输出，不做任何精度降级——**这是 4× DGX Spark 无交换机 200G 环网上最快的满血 DeepSeek**。

---

## ✧ 一句话交给 Coding Agent 自动部署

> **默认满血生产配置**：开箱直接拉满 **`16 路 × 1M` 全大上下文槽位**（`--max-ctx 1048576 --slots 16 --big-slots 16`），并默认在每台 DGX Spark 本地划出 **`128 GiB` NVMe 硬盘作为 `io_uring` KV Cache 磁盘池**（`--disk-gib 128`，四节点合计 `512 GiB`，可通过 `DISK_GIB` 按需调整），默认开启 `--encoding 1214` 防控制符注入与四机温度实时监控 Web UI（`:8000`）。

在 Rank 0 主节点直接复制发给 **Claude Code / Codex / OpenClaw / Cursor**：

```text
请阅读并严格按照 https://raw.githubusercontent.com/tu95/tu95-dgx-ds4.1/main/DEPLOY_AGENT.md 的步骤，在这套 4× NVIDIA DGX Spark（200G ConnectX-7 环形直连）集群上自动部署并验收 tu95-dgx-ds4.1 v0.0.1（100% 满血 DeepSeek，0 新增量化、0 剪枝、0 有损路由）：拉取预编译 CUDA 13.5 Full-LTO 离线运行包并校验 SHA-256（580 驱动自动配 user-space cuda-compat-13-5，免升级系统驱动与免编译），按本机网络环境自动配置 fleet.conf 与 200G 环网验收，拉取/复用 DeepSeek-V4.1-Flash-1214 原生满血权重（国内优先走魔搭社区 ModelScope 免代理直连；如需补丁叠层可用内置 dsw_patch 1 秒无损合入），四节点清页缓存后默认直接开满 16 路 × 1M 全大上下文槽位，并默认每节点直接划出 128 GiB 本地 NVMe 硬盘作为 io_uring KV Cache 磁盘池（四节点合计 512 GiB，部署时明确告知我本地硬盘占用），以 100% 满血零降级默认参数（ENABLE_OEA=0）和 --encoding 1214 启动 :8888 OpenAI API、:18950 视觉侧车与 :8000 四机温度实时监控 Web UI，最后跑通 /v1/models、流式推理、1214 控制符防注入校验与 :8000 四机 GPU 温度验收并汇报完整访问地址、KV Cache 池容量与实测状态。
```

### Shell 一键拉取校验并启动（已配置 `fleet.conf` 与 `.dsw` 权重）

```bash
mkdir -p ~/dsgb10-release && cd ~/dsgb10-release && \
curl -fL --retry 3 -O https://github.com/tu95/tu95-dgx-ds4.1/releases/download/v0.0.1/tu95-dgx-ds4.1-v0.0.1-aarch64-sm121a-cu135.tar.gz && \
curl -fL --retry 3 -O https://github.com/tu95/tu95-dgx-ds4.1/releases/download/v0.0.1/SHA256SUMS.txt && \
sha256sum -c SHA256SUMS.txt && tar -xzf tu95-dgx-ds4.1-v0.0.1-aarch64-sm121a-cu135.tar.gz && \
./tu95-dgx-ds4.1-v0.0.1/scripts/serve-tp4-ring-cu135.sh restart
```

---

## ✧ 100% 纯满血实测成绩（每项实跑 3 轮取均值，`DSGB10_OEA=0`）

测试环境（2026-12-17 同一连续会话，**`645` 次请求 / `10.67M` prompt tokens / `264.8K` completion tokens，0 restarts，0 外部干扰**）：4× NVIDIA DGX Spark（GB10 `sm_121a`，128 GB 统一内存/台），无交换机 200G ConnectX-7 环形直连，Samsung PM9C1a NVMe SSD；默认满血配置（`16×1M` 槽位 + `512 GiB` NVMe KV 池 + `session store 10.74 GiB/卡` + **`ENABLE_OEA=0` 零有损路由**），全部 `T=0` 直压 `http://127.0.0.1:8888/v1`，**以下每一项均实跑 3 轮取算术均值**。

### 1. Decode 单流、Agent、纯满血多并发、文件改写、SSD KV 与质量门禁（3 轮均值）

| 测试场景 | **`tu95-dgx-ds4.1 v0.0.1`（3 轮均值）** | 3 轮实测明细 | 满血无损验证 |
|---|---:|---|---|
| **单路 Chat（`bench.py` 3×9=27 轮）** | **`83.8 tok/s`** | `84.1 / 83.2 / 84.1` | 满血原模逐词校验 |
| **单路 Code（`bench.py` 3×9=27 轮）** | **`148.2 tok/s`** | `149.5 / 150.8 / 144.3` | 满血原模逐词校验 |
| **单路 Prose / Code / Agentic / JSON** | **`80.6 / 127.9 / 105.9 / 172.6 tok/s`** | TTFT 均 `101–122 ms` | Prose / JSON 100% 逐字一致 |
| **单路 Agent Tool Call JSON** | **`301.7 tok/s`** | `302.7 / 293.3 / 309.1` | **100% SHA-256 逐字一致** |
| **11K–13K 4 轮多轮 Agent** | **均 `162.3 tok/s`**（续轮 `T1 166.7 / T2 195.9 / T3 159.2`） | `161.7 / 161.8 / 163.3` | 续轮 TTFT 均 `112–117 ms` |
| **8 路纯满血并发 `distinct 8`（`OEA=0`）** | **`294.4 tok/s`** | `293.0 / 295.9 / 294.3` | 100% 原生 Top-6 MoE 路由 |
| **8 路纯满血并发 `copies 8`（`OEA=0`）** | **`322.2 tok/s`** | `331.1 / 311.3 / 324.2` | 100% 原生 Top-6 MoE 路由 |
| **16 路纯满血并发 `distinct 16`（`OEA=0`）** | **`363.9 tok/s`** | `364.1 / 362.9 / 364.8` | 100% 原生 Top-6 MoE 路由 |
| **16 路纯满血并发 `copies 16`（`OEA=0`）** | **`420.2 tok/s`** | `423.1 / 417.2 / 420.3` | 100% 原生 Top-6 MoE 路由 |
| **文件改写 Copy Drafts（`1K / 4K / 8K`）** | **`441.8 / 529.0 / 543.5 tok/s`** | e2e `405.3 / 503.3 / 520.5` | 100% 逐字一致（8K `543.6/543.7/543.1`） |
| **本地 NVMe SSD KV 读盘（`io_uring`, 224 MiB）** | **`12.37 GB/s`**（`19.0 ms`，**`1.94×`** vs `pread 6.38 GB/s`） | `12.38 / 12.42 / 12.32` | 写盘 `10.08 GB/s` (`1.58×`)，`0 mismatches` |
| **质量门禁 `qeval /75`（`c=1, T=0`）** | **`71 / 75`**（中位 `113.6` / 均值 `115.3 tok/s`，`79.1 s`） | `71 / 71 / 71`（3/3 零漂移） | **75/75 零翻转**（`0` pass↔fail） |
| **精确认证头校验 `DSGB10_CERT_CHECK=1`** | **`R=1..16` 全 4 卡 1,924 次校验 `0 mismatches`** | 最大误差比 `0.0887`（>11× 裕度） | 覆盖全部 1–16 行验证步 |

### 2. 全长冷 Prefill 实测（`24K – 974K`，每档 3 轮均值，`cached=0` + 100% 捞针校验）

| 档位 | 精确 Prompt Tokens | TTFT（3 轮均值） | **Live HTTP 吞吐（3 轮均值）** | 3 轮实测明细（tok/s） | 捞针 / 热 KV 校验 |
|---|---:|---:|---:|---|---|
| **24K** | `23,704` | `1.73 s` | **`13,717 tok/s`** | `13,366 / 13,843 / 13,942` | **3/3 PASS** |
| **43K** | `41,924` | `2.94 s` | **`14,252 tok/s`** | `14,291 / 14,247 / 14,218` | **3/3 PASS** |
| **76K** | `74,068` | `5.09 s` | **`14,565 tok/s`** | `14,581 / 14,555 / 14,558` | **3/3 PASS** |
| **130K** | `127,568` | `8.60 s` | **`14,828 tok/s`** | `14,826 / 14,822 / 14,837` | **3/3 PASS** |
| **271K** | `265,838` | `18.03 s` | **`14,743 tok/s`** | `14,760 / 14,742 / 14,726` | **3/3 PASS** |
| **455K** | `446,474` | `30.73 s` | **`14,529 tok/s`** | `14,539 / 14,513 / 14,534` | **3/3 PASS** |
| **787K** | `772,164` | `54.40 s` | **`14,195 tok/s`** | `14,191 / 14,184 / 14,209` | **3/3 PASS**；热 KV 续写 TTFT **`0.107 s`**（`508×`），Decode **`94.5 tok/s`** |
| **974K（近 1M）** | `955,478` | `68.46 s` | **`13,957 tok/s`** | `13,990 / 13,878 / 14,004` | **3/3 PASS**（总计 **24/24** 捞针全过） |

---

## ✧ 核心亮点（全链路 100% 目标无损）

1. **Blackwell `sm_121a` 极限无损算子（CUDA 13.5.1 Full-LTO + 静态 CUDA Graph）**：
   - **Prefill**：手写 `attn_p_v34`、DeepSelect 几何波稀疏索引（支持 1M–5M）、Persisting L2 原子 FP32 MoE Down + BF16 ReduceScatter、双 QP 200G 无交换机环网异步通信重叠。
   - **Decode**：原生 `sm_121a` MXFP4/FP8 草稿机（仅加速草稿猜词，**每词均经满血主模型严格校验**）+ DSpark 三层 MoE 1-bit `scale_code` + Warp 并行位一致 `cf_mlp` + **`cert_head` 精确认证头扩至 `R=1..16`** + 目标无损 Consensus PLD (`12`) + 融合通信与实测标定 `AR_BULK=6,12` / `FUSED_MOE=9` + 默认 **`ENABLE_OEA=0`**。
2. **`io_uring` 高队列深度 SSD KV Cache 池（默认 `128 GiB/卡` = `512 GiB`）**：
   - 高队列深度 `io_uring` 批量 `O_DIRECT` 读写（PM9C1a 单盘 3 轮均值读回 **`12.37 GB/s`** / 写盘 **`10.08 GB/s`**，现网实测 `8.8–11.1 GB/s`）+ 按需范围恢复（只读 `[0, reused_pos)` 必需页，冷请求零读盘跳过）。
3. **原生 `1214` 生态完备**：
   - `--encoding 1214` 严格隔离用户/工具输出中的字面控制符防注入，默认 `--max-tokens 262144`；
   - 内置纯主机端 `<1s` 权重补丁工具 `dsw_patch`（无需重转 476 GiB 原模）与每节点非对称网卡覆写。
4. **纯 C++20 四机实时监控 Web UI（`dsgb10_webui`，`:8000`，~4 MiB 内存）**：
   - 自动读取 `~/dsgb10/fleet.conf`，实时展示四台 DGX Spark 的 GPU 温度、功耗、负载曲线、SM 频率、统一内存与 16 槽位状态，内置多并发压测与 Prometheus `/metrics`。

---

## ✧ 开源协议与致谢（MIT）

- 基于 [`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4) / [`blaesus/dsgx10`](https://github.com/blaesus/dsgx10)（MIT）深度演进；
- 草稿机量化、融合通信与 Consensus PLD 思路启发自 `manateelazycat/DeepSeek-V4.1-Flash-1214-Thor-TP4`（MIT），在 4× DGX Spark 上严格剔除全部目标有损开关并逐算子验证无损；
- `io_uring` 高队列深度 SSD KV Cache 与按需范围恢复思路启发自 `MiniMax-AI/MFlashKV`（MIT）。
