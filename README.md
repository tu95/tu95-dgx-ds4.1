<p align="center">
  <img src="assets/banner.png?v=6" alt="tu95-dgx-ds4.1: Fastest Full-Precision DeepSeek V4.1 Flash on 4x DGX Spark" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/model-DeepSeek%20V4.1%20Flash%201214%20(满血原模)-ffffff?style=flat-square&labelColor=000000">
  <img src="https://img.shields.io/badge/precision-0%20新增量化%20%C2%B7%200%20剪枝%20%C2%B7%200%20有损路由-00c853?style=flat-square&labelColor=000000">
  <img src="https://img.shields.io/badge/cold%20prefill-14.9k%20tok%2Fs-00c853?style=flat-square&labelColor=000000">
  <img src="https://img.shields.io/badge/1u%20chat%20%2F%20code-84.1%20%2F%20152.0%20tok%2Fs-00c853?style=flat-square&labelColor=000000">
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

## ✧ 100% 纯满血实测数据（`DSGB10_OEA=0`，4× DGX Spark 无交换机 200G 环网，`T=0`）

硬件：4× NVIDIA DGX Spark（GB10 `sm_121a`，128 GB 统一内存/台），无交换机 200G ConnectX-7 环形直连，Samsung PM9C1a NVMe SSD；全部测试在默认满血配置（`16×1M` 槽位 + `512 GiB` NVMe KV 池 + **`DSGB10_OEA=0` 零有损路由** + `0 restarts`）下直压 `http://127.0.0.1:8888/v1` 实测。

| 测试场景 | **`tu95-dgx-ds4.1 v0.0.1`（纯满血）** | 上游 `blaesus/dsgx10` | `sglang tp4` | 满血无损验证 |
|---|---:|---:|---:|---|
| **冷 Prefill（43K–482K，`cached=0`）** | **`14.5k – 14.9k tok/s`**（`130K` `14,892` / `455K` `14,643` / `974K` `13,977`） | `~10.0k` | `5.3k` | 全部捞针 PASS，最高验至 `5M` |
| **单路 Chat（`bench.py` 9 轮中位）** | **`84.1 tok/s`**（峰值 `99.1`） | `80` | `64` | 满血原模逐词校验 |
| **单路 Code（`bench.py` 9 轮中位）** | **`152.0 tok/s`**（峰值 `162.2`） | `140` | `117` | 满血原模逐词校验 |
| **单路 JSON / Agent Tool Call** | **`173.4 / 301.5 tok/s`**（`6.1 / 7.9 tok/step`） | `153.7 / —` | `107.7 / —` | **100% SHA-256 逐字一致** |
| **11K–13K 4 轮多轮 Agent** | **均 `161.6 tok/s`**（续轮 **`170.9 / 195.8`**，`9.55 tok/step`） | — | — | 续轮 TTFT `111–120 ms` |
| **8 路并发 `distinct 8` / `copies 8`** | **`294.4 / 328.4 tok/s`**（纯满血 `OEA=0`） | — | — | 全 100% 原生 Top-6 MoE 路由 |
| **16 路并发 `distinct 16` / `copies 16`** | **`360.5 / 431.2 tok/s`**（峰值 `439.6`，纯满血 `OEA=0`） | `— / 177` | `— / 427` | 零 OEA 仍反超 `sglang` 与上游 `2.4×` |
| **文件改写 Copy Drafts（`1K / 4K / 8K`）** | **`440.9 / 524.7 / 539.5 tok/s`**（e2e `404 / 500 / 517`） | — | — | 与原模 100% 逐字一致 |
| **NVMe SSD KV Cache 恢复（240 MiB）** | **`11.00 GB/s`**（`21.3 ms`，`io_uring` **`1.96×`**） | — | — | `spill_test` 0 mismatches + 按需部分恢复 |
| **质量门禁 `qeval /75`（`c=1, T=0`）** | **`71 / 75`**（中位 `116.0` / 均值 `119.0 tok/s`） | `71 / 75` | `70 / 75` | **75/75 零翻转**（`0` pass↔fail） |
| **精确认证头校验 `DSGB10_CERT_CHECK=1`** | **`R=1..16` 全 4 卡 1,924 次校验 `0 mismatches`** | 仅 `R=1..8` | — | 最大误差比 `0.0887`（>11× 裕度） |

---

## ✧ 核心亮点（全链路 100% 目标无损）

1. **Blackwell `sm_121a` 极限无损算子（CUDA 13.5.1 Full-LTO + 静态 CUDA Graph）**：
   - **Prefill**：手写 `attn_p_v34`、DeepSelect 几何波稀疏索引（支持 1M–5M）、Persisting L2 原子 FP32 MoE Down + BF16 ReduceScatter、双 QP 200G 无交换机环网异步通信重叠。
   - **Decode**：原生 `sm_121a` MXFP4/FP8 草稿机（仅加速草稿猜词，**每词均经满血主模型严格校验**）+ DSpark 三层 MoE 1-bit `scale_code` + Warp 并行位一致 `cf_mlp` + **`cert_head` 精确认证头扩至 `R=1..16`** + 目标无损 Consensus PLD (`12`) + 融合通信与实测标定 `AR_BULK=6,12` / `FUSED_MOE=9`。
2. **`io_uring` 高队列深度 SSD KV Cache 池（默认 `128 GiB/卡` = `512 GiB`）**：
   - 高队列深度 `io_uring` 批量 `O_DIRECT` 读写（PM9C1a 单盘读回 `11.00 GB/s`，`1.96×`）+ 按需范围恢复（只读 `[0, reused_pos)` 必需页，冷请求零读盘跳过）。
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
