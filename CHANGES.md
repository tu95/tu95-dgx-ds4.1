# Changelog — `tu95-dgx-ds4.1`

Fork of [`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4) (upstream [`blaesus/dsgx10`](https://github.com/blaesus/dsgx10), MIT). All engine, frontend, and Web UI sources live under `ds41f-4xgx10-switchless/`.

---

## v0.0.1 (2026-12-17) — Fastest 100% Full-Precision DeepSeek-V4.1-Flash on 4× DGX Spark

First clean, unified release consolidating all 100% target-lossless Blackwell `sm_121a` Prefill & Decode optimizations, `io_uring` NVMe KV Cache, native `1214` support, and multi-node 4-Spark Web UI (`:8000`) — with **zero added target quantization, zero expert pruning, zero relaxed acceptance, and `ENABLE_OEA=0` (zero lossy multi-user MoE re-routing) by default**.

### Verified Full-Precision Benchmarks (Every Metric 3-Run Averaged, `DSGB10_OEA=0`, 4× DGX Spark Switchless 200G Ring, `T=0`, 645 reqs / 0 restarts)
- **Cold Prefill (`cached=0`, 24/24 needles PASS, 3-run means)**: `24K` `13,717` (`1.73s`), `43K` `14,252` (`2.94s`), `76K` `14,565` (`5.09s`), `130K` **`14,828`** (`8.60s`), `271K` `14,743` (`18.03s`), `455K` `14,529` (`30.73s`), `787K` `14,195` (`54.40s`, warm KV TTFT **`0.107s`** = `508×`, decode **`94.5 tok/s`**), `974K` **`13,957 tok/s`** (`68.46s`).
- **Single-User (`tools/bench/bench.py`, 3× `c1 9` = 27 runs each)**: Chat **`83.8 tok/s`** (`84.1 / 83.2 / 84.1`), Code **`148.2 tok/s`** (`149.5 / 150.8 / 144.3`).
- **Single-User & Agent (`ab_suite.py`, 3-run means, `OVERLAP_BATCHES=0`)**: Prose `80.6` (exact), Code `127.9`, Agentic `105.9`, JSON `172.6` (exact), Tool Call **`301.7`** (exact), 11K–13K 4-turn Agent decode avg **`162.3 tok/s`** (`T0 137.8 / T1 166.7 / T2 195.9 / T3 159.2`, warm TTFT `112–117 ms`).
- **Pure Full-Precision Multi-Concurrency (`DSGB10_OEA=0`, 3-run means, 100% native Top-6 MoE routing)**: `distinct 8` **`294.4 tok/s`** (`293.0 / 295.9 / 294.3`), `copies 8` **`322.2 tok/s`** (`331.1 / 311.3 / 324.2`), `distinct 16` **`363.9 tok/s`** (`364.1 / 362.9 / 364.8`), `copies 16` **`420.2 tok/s`** (`423.1 / 417.2 / 420.3`).
- **File Rewrite Copy Drafts (`1K / 4K / 8K`, 3-run means)**: **`441.8 / 529.0 / 543.5 tok/s`** (e2e `405.3 / 503.3 / 520.5`).
- **NVMe SSD KV Cache (`spill_test`, PM9C1a, `224 MiB`, 3-run means)**: `io_uring QD=32` read **`19.0 ms (12.37 GB/s, 1.94×)`** & write **`23.3 ms (10.08 GB/s, 1.58×)`** vs `pread/pwrite 36.8 ms (6.38 GB/s)` (`0 mismatches`), live engine spill `8.8–11.1 GB/s`.
- **Quality & Exactness Gates**:
  - `qeval /75` (`c=1, T=0`, 3 runs): **`71 / 75`** on all 3 runs (`71 / 71 / 71`, 0 flips, 3-run mean speed `113.6` med / `115.3` mean tok/s, `79.1s`).
  - `DSGB10_CERT_CHECK=1` (`R=1..16`, all 4 ranks): **`481 rows × 4 ranks = 1,924 checks, 0 mismatches`**, max `|coarse - exact| / bound = 0.0887`.
  - Unit tests: `test_fp8x4` BIT-EXACT, `spec_batch_test` `4,796,434/0`, `spill_test` `3/3` PASS, `dsw_patch_test` `23/23`, `dsfront` `50/50`, `dswebui_test` `399/399`, `--encoding 1214` anti-injection PASS.

### Key Engineering Components
1. **100% Target-Lossless Blackwell `sm_121a` Prefill & Decode Engine (`dsgb10_rank`, CUDA 13.5.1 Full-LTO)**:
   - Prefill: `M=16384` chunking, `DSGB10_PF_LEAN_MEM=1`, pre-AllGather FP8 quantization/compression, dual-QP 200G switchless ring RDMA, `attn_p_v34`, DeepSelect `prefill_index V2` (1M–5M), Persisting L2 atomic FP32 MoE down + BF16 ReduceScatter, dual-stream Attn/FFN comm overlap.
   - Decode: 5 lossless Decode MoE kernels + native `sm_121a` MXFP4/FP8 DSpark drafter (`DSGB10_DRAFT_FP4=3`, target strictly verified) + DSpark 3-layer MoE 1-bit `scale_code` (`DSGB10_DRAFT_SC=1`) + warp-parallel bit-exact `cf_mlp_kernel` + `cert_head` extended to `R=1..16` + target-lossless Consensus PLD (`DSGB10_PLD=12`) + fused collectives (`DSGB10_SPEC_FUSE_AG/HC=1`) + `AR_BULK=6,12`, `FUSED_MOE=9`, `CF_ALPHA=0.82`, `DRAFT_DYN=4` + **`ENABLE_OEA=0` default**.
2. **High-QD `io_uring` SSD KV Cache (`128 GiB/node` = `512 GiB` default)**:
   - Batched `O_DIRECT` `io_uring` reads/writes (`QD=32`, inspired by `MiniMax-AI/MFlashKV`, MIT), on-demand partial unspill `[0, reused_pos)`, cold-skip, and default `16×1M` full-context slots.
3. **Native `DeepSeek-V4.1-Flash-1214` Frontend & Tooling**:
   - `dsfront`: `--encoding 1214` control-token boundary isolation, `--max-tokens 262144` default, Prometheus `/metrics`, Vision LRU sidecar support, predicted outputs.
   - Offline toolset included in release bundle: `dsw_patch` (`<1s` host-only `.safetensors` overlay patcher), `dsw_convert`, `dsw_verify`, `engram_pack`, `ring_test`, per-rank `fleet.conf` NIC overrides, `--engram-prefault`, tight-cluster session-store guard.
4. **Pure C++20 Multi-Node Real-Time Web UI (`dsgb10_webui`, `:8000`)**:
   - Auto-reads `~/dsgb10/fleet.conf`, polls all 4 DGX Spark nodes for live GPU temperature, power, utilization sparklines, SM clock, and unified memory (Overview strip + Hardware per-node cards + Prometheus `ds41f_node_gpu_*`), fixes GB10 `0°C` bug, and mirrors active 16-slot sidecar state.
