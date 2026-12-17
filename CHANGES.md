# Changelog — `tu95-dgx-ds4.1`

Fork of [`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4) (upstream [`blaesus/dsgx10`](https://github.com/blaesus/dsgx10), MIT). All engine, frontend, and Web UI sources live under `ds41f-4xgx10-switchless/`.

---

## v0.0.1 (2026-12-17) — Fastest 100% Full-Precision DeepSeek-V4.1-Flash on 4× DGX Spark

First clean, unified release consolidating all 100% target-lossless Blackwell `sm_121a` Prefill & Decode optimizations, `io_uring` NVMe KV Cache, native `1214` support, and multi-node 4-Spark Web UI (`:8000`) — with **zero added target quantization, zero expert pruning, zero relaxed acceptance, and `ENABLE_OEA=0` (zero lossy multi-user MoE re-routing) by default**.

### Verified Full-Precision Benchmarks (`DSGB10_OEA=0`, 4× DGX Spark Switchless 200G Ring, `T=0`)
- **Cold Prefill (`cached=0`, needle PASS)**: `14.5k–14.9k tok/s` (`130K` `14,892`, `455K` `14,643`, `974K` `13,977`; tested up to `5M`).
- **Single-User (`tools/bench/bench.py`, 9-run medians)**: Chat **`84.1 tok/s`** (peak `99.1`), Code **`152.0 tok/s`** (peak `162.2`).
- **Single-User & Agent (`ab_suite.py`, `OVERLAP_BATCHES=0`)**: Prose `80.6` (exact), Code `128.1`, Agentic `105.8`, JSON `173.4` (exact), Tool Call **`301.5`** (exact, `7.91 tok/step`), 11K–13K 4-turn Agent decode avg **`161.6 tok/s`** (warm turns `T1 170.9`, `T2 195.8`, `9.55 tok/step`, TTFT `111–120 ms`).
- **Pure Full-Precision Multi-Concurrency (`DSGB10_OEA=0`, 100% native Top-6 MoE routing)**: `distinct 8` **`294.4 tok/s`** (`292.2 / 296.6`), `copies 8` **`328.4 tok/s`**, `distinct 16` **`360.5 tok/s`** (`361.7 / 357.6 / 362.2`), `copies 16` **`431.2 tok/s`** (peak `439.6`).
- **File Rewrite Copy Drafts (`1K / 4K / 8K`)**: **`440.9 / 524.7 / 539.5 tok/s`** (e2e `404.0 / 500.0 / 516.6`).
- **NVMe SSD KV Cache (`spill_test`, PM9C1a, `240 MiB`)**: `io_uring` `21.3 ms (11.00 GB/s)` vs `pread` `41.7 ms (5.63 GB/s)` (**`1.96×`**, `0 mismatches`) + on-demand partial unspill.
- **Quality & Exactness Gates**:
  - `qeval /75` (`c=1, T=0`): **`71 / 75`** (**0 pass↔fail flips** vs baseline; median `116.02 tok/s` `+7.1%`, mean `119.04 tok/s` `+10.5%`).
  - `DSGB10_CERT_CHECK=1` (`R=1..16`, all 4 ranks): **`481 rows × 4 ranks = 1,924 checks, 0 mismatches`**, max `|coarse - exact| / bound = 0.0887`.
  - Unit tests: `test_fp8x4` BIT-EXACT, `spec_batch_test` `4,796,434/0`, `spill_test` PASS, `dsw_patch_test` `23/23`, `dsfront` `50/50`, `dswebui_test` `399/399`, `--encoding 1214` anti-injection PASS.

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
