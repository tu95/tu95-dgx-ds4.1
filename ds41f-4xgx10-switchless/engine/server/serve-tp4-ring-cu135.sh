#!/usr/bin/env bash
set -euo pipefail

# Production launcher for tu95-dgx-ds4.1 v0.0.1 on 4x DGX Spark (switchless 200G ConnectX-7 TP=4 ring)
# 100% full-precision target model (zero extra quantization, zero lossy routing/pruning, ENABLE_OEA=0 by default).
# Built with CUDA 13.5.1 + FULL LTO + Static CUDA Graphs + Lossless sm_121a Prefill & Decode MoE kernels +
# Native MXFP4/FP8 DSpark Drafter (strictly verified by full target) + R=1..16 Certified Head + Consensus PLD + High-QD io_uring SSD KV Pool.
# Works seamlessly from either a git checkout (engine/server/) or an extracted release tarball (scripts/).
# Usage:
#   ./serve-tp4-ring-cu135.sh start|stop|restart|status
# Optional env overrides:
#   CKPT=/path/to/DeepSeek-V4.1-Flash-1214   MODEL_NAME=deepseek-v4.1-flash-1214
#   DSGB10_ENCODING=1214 (1214|1017|v4.1)    MAX_TOKENS=262144
#   DSGB10_CUDA_LIB=/path/to/cuda135/compat:/path/to/cuda135/lib64
#   ENGRAM_PREFAULT=1 (commit 4 GiB Engram cache at start)
#   ENABLE_OEA=0 (default 0: 100% strictly lossless at all concurrencies; set 1 only to opt into batch MoE re-routing)   ENABLE_VISION=1

ACTION="${1:-status}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
if [ -f "$SCRIPT_DIR/service.sh" ] && [ -d "$SCRIPT_DIR/../bin" ]; then
  # Extracted prebuilt release bundle layout: <bundle>/scripts/serve-tp4-ring-cu135.sh
  BUNDLE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
  WORK_DIR="${WORK_DIR:-$BUNDLE_DIR}"
  SERVICE_SH="$SCRIPT_DIR/service.sh"
  DEFAULT_BIN="$BUNDLE_DIR/bin/dsgb10_rank"
  DEFAULT_FRONT_BIN="$BUNDLE_DIR/bin/dsfront"
  DEFAULT_CF_MLP="$BUNDLE_DIR/tools/stack4/cfmlp_cml.bin"
else
  # Git checkout layout: <repo>/ds41f-4xgx10-switchless/engine/server/serve-tp4-ring-cu135.sh
  WORK_DIR="${WORK_DIR:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
  SERVICE_SH="$WORK_DIR/engine/server/service.sh"
  DEFAULT_BIN="$WORK_DIR/engine/build/server/dsgb10_rank"
  DEFAULT_FRONT_BIN="$WORK_DIR/frontend/target/release/dsfront"
  DEFAULT_CF_MLP="$WORK_DIR/tools/stack4/cfmlp_cml.bin"
fi

if [ -z "${CKPT:-}" ]; then
  for cand in \
    "$HOME/models/DeepSeek-V4.1-Flash-1214-DERISKED-FP8" \
    "$HOME/models/DeepSeek-V4.1-Flash-1214" \
    /srv/models/DeepSeek-V4.1-Flash-1214 \
    /srv/models/DeepSeek-V4.1-Flash-1017-UNCENSORED-FP8 \
    "$HOME/dsv41-model" \
    "$HOME/models/DeepSeek-V4.1-Flash-1017-UNCENSORED-FP8"; do
    if [ -f "$cand/tokenizer.json" ]; then
      CKPT="$cand"
      break
    fi
  done
fi

if [ -z "${CKPT:-}" ] || [ ! -f "$CKPT/tokenizer.json" ]; then
  echo "Error: set CKPT=/path/to/checkpoint (containing tokenizer.json)" >&2
  exit 2
fi

MODEL_NAME="${MODEL_NAME:-deepseek-v4.1-flash-uncensored}"
DSGB10_ENCODING="${DSGB10_ENCODING:-1214}"
MAX_TOKENS="${MAX_TOKENS:-262144}"
DISK_GIB="${DISK_GIB:-128}"
export FLEET="${FLEET:-$HOME/dsgb10/fleet.conf}"
export DSGB10_HOME="${DSGB10_HOME:-$HOME/dsgb10/service}"
export DSGB10_KEY_FILE="${DSGB10_KEY_FILE:-$HOME/dsgb10/api-key}"
export DSGB10_ADDR="${DSGB10_ADDR:-127.0.0.1}"
export KEEP_GIB="${KEEP_GIB:-12}"
export DSGB10_KEEP_GIB="${DSGB10_KEEP_GIB:-$KEEP_GIB}"
export DSGB10_PORT="${DSGB10_PORT:-8888}"
export DSGB10_PROD=1
export DSGB10_BIN="${DSGB10_BIN:-$DEFAULT_BIN}"
export DSGB10_FRONT_BIN="${DSGB10_FRONT_BIN:-$DEFAULT_FRONT_BIN}"

CF_MLP_PATH="${DSGB10_CF_MLP:-~/dsgb10/cfmlp_cml.bin}"
if [ "$CF_MLP_PATH" = "~/dsgb10/cfmlp_cml.bin" ] && [ ! -f "$HOME/dsgb10/cfmlp_cml.bin" ] && [ -f "$DEFAULT_CF_MLP" ]; then
  CF_MLP_PATH="$DEFAULT_CF_MLP"
fi

CUDA_LIB_ARGS=""
if [ -n "${DSGB10_CUDA_LIB:-}" ]; then
  export LD_LIBRARY_PATH="${DSGB10_CUDA_LIB}:${LD_LIBRARY_PATH:-}"
  CUDA_LIB_ARGS="--setenv LD_LIBRARY_PATH=${DSGB10_CUDA_LIB}"
elif [ -d "$HOME/cuda135/compat" ]; then
  export LD_LIBRARY_PATH="$HOME/cuda135/compat:$HOME/cuda135/lib64:${LD_LIBRARY_PATH:-}"
  CUDA_LIB_ARGS="--setenv LD_LIBRARY_PATH=$HOME/cuda135/compat:$HOME/cuda135/lib64"
fi

OEA_ARGS=""
if [ "${ENABLE_OEA:-0}" = "1" ]; then
  OEA_ARGS="--setenv DSGB10_OEA=4,16,9"
fi

PREFAULT_ARGS=""
if [ "${ENGRAM_PREFAULT:-0}" = "1" ]; then
  PREFAULT_ARGS="--engram-prefault"
fi

VISION_ARGS=""
if [ "${ENABLE_VISION:-1}" = "1" ]; then
  VISION_ARGS="--vision-addr 127.0.0.1:18950 --max-image-rows-in-flight 40000"
fi

export DSGB10_ENGINE_ARGS="--max-ctx 1048576 --slots 16 --big-slots 16 --disk-gib ${DISK_GIB} --keep-days 14 \
  --prefill-rows 16384 --ring-cap 8388608 ${PREFAULT_ARGS} \
  ${CUDA_LIB_ARGS} \
  --setenv DSGB10_BUDGET=1 --setenv DSGB10_END_EARLY=1 ${OEA_ARGS} \
  --setenv DSGB10_DRAFT1=4 --setenv DSGB10_WIDE=64 \
  --setenv DSGB10_WIDE_COST=22,2.0,32,0.85 \
  --draft-head4 --draft-markov8 --setenv DSGB10_HEAD4_C1=1 \
  --setenv DSGB10_CF_MLP=${CF_MLP_PATH} --setenv DSGB10_CF_ALPHA=0.82 \
  --setenv DSGB10_CERT=1 \
  --setenv DSGB10_SPEC_FUSE_AG=1 --setenv DSGB10_SPEC_FUSE_HC=1 \
  --setenv DSGB10_DRAFT_FP4=3 --setenv DSGB10_PLD=12 --setenv DSGB10_PLD_RATIO=0 \
  --setenv DSGB10_WIDE_SH=1 --setenv DSGB10_WIDE_AR=3 --setenv DSGB10_AR_BULK=6,12 --setenv DSGB10_FUSED_MOE=9 --setenv DSGB10_RING_CUT=8192 \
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
  --setenv DSGB10_DRAFT_MAX=7 --setenv DSGB10_DRAFT_DYN=4 \
  --setenv DSGB10_REUSE_EXACT=1 \
  --setenv DSGB10_HEADG=2 \
  --setenv DSGB10_GSAMPLE=1 --setenv DSGB10_GCOUPLE=0.8 \
  --setenv DSGB10_GATE_SEP=1 \
  --setenv DSGB10_COPY=1 --setenv DSGB10_COPY_LOG=0 --setenv DSGB10_COPY_ENTER=32 \
  --setenv DSGB10_COPY_SHARED=0 --setenv DSGB10_COPY_ROWS=64 \
  --setenv DSGB10_NORM_EXACT=1 --setenv DSGB10_WIDE_EXACT=95 --setenv DSGB10_WIDE_EXACT_MT=2 \
  --setenv DSGB10_EXACT_SOLO=136 --setenv DSGB10_COPY_SW=1 --setenv DSGB10_COPY_DELTA=1 ${EXTRA_ENGINE_ARGS:-}"

export DSGB10_FRONT_ARGS="--tokenizer ${CKPT}/tokenizer.json \
  --encoding ${DSGB10_ENCODING} \
  --max-tokens ${MAX_TOKENS} \
  --model-name ${MODEL_NAME} \
  --max-body-mb 128 --prediction ${VISION_ARGS}"

cd "$WORK_DIR"
exec "$SERVICE_SH" "$ACTION"
