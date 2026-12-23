#!/usr/bin/env bash
# Serves Mistral 5 Nano to up to 128 requests at once on four 24 GB Ampere cards, 1M context per request, no MTP.
#   MODEL=/path/to/NemoChonk-Nano-95B-A7B-Preview NEMO_HOME=~/nemochonk-128 ./scripts/serve.sh
#
# NARROW=1 is the rank of the card on the slower PCIe link (x8 on the host this was measured on; the others are x16): it adds
# nothing itself, the other three do, and it sends and receives large sums by DMA. NARROW=none makes all four add; that
# setting is NOT measured here.
# Other settings: PORT (8000), LISTEN (127.0.0.1; the server has no API key), GMU (0.99, for cards that show no desktop and run
# nothing else), KV_4BIT (int4; empty for the 8-bit cache), HALVES=0 (every step whole, as in version 1.0), PLAIN=1 (HALVES=0, and
# without the packed sums, the gathered prefill and the larger single exchanges). The last two only serve to measure what they bring.
# The model and engine flags follow the serve script of tonyd2wild/Mistral5-NemoChonk-Nano-4x-RTX3090 (Apache-2.0).
set -euo pipefail
MODEL=${MODEL:?path to the checkpoint}; NEMO_HOME=${NEMO_HOME:-$HOME/nemochonk-128}; PORT=${PORT:-8000}; LISTEN=${LISTEN:-127.0.0.1}; NARROW=${NARROW:-1}
case $NARROW in 0|1|2|3|none) ;; *) echo "NARROW must be 0, 1, 2, 3 or none"; exit 2 ;; esac
[ -f "$NEMO_HOME/patches.sha256" ] || { echo "$NEMO_HOME was not installed by scripts/install.sh"; exit 2; }
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
[ "$(cat "$NEMO_HOME/patches.sha256")" = "$(cat "$REPO"/patches/0*.diff | sha256sum | cut -d' ' -f1)" ] ||
  { echo "$NEMO_HOME was installed from other patches than the ones here: see \"Coming from version 1.0\" in the README"; exit 2; }
# shellcheck disable=SC1091
source "$NEMO_HOME/venv/bin/activate"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}
export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-$NEMO_HOME/cache}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$NEMO_HOME/cache/triton}   # four processes write here: use a local POSIX filesystem
export HOSTAR_BUILD_DIR=${HOSTAR_BUILD_DIR:-$NEMO_HOME/cache/hostar-build}
mkdir -p "$TRITON_CACHE_DIR" "$HOSTAR_BUILD_DIR"; ulimit -l unlimited 2>/dev/null || true

if [ "$NARROW" = none ]; then OWNERS=0,1,2,3; SHARES=1,1,1,1; DMA=
else OWNERS=$(for r in 0 1 2 3; do [ "$r" = "$NARROW" ] || printf '%s,' "$r"; done); OWNERS=${OWNERS%,}
  SHARES=$(for r in 0 1 2 3; do [ "$r" = "$NARROW" ] && printf '0,' || printf '1,'; done); SHARES=${SHARES%,}; DMA=$NARROW; fi

HALVES=${HALVES:-1}; [ "${PLAIN:-0}" = 1 ] && HALVES=0
if [ "${PLAIN:-0}" = 1 ]; then ONE_EXCHANGE=1048576; PACK_STREAM=0; PACK=0; GATHER_ROWS=0; DCP_BYTES=1048576
else ONE_EXCHANGE=1572864; PACK_STREAM=1; PACK=262144; GATHER_ROWS=49152; DCP_BYTES=4194304; fi

# Exchange between the cards through host memory instead of NCCL (no P2P on these cards)
export VLLM_NVLINK_PHB_ALLREDUCE=1   # from the base recipe; it turns itself off without NVLink pairs
export VLLM_HOST_ALLREDUCE=1 VLLM_HOST_ALLREDUCE_BLOCKS=32 VLLM_HOST_ALLREDUCE_MAX_BYTES=$ONE_EXCHANGE
export HOSTAR_LL_BLOCKS=8 HOSTAR_LL_THREADS=128 HOSTAR_LL_MAX_BYTES=4096
export HOSTAR_OWNERS=$OWNERS HOSTAR_OWN_MIN_BYTES=24000 HOSTAR_OWN_IN_TURN_MIN_BYTES=65536 HOSTAR_GATHER_IN_TURN=all
export VLLM_HOST_STREAM=1 HOSTSTREAM_SHARES=$SHARES HOSTSTREAM_DMA_RANKS=$DMA
export VLLM_HOST_TP_GATHER=1 VLLM_HOST_TP_GATHER_MAX_BYTES=16777216
export VLLM_HOST_DCP=1 VLLM_HOST_DCP_PICK=1 VLLM_HOST_DCP_MAX_BYTES=$DCP_BYTES VLLM_USE_DIRECT_DCP_A2A=0 VLLM_USE_DIRECT_DCP_Q_GATHER=0 VLLM_USE_DIRECT_DCP_KV_GATHER=0
# Sums travel as 11 BF16 values per 16-byte word instead of 8, for streamed sums of any size and the others from 256 KiB
export HOSTSTREAM_PACK_MIN_BYTES=$PACK_STREAM HOSTAR_PACK_MIN_BYTES=$PACK
# Prefill: every card gathers the 4-bit cache rows of the prompts being read and attends with its own heads (needs KV_4BIT)
# Contexts of more rows than this take the older route. Each 1,000 rows cost 1 MB per card; above ~58,000 the exchange exceeds VLLM_HOST_DCP_MAX_BYTES
export VLLM_ML5_DCP_PREFILL_ROWS=$GATHER_ROWS
# A step that reads prompts and has 2,048 tokens or more runs as two halves: one exchanges while the other computes. Decode steps are
# never split (the threshold of a million). The INT8 scale goes into the converted weight, which the second half takes from the first.
# Not possible with MTP: the server refuses to start with both. Contexts above 25,000 tokens were not tested with it. 4 lanes of 256 rows: fewer resident blocks beside the other half's work.
SPLIT=()
if [ "$HALVES" = 1 ]; then
  export VLLM_HYBRID_DBO_PREFILL=1 VLLM_SM86_W8_SCALED_WEIGHT=1 HOSTSTREAM_LANES=4 HOSTSTREAM_THREADS=256
  SPLIT=(--enable-dbo --dbo-schedule all-reduce-overlap --dbo-decode-token-threshold 1000000 --dbo-prefill-token-threshold 2048)
fi
# Sampling: every card samples its own requests, and only the logits min_p can keep are exchanged
export VLLM_PARALLEL_MIN_P=1 VLLM_ROTATE_SAMPLING_RANK=1 VLLM_HOST_SAMPLING_CUT=1 VLLM_HOST_SAMPLING_CUT_ROWS=128
# sm_86 kernels (MOE4 only takes batches of up to 4 tokens: it helps the last few requests, not a full batch)
export VLLM_SM86_SKINNY=1 VLLM_SM86_SKINNY_MAX_ROWS=128 VLLM_SM86_MOE4=1 VLLM_SM86_GDP=1 VLLM_SM86_SELECT=1 VLLM_SM86_SELECT_BY_COUNTS=1
# Model and step
export VLLM_ML5_MERGE_REDUCE=1 VLLM_ML5_MERGE_REDUCE_MAX_BYTES=$ONE_EXCHANGE VLLM_ML5_SIDE_EXPERTS=1 VLLM_METADATA_GRAPH=1 VLLM_DRAFTS_WITH_OUTPUT=1
# KV cache in 4 bits (lossy: see README) and a prefill workspace of the size this model can use
export VLLM_ML5_KV_4BIT=${KV_4BIT-int4} VLLM_SPARSE_MQA_TIGHT_WORKSPACE=1 VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=256

exec vllm serve "$MODEL" \
  --served-model-name mistral5-nano --tokenizer-mode mistral --config-format mistral --load-format mistral \
  --dtype bfloat16 --quantization mistral_w8a16_mxfp4_routed_experts --kv-cache-dtype fp8_ds_mla \
  --tensor-parallel-size 4 --distributed-executor-backend mp --decode-context-parallel-size 4 --dcp-comm-backend a2a \
  --max-model-len 1048576 --max-num-seqs 128 --max-num-batched-tokens 4096 --long-prefill-token-threshold 2048 \
  --gpu-memory-utilization "${GMU:-0.99}" --cpu-offload-gb 2 --cpu-offload-params embed_tokens \
  --compilation-config '{"cudagraph_capture_sizes": [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 80, 96, 112, 128]}' \
  '-cc.prefill_cudagraph_capture_token_sizes=[8,32,64,128,192,256,384,512]' \
  --attention-config '{"sparse_mla_prefill_workspace_factor": 2}' --enable-batch-sharded-sampling \
  --override-generation-config '{"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}' \
  --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice ${SPLIT[@]+"${SPLIT[@]}"} \
  --host "$LISTEN" --port "$PORT" "$@"
