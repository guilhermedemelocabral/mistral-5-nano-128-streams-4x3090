# Mistral 5 Nano on four 24 GB Ampere cards: 128 requests at the same time

A vLLM recipe that serves [Mistral 5 Nano (NemoChonk 95B-A7B Preview)](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) to **128 requests at once** on 3× RTX 3090 + 1× RTX 3090 Ti, PCIe Gen3, no NVLink and no P2P:

- **2,161 and 2,144 answer tokens/s with 128 requests at once,** in two runs of 90 s with requests ending and new ones arriving all the time, about 17 tokens/s for each request; the median wait for the first token was 0.2 s.
- **5,966 tokens/s of prompt reading** (one 17,000-token prompt on an idle server).
- **8,566,332-token KV pool.** One request may use up to 1,048,576 tokens of it.
- GSM8K, all 1,319 questions with 128 at once: **0.974** (one run, on a derivative of the official weights, see below).

It is meant for batch work with many short requests, such as data generation and evaluation.

[![128 terminals answering at the same time](video/preview.gif)](https://github.com/guilhermedemelocabral/mistral-5-nano-128-streams-4x3090/releases/download/v1.0/128-streams-1080p.mp4)

128 different prompts at the same time, 62 seconds in real time: [1080p](https://github.com/guilhermedemelocabral/mistral-5-nano-128-streams-4x3090/releases/download/v1.0/128-streams-1080p.mp4), [4K](https://github.com/guilhermedemelocabral/mistral-5-nano-128-streams-4x3090/releases/download/v1.0/128-streams-4k.mp4). The average in it, 2,463 tokens/s, is higher than in the table below because all requests start together and fewer prompts are read in the middle.

Unofficial community work, not affiliated with Mistral AI, NVIDIA or the vLLM project. No weights here.

## Results

`bench/closed_loop.py`: each client sends its next request as soon as the last one ends. Prompts are short (code, prose, reasoning, file edits), answers are cut at 700 tokens (they average 660 to 700), no prompt is in the prefix cache, and requests end all the time during the window. These are all the runs of the final series, in the order they were made, on the night of 22 to 23 December 2026. Each one waited until other jobs on the host were nearly idle. An earlier series, partly with a busy host, is in [`results/busy-host.json`](results/busy-host.json).

| Requests at once | Answer tokens/s | Prompt tokens/s | Per request | Time between tokens (median) | First token (median / worst) |
|---:|---:|---:|---:|---:|---:|
| 128 | 2,161 | 686 | 16.9 | 50.9 ms | 0.20 / 0.58 s |
| 64 | 1,754 | 614 | 27.5 | 31.6 ms | 0.13 / 0.53 s |
| 128 | 2,144 | 713 | 16.8 | 51.1 ms | 0.20 / 0.58 s |
| 64 | 1,754 | 592 | 27.5 | 31.9 ms | 0.13 / 0.51 s |

With prompts of about 5,000 tokens arriving all the time (64 clients, 400-token answers, nothing cached), it read 5,856 prompt tokens/s and wrote 117 answer tokens/s at the same time; the median wait for the first token was 32.5 s. In that kind of work reading is the limit, and prompts already in the prefix cache skip it. The table and this line come from [`results/this-recipe.json`](results/this-recipe.json).

- **GSM8K as a second check of speed:** all 1,319 questions took 259 s with 128 at once, against 297 s with the build before the changes described below ([`results/gsm8k.json`](results/gsm8k.json)).
- **While only decoding,** with no new prompts coming in, 128 requests reach 2,748 tokens/s (46.6 ms per step). That is a ceiling, not what a working batch gets.
- **Contexts were short in the table:** under about 2,000 tokens each, with some 220 tokens of prompt on average. Speed with 128 long contexts was not measured. Even a short request takes about 11,000 pool tokens (128 of them filled 17%), so 128 long requests may get less than the pool divided by 128.
- **A very long prompt slows everyone.** I sent one prompt of 939,027 tokens and, for about 95 s of its reading, 96 other requests. It was answered correctly (needle found, 264.8 s to the first token), but the others ran at about 2 tokens/s each meanwhile (console output; the long request itself is in [`results/long-prompt.json`](results/long-prompt.json)). That was before the changes below; I did not repeat it. A prompt this long gets the packed sums but not the other route for reading prompts, which stops at 49,152 tokens.

### What the 4-bit KV cache costs

The recipe stores the attention cache in 4 bits, which is **lossy**. I compared next-token probabilities over 71,955 positions of six long agent conversations (top 8 tokens per position) against an earlier 8-bit server:

| KV cache | KL | Same top-1 token | NLL (reference 0.3791) |
|---|---:|---:|---:|
| Reference server run twice (noise floor) | 0.00124 | 99.05% | |
| 8-bit, 528-byte row | 0.00159 | 98.83% | 0.3787 |
| 4-bit, NVFP4 codes | 0.00545 | 97.83% | 0.3821 |
| 4-bit, INT4 codes, before the changes below | 0.00448 | 98.05% | 0.3811 |
| **4-bit, INT4 codes (this recipe)** | **0.00449** | **98.07%** | **0.3811** |

For that it gives 54% more pool (8,815,147 tokens against 5,727,415, both with 64 slots). GSM8K with the 4-bit cache: 0.970, 0.970 and 0.974 (one run each of the 64-slot, the previous 128-slot and this build; the last one ran before a few small fixes to patch 03, after which I repeated the comparison above but not GSM8K). Four days earlier, with the 8-bit cache, it gave 0.972, 0.973 and 0.973, but on the official weights and with another layout (2×2, MTP 3), so that is not a clean test of the cache. The sampling error of one run is about 0.5 point: this neither shows nor rules out a small loss.

The conversations are private, so that table cannot be reproduced from here ([`results/kv-4bit-vs-8bit.json`](results/kv-4bit-vs-8bit.json)). This recipe was measured with 128 slots, the other 4-bit rows with 64 and the 8-bit one with 32 and MTP. `KV_4BIT= scripts/serve.sh` goes back to 8 bits; I did not measure that with 128 slots.

## Why 64 requests were barely faster than 32

This was the first problem, before the changes of the next section.

With 32 requests a decode step took 17.5 ms, and 6.8 ms of it was the cards only exchanging data. With 64 it took 30.7 ms, 14.6 of them only exchanging (kernel timeline from the torch profiler). Two causes:

1. **The exchange grows with the batch, and the narrowest link probably sets the pace.** One of the four cards sits on PCIe Gen3 x8. Summing 64 rows took about 150 µs across the four cards and 95 to 102 µs across the three on x16.
2. **The dense INT8 kernel took at most 32 rows,** so with 64 it read every weight matrix twice.

What changed:

- **One pass for up to 64 rows** in the dense kernel: 11% to 44% faster than two passes in 10 of the 11 matrix shapes, and left alone in the other. Up to 0.02% of the values round differently; the mean error against an FP64 reference is the same.
- **32 blocks per exchange instead of 8:** 53.6 and 53.8 ms between tokens instead of 54.6 and 54.7 with 128 requests, no change with 64.
- **128 slots:** the fixed cost of a step is shared by twice as many requests.
- **The exchange of the sampling logits** (only the ones `min_p` can keep) takes up to 128 rows instead of 64.

## What made prompts read faster

With long prompts the cards spend a large part of the time exchanging data. Three changes, measured against the same host, weights and settings without them (`PLAIN=1 scripts/serve.sh`), with the same requests in the same order ([`results/before-after.json`](results/before-after.json)). The "as shipped" numbers were taken just before a last fix to patch 03 that only acts with MTP on, which this recipe does not use; the `PLAIN=1` numbers were taken after it:

| | `PLAIN=1` | As shipped | |
|---|---:|---:|---:|
| One 17,000-token prompt, idle server | 4,573 tokens/s | 5,966 | +30% |
| 64 clients with long prompts: prompt tokens/s | 4,653 | 5,856 | +26% |
| … median wait for the first token | 42.7 s | 32.5 s | |
| 128 clients, short prompts: answer tokens/s | 1,973 | 2,161 | +10% |
| 64 clients, short prompts: answer tokens/s | 1,727 | 1,754 | +2% |
| 128 clients, short prompts, second run: answer tokens/s | 1,934 | 2,144 | +11% |
| 64 clients, short prompts, second run: answer tokens/s | 1,733 | 1,754 | +1% |
| 128 only decoding: tokens/s | 2,620 | 2,748 | +5% |

- **Sums travel with 11 values per 16-byte word instead of 8** (`hostpack.py`). The values are BF16 and those in a group are of similar size, so each keeps its sign and 7-bit mantissa, plus 3 bits of exponent relative to one shared by the group. 27% fewer bytes over PCIe. It is lossy for values much smaller than their neighbours, and a packed sum rounds what each card sends as well as the result. Sums above 1.5 MiB (long pieces of prompt) are always packed, smaller ones from 256 KiB (about 43 rows), so the rounding depends on how many requests run together.
- **For prompts, each card gathers the cache instead of sending queries and answers.** With the context split over the cards, every query had to visit all four and the partial outputs had to come back. In 4 bits a row is only 288 bytes, so each card now collects the rows of the prompts being read and attends with its own quarter of the heads. The positions chosen by the sparse attention travel as bitmaps (`sm86_topk_bits.py`). This route needs the 4-bit cache, a context of at most 49,152 tokens (`VLLM_ML5_DCP_PREFILL_ROWS`; each thousand rows costs 1 MB per card) and a step that reads at least 1/64 of that context; anything else takes the older route.
- **Larger single exchanges:** sums up to 1.5 MiB and split-context exchanges up to 4 MiB, instead of 1 MiB each, which helps steps that mix answers with a piece of a prompt, and the choice of the sparse attention's top-k takes 128 rows by the short path instead of 64 (this last one stays on with `PLAIN=1`, so the table does not show it).

**A trap worth knowing.** The first packed version let a group of 11 values cross from one token's row into the next. Unused rows of a batch hold garbage, and that garbage leaked into real rows: text came out corrupted, but only with many requests at once. Comparing next-token probabilities missed it, because that test runs a few requests at a time. Now every row starts a new word, and [`bench/text_check.py`](bench/text_check.py) checks the text of up to 128 requests at once: 360 of 360 answers right (8, 32, 64 and 128 at once, then 128 again).

## What did not help

- **Splitting the step into two overlapped halves** (vLLM's dual batch overlap, extended here to hybrid models, `VLLM_HYBRID_DBO=1`). It was ahead in the first seconds of pure decoding, 2,705 against 2,514 tokens/s, and behind in the 20 s windows after the first run of each, about 2,080 against 2,315. The clocks of two cards fell to about 900 MHz in that mode, against 1,590 with the whole step, which fits the 215 W limit; I did not isolate it. It is in the patch, off.
- **Admitting new requests only every 8 steps** (`--prefill-schedule-interval`): no gain in short windows, and a longer wait for the first token.
- **Placing each card's exchange buffer on its own CPU's memory:** no gain with the settings used here.

## Run it

You need four 24 GB sm_86 cards with nothing else on them (no desktop), Linux, git, [uv](https://docs.astral.sh/uv/), `g++` and `nvcc` (CUDA 13.x) on the PATH, and about 9 GB besides the 63 GB checkpoint.

```bash
git clone https://github.com/guilhermedemelocabral/mistral-5-nano-128-streams-4x3090 && cd mistral-5-nano-128-streams-4x3090
export NEMO_HOME=~/nemochonk-128
./scripts/install.sh
$NEMO_HOME/venv/bin/hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir ~/models/nemochonk-nano
MODEL=~/models/nemochonk-nano PORT=8000 ./scripts/serve.sh
```

The first start compiles the kernels and took about 20 minutes here, with other work on the host for part of it; the next ones took 3 to 5. When `curl -f http://127.0.0.1:8000/health` answers, in another terminal:

```bash
python3 bench/text_check.py http://127.0.0.1:8000 8 32 64 128
python3 bench/closed_loop.py http://127.0.0.1:8000 out.json 128 64 128 64
python3 bench/long_prompts.py http://127.0.0.1:8000 long.json
```

- The model name in the API is `mistral5-nano`.
- **`NARROW`** is the rank of the card on the slowest PCIe link (default 1, as on this host). With four equal links set `NARROW=none`, which I have not measured.
- **Watch the power.** This host reset four times in about 22 hours under four-card load, with the cards limited to 230 to 250 W. I then set 215 W and 1600 MHz. The cause was never determined; the power supply is my main suspect. Choose your own limit for your own supply.
- **Keep the host quiet.** The exchange goes through host memory, so other work on the CPUs costs speed. With another job on 29 to 43 of the 56 hardware threads, one 17,000-token prompt was read at 4,684 tokens/s instead of 5,966. A run of 128 clients during which that job started got 1,997 instead of about 2,150 ([`results/busy-host.json`](results/busy-host.json)).
- **`NEMO_HOME` has to be on a Linux filesystem, not NTFS.** One dependency (`pynvvideocodec`) installs a folder whose name ends in a dot, which NTFS refuses, and four processes write to the Triton cache at the same time.
- **In a container** the exchange and vLLM itself need more shared memory than Docker's default of 64 MB: use `--ipc=host` or a large `--shm-size`. I did not test it in a container.
- **The server has no API key** and listens on 127.0.0.1 only. `LISTEN` changes that.

## How it was measured

| | |
|---|---|
| Cards | 3× RTX 3090 + 1× RTX 3090 Ti (GPU3), 24 GB each, limited to 215 W and 1600 MHz, voltage/frequency offset +120 MHz, [gpu-unlock](https://github.com/Zagitta/gpu-unlock) loaded ([notes and tests](https://github.com/guilhermedemelocabral/3090-unlock-undervolt)). What these settings do to the numbers above was not measured |
| Links | PCIe Gen3 x16 / **x8** / x16 / x16; GPU0 on CPU 0, the others on CPU 1; no NVLink, no P2P |
| Host | 2× Xeon E5-2680 v4, 188 GiB of DDR4, Linux 6.8, driver 595.99.02 |
| Software | Mistral's vLLM fork at `16916ca8` with the wheel built from `5443de9e`, torch 2.14.0+cu130, triton 3.8.0, transformers 5.27.1, nvcc 13.3; full list in [`results/pip-freeze.txt`](results/pip-freeze.txt) |
| Weights | official (`mistralai/NemoChonk-Nano-95B-A7B-Preview`) for the speed tables, the comparison with `PLAIN=1`, the text check and the video. The 4-bit GSM8K, the 4-bit cache comparison, the 939,027-token prompt and the short windows used [OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored) at `a9a87372`, of the same architecture and size, with its MTP head retuned here (this recipe does not use that head) |
| Sampling | temperature 1 and top_p 1 everywhere. `bench/` and the video send min_p 0.05 per request; GSM8K used the server default, Mistral's 0.005 |
| Dates | 22 to 23 December 2026; the 8-bit GSM8K runs are from 18 December |

Not in `results/`, only seen on the console: the step times, µs and kernel comparisons, the card clocks and the 2,705 against 2,514 tokens/s of "What did not help", the speed of the other requests beside the long prompt, disk size and start times. The 2,463 tokens/s of the video come from its recording.

What these numbers do not show: one host, little more than one day, few repetitions. The two final runs at each size differ by under 1%, but earlier 20 s windows of one build differed by 13% or more ([`results/short-windows.json`](results/short-windows.json)). Requests with `min_p` 0 or that ask for logprobs take a slower path for the logits. The earlier GSM8K runs used 8 blocks per exchange; the sums are bit-identical with 32.

## What is in the patches

They apply in order on [mistral/Mistral5-NemoChonk-Preview](https://github.com/mistral/Mistral5-NemoChonk-Preview) at `16916ca8`.

| Patch | Contents | Origin |
|---|---|---|
| [`01-tonyd2wild-4x3090-sm8x.diff`](patches/01-tonyd2wild-4x3090-sm8x.diff) | Everything that makes the model run on sm_86: MXFP4 experts and INT8 trunk on Marlin, BF16 indexer, 8-bit KV | [tonyd2wild/Mistral5-NemoChonk-Nano-4x-RTX3090](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-4x-RTX3090) at `e892d3a`, unmodified |
| [`02-upstream-prs-and-two-rank-host-allreduce.diff`](patches/02-upstream-prs-and-two-rank-host-allreduce.diff) | Four pull requests, the two-rank all-reduce through host memory, and four lines of this work in `sparse_mqa.py` (MTP metadata) | See [Credits](#credits) |
| [`03-128-streams.diff`](patches/03-128-streams.diff) | This work, below | This repository, building on lulakien's kernels |

Almost everything in the third patch is off unless its variable is set, and `scripts/serve.sh` sets them. Three small changes are always on: the size of a Marlin workspace, an event wait in `spec_decode/utils.py`, and a flag the sampler keeps per request.

- **Exchange through host memory for four ranks** (`sm86_hostar/`): sums, gathers, all-to-all, a streamed version for prefill in which the card on the narrow link uses DMA, 11 BF16 values per 16-byte word, and the choice of the sparse attention's top-k across cards. Extends lulakien's two-rank protocol.
- **4-bit KV cache** (`sparse_mqa_4bit_cache.py`): 288 bytes per token and layer instead of 528. Each group of 16 values picks its scale among 8 candidates.
- **Split context for the sparse attention on sm_86** (`--decode-context-parallel-size 4`): each token's cache is stored once instead of four times. Prompts are read with the cache of their context gathered on every card.
- **Kernels for small batches on sm_86:** dense INT8 and BF16 products (`sm86_skinny.py`, adapted from lulakien's), routed experts for up to 4 tokens (`sm86_moe4.py`), the recurrent layers' prefill (`sm86_gdp.py`), top-k selection (`sm86_select.py`).
- **Less waiting between steps:** each card samples its own requests, routed experts run beside the mixer, and, with MTP only, step metadata is replayed from a CUDA graph.
- A few measuring tools, off by default.

[`tests/`](tests/) has the tests of the third patch: `test_*.py` run without a GPU, and `gpu_*.py` need one or four, with the server stopped. Their comments are in Portuguese. In a shell with `NEMO_HOME` set, from this folder:

```bash
cp -r tests $NEMO_HOME/src/tests_local && cd $NEMO_HOME/src
uv pip install --python $NEMO_HOME/venv/bin/python pytest
for t in tests_local/test_*.py; do CUDA_VISIBLE_DEVICES= PYTHONPATH=. $NEMO_HOME/venv/bin/python -m pytest -q $t; done
PYTHONPATH=. $NEMO_HOME/venv/bin/python tests_local/gpu_junta_kv.py
```

## The video

[`video/record.py`](video/record.py) opens 128 streams at the same time, each with a different prompt, and stores every piece of text with its arrival time. [`video/render.py`](video/render.py) draws that file in real time. The terminals are drawn, not screen-captured, but the texts, their timing, the number of running requests (the server's own counter) and the card readings are all recorded. Tokens per second on screen are counted at the client; the average on the last card is the server's. Grey text is the model's reasoning, white is the answer. Characters missing from the font, such as emoji, are left out. The card names and the pool size are written in the script: change them for another host.

## Credits

- [Mistral AI](https://mistral.ai) for the model and the [vLLM fork](https://github.com/mistral/Mistral5-NemoChonk-Preview), and the [vLLM](https://github.com/vllm-project/vllm) project (Apache-2.0).
- **[@tonyd2wild](https://github.com/tonyd2wild) (Tech2wild)** for the [4× RTX 3090 recipe](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-4x-RTX3090) this starts from (Apache-2.0). `scripts/install.sh` and the engine flags in `scripts/serve.sh` are adapted from theirs too.
- **[@lulakien](https://github.com/lulakien)** for [qwen4-35b-a3b-2x3090](https://github.com/lulakien/qwen4-35b-a3b-2x3090) (Apache-2.0, commit `40e5cb2`): the exchange through host memory (`hostar.py` is theirs with small changes; the four-rank files here extend it) and the small-batch dense kernel, INT8 path included, that `sm86_skinny.py` is adapted from. Added here: four ranks, up to 128 rows, single passes of 64 rows with plans tuned for this model's shapes, and FP32 output for the routers.
- Pull requests in patch 02: [Mistral fork #15](https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/15) by Sifr-Dev, [#21](https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/21) by moritzscheele, [#24](https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/24) by lhl, and [vLLM #75718](https://github.com/vllm-project/vllm/pull/75718) by gitbisector.
- [OpenUncensored](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored) for the weights used in part of the measurements, [Marlin](https://github.com/IST-DASLab/marlin), [Triton](https://github.com/triton-lang/triton), and [GSM8K](https://github.com/openai/grade-school-math) (Cobbe et al., 2021).

The third patch, the scripts and this text were written with an AI assistant (Claude) on my hardware and under my direction.

## License

Apache-2.0, like vLLM and the projects it builds on ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)). The model weights have their own license, from Mistral.
