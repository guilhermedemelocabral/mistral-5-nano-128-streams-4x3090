# Mistral 5 Nano on four 24 GB Ampere cards: 128 requests at the same time

A vLLM recipe that serves [Mistral 5 Nano (NemoChonk 95B-A7B Preview)](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) to **128 requests at once** on 3× RTX 3090 + 1× RTX 3090 Ti, PCIe Gen3, no NVLink and no P2P:

- **2,161 and 2,144 answer tokens/s with 128 requests at once,** in two runs of 90 s with requests ending and new ones arriving all the time, about 17 tokens/s for each request; the median wait for the first token was 0.2 s (version 1.0; in one shorter window at each size, 1.1 wrote as fast).
- **7,430 and 7,424 tokens/s of prompt reading** with version 1.1 (one 12,336-token prompt on an idle server), 24% more than version 1.0 on the same morning.
- **A KV pool of 8.6 million tokens.** One request may use up to 1,048,576 of them.
- GSM8K, all 1,319 questions with 128 at once: **0.974** (one run of version 1.0, on a derivative of the official weights, see below).

It is meant for batch work with many short requests, such as data generation and evaluation.

**Version 1.1 (23 December 2026) reads prompts 23% to 24% faster on an idle server, and 11% faster under a mixed load.** Writing speed came out the same, and so did the comparison with the 8-bit reference: see [Version 1.1](#version-11-each-reading-step-in-two-halves), also for what was not tested. The other tables and the video are from version 1.0. `HALVES=0 scripts/serve.sh` starts the server with the flags and switches of 1.0.

[![128 terminals answering at the same time](video/preview.gif)](https://github.com/guilhermedemelocabral/mistral-5-nano-128-streams-4x3090/releases/download/v1.0/128-streams-1080p.mp4)

128 different prompts at the same time, 62 seconds in real time (version 1.0): [1080p](https://github.com/guilhermedemelocabral/mistral-5-nano-128-streams-4x3090/releases/download/v1.0/128-streams-1080p.mp4), [4K](https://github.com/guilhermedemelocabral/mistral-5-nano-128-streams-4x3090/releases/download/v1.0/128-streams-4k.mp4). The average in it, 2,463 tokens/s, is higher than in the table below because all requests start together and fewer prompts are read in the middle.

Unofficial community work, not affiliated with Mistral AI, NVIDIA or the vLLM project. No weights here.

## Results

This section was measured with version 1.0, except where a row says otherwise. In `bench/closed_loop.py` each client sends its next request as soon as the last one ends. Prompts are short (code, prose, reasoning, file edits), answers are cut at 700 tokens (they average 660 to 700), no prompt is in the prefix cache, and requests end all the time during the window. These are all the runs of the final series, in the order they were made, on the night of 22 to 23 December 2026. Each one waited until other jobs on the host were nearly idle. An earlier series, partly with a busy host, is in [`results/busy-host.json`](results/busy-host.json).

| Requests at once | Answer tokens/s | Prompt tokens/s | Per request | Time between tokens (median) | First token (median / worst) |
|---:|---:|---:|---:|---:|---:|
| 128 | 2,161 | 686 | 16.9 | 50.9 ms | 0.20 / 0.58 s |
| 64 | 1,754 | 614 | 27.5 | 31.6 ms | 0.13 / 0.53 s |
| 128 | 2,144 | 713 | 16.8 | 51.1 ms | 0.20 / 0.58 s |
| 64 | 1,754 | 592 | 27.5 | 31.9 ms | 0.13 / 0.51 s |

With prompts of about 5,000 tokens arriving all the time (64 clients, 400-token answers, nothing cached), it read 5,856 prompt tokens/s and wrote 117 answer tokens/s at the same time; the median wait for the first token was 32.5 s. In that kind of work reading is the limit, and prompts already in the prefix cache skip it. The table and this line come from [`results/this-recipe.json`](results/this-recipe.json). Version 1.1 was measured under a similar load, with shorter prompts and other weights: [below](#version-11-each-reading-step-in-two-halves).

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
| 4-bit, INT4 codes, version 1.0 | 0.00449 | 98.07% | 0.3811 |
| **4-bit, INT4 codes, version 1.1** | **0.00440** | **98.01%** | **0.3814** |

For that it gives 54% more pool (8,815,147 tokens against 5,727,415, both with 64 slots). GSM8K with the 4-bit cache: 0.970, 0.970 and 0.974 (one run each of the 64-slot build, an earlier 128-slot one and version 1.0; the last one ran before a few small fixes to patch 03, after which I repeated the comparison above but not GSM8K, and I did not repeat it with version 1.1 either). Four days earlier, with the 8-bit cache, it gave 0.972, 0.973 and 0.973, but on the official weights and with another layout (2×2, MTP 3), so that is not a clean test of the cache. The sampling error of one run is about 0.5 point: this neither shows nor rules out a small loss.

The conversations are private, so that table cannot be reproduced from here ([`results/kv-4bit-vs-8bit.json`](results/kv-4bit-vs-8bit.json)). Versions 1.0 and 1.1 were measured with 128 slots, the other 4-bit rows with 64 and the 8-bit one with 32 and MTP. `KV_4BIT= scripts/serve.sh` goes back to 8 bits; I did not measure that with 128 slots.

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

This section is about version 1.0; the next one adds to it. With long prompts the cards spend a large part of the time exchanging data. Three changes, measured against the same host, weights and settings without them (`PLAIN=1 scripts/serve.sh`), with the same requests in the same order ([`results/before-after.json`](results/before-after.json)). The version 1.0 numbers were taken just before a last fix to patch 03 that only acts with MTP on, which this recipe does not use; the `PLAIN=1` numbers were taken after it:

| | `PLAIN=1` | Version 1.0 | |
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

## Version 1.1: each reading step in two halves

While the cards exchange data, their compute units mostly wait. vLLM can already run a step as two halves, one computing while the other exchanges (dual batch overlap, with a schedule for the sums of tensor parallelism since [#63483](https://github.com/vllm-project/vllm/pull/63483)), but not in a hybrid model like this one, whose recurrent layers carry a state from token to token. [Patch 04](patches/04-read-prompts-in-two-halves.diff) adds that for steps that read prompts, from 2,048 tokens up.

Versions 1.0 and 1.1 on the same morning, host, port and weights ([`results/two-halves.json`](results/two-halves.json)):

| | 1.0 | 1.1 | |
|---|---:|---:|---:|
| One 12,336-token prompt, idle server, two runs: tokens/s | 5,995 / 5,997 | 7,430 / 7,424 | +24% |
| Eight of them at once, two runs: tokens/s | 6,071 / 6,065 | 7,491 / 7,463 | +23% |
| A step that reads 4,032 tokens of three prompts | 649 ms | 522 ms | -20% |
| 64 clients, 3,607-token prompts, 400-token answers: prompt tokens/s | 5,709 | 6,326 | +11% |
| … median wait for the first token | 23.5 s | 17.9 s | -24% |
| … answer tokens/s | 188 | 309 | noisy |
| 128 clients, short prompts: answer tokens/s | 2,128 | 2,172 | tie |
| 64 clients, short prompts: answer tokens/s | 1,773 | 1,749 | tie |

The rows with clients are one 35 s window each. Another window on 1.0 an hour and a half before, of 40 s, gave 5,449 prompt tokens/s, 238 answer tokens/s and 22.0 s to the first token, so take the wait for the first token and the answer tokens of the long prompts as a direction, not a size. Do not compare them with the tables of version 1.0 above: prompts, windows and weights are different.

**Why less under a mixed load.** Beside 20 or more answers, steps that read two or more prompts went from 5,745 to 6,700 tokens/s; those of 2,048 tokens or more, which are the ones split, from 5,983 to 7,353. But beside running answers a prompt read alone goes in pieces of 1,728 and 1,879 tokens, too small to be split. Those steps still went from 321 to 288 ms and from 357 to 323 ms. Without the INT8 change below they already took 294 and 330 ms, so most of that gain comes from something else, probably the lighter exchange, which I did not isolate.

- **Where the step is cut.** Near its middle, between two prompts or inside one. Inside a prompt the cut falls on the 64-token grid on which the recurrent layers emit their states, and the second half goes on from the state the first one left. Without cuts inside a prompt, a lone prompt gained little (6,230 and 6,237 tokens/s).
- **One pass less over the INT8 layers** (`VLLM_SM86_W8_SCALED_WEIGHT=1`). The scale used to be a pass of its own over every output; it now goes into the weight while that is converted to BF16, and the second half reuses the weight the first one converted. The halves alone gave 7,222 and 7,157 tokens/s with eight prompts; with this, 7,491 and 7,463. The weight is now rounded once, and the output once instead of twice, so results are not bit-identical to 1.0.
- **A lighter streamed exchange:** 4 lanes of 256 rows instead of 8 of 512 (`HOSTSTREAM_LANES`, `HOSTSTREAM_THREADS`), so that fewer blocks stay on the card beside the other half's work. In an early build that only cut between prompts, eight prompts were read at 6,580 and 6,559 tokens/s before and 7,101 after. A run before that one gave 5,518: it was the first reading on that server, first readings were often slow that morning, and the other comparisons leave them out. Not measured with whole steps.
- **Quality.** The comparison of the 4-bit table gives the same distance to the reference as 1.0, with one conversation at a time (KL 0.00440, 98.01% same top-1) and with six (0.00440, 98.06%). The text check was right in 712 of 712 answers (8, 64 and five times 128 at once). An earlier build of the same morning, without the change to the INT8 layers, had one answer of 128 that stopped at its fifth number, and none in five repeats: answers are sampled at temperature 1, so it may be chance, but I cannot prove it. I also compared prompts resumed from the prefix cache with the same prompts read whole, in 18 cases. The mean difference is about the size of the one between two whole readings, above it in two runs of three (KL 0.088 against 0.066; on 1.0, 0.097 against 0.128 and 0.087 against 0.045). The median is above it on 1.1 (0.0020 against 0.0008) and on the build with the halves only (0.0017 against 0.0005), and not clearly on 1.0 (0.0014 against 0.0011, 0.0005 against 0.0016). That is too few cases to tell whether resuming costs something.
- **Not tested with long contexts.** The longest in these comparisons had 24,765 tokens, and speed was measured at 12,336. Above 49,152 tokens the halves use the older route for the cache, which I did not test with them. Below that each half gathers the context of its own prompts, twice for a prompt cut in two, so I expect the gain to shrink as contexts grow; and the rule of 1/64 of the context, above, applies to each half. For long contexts I would use `HALVES=0`: the 939,027-token prompt above ran without halves, although on a build before 1.0.
- **Not with MTP.** Steps that check drafts are not handled. With both on, the server stops at start with "does not support: dual batch overlap with hybrid models": use `HALVES=0`.

These numbers come from my own launcher, on the uncensored derivative of the weights. I rebuilt the tree from the four patches here, compared its code with the one measured (they differ in comments and in the names of some timing marks) and compared what `scripts/serve.sh` starts with what I run (same flags and switches; only the port, the cache folders and vLLM's usage statistics differ). The measured servers also had a profiler loaded but idle and one log line per step. I have **not** yet run version 1.1 from `scripts/install.sh` and `scripts/serve.sh` on the cards, as I did for 1.0: the server was busy with real work when this was published.

Tried for 1.1 and dropped, with eight prompts at once (the first three against 7,222 and 7,157, the last against 7,491 and 7,463):

- 8 lanes of 256 rows in the streamed exchange instead of 4: 6,814 and 6,774.
- DMA on every card instead of only on the one with the narrow link, with 2 lanes of 512 rows and pieces twice as large: 7,063 and 7,024.
- Splitting from 1,024 tokens instead of 2,048: 7,142 and 7,086, and a step that reads 1,728 tokens of one prompt beside 63 answers went from 294 to 361 ms. Another trial switch, for the experts' kernel, was on in that run.
- DMA on every card with two exchanges in flight at once: 7,271 and 7,194, then 7,210 and 7,279 with a second build and pieces twice as large.

## What did not help

- **Splitting the decode step into two overlapped halves** (the same overlap, for steps that only write, `VLLM_HYBRID_DBO=1`). It was ahead in the first seconds of pure decoding, 2,705 against 2,514 tokens/s, and behind in the 20 s windows after the first run of each, about 2,080 against 2,315. The clocks of two cards fell to about 900 MHz in that mode, against 1,590 with the whole step, which fits the 215 W limit; I did not isolate it. It is in the patch, off.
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

**Coming from version 1.0:** `git pull`, move `$NEMO_HOME/src` away, run `scripts/install.sh` again and start the server. The environment and the caches are kept.

- The model name in the API is `mistral5-nano`.
- **`NARROW`** is the rank of the card on the slowest PCIe link (default 1, as on this host). With four equal links set `NARROW=none`, which I have not measured.
- **Watch the power.** This host reset four times in about 22 hours under four-card load, with the cards limited to 230 to 250 W. I then set 215 W and 1600 MHz. The cause was never determined; the power supply is my main suspect. Choose your own limit for your own supply.
- **Keep the host quiet.** The exchange goes through host memory, so other work on the CPUs costs speed. With another job on 29 to 43 of the 56 hardware threads, one 17,000-token prompt was read at 4,684 tokens/s instead of 5,966 (version 1.0). A run of 128 clients during which that job started got 1,997 instead of about 2,150 ([`results/busy-host.json`](results/busy-host.json)).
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
| Weights | official (`mistralai/NemoChonk-Nano-95B-A7B-Preview`) for the speed tables, the comparison with `PLAIN=1`, the text check and the video, all with version 1.0. The 4-bit GSM8K, every number of version 1.1, the 4-bit cache comparison, the 939,027-token prompt and the short windows used [OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored) at `a9a87372`, of the same architecture and size, with its MTP head retuned here (this recipe does not use that head) |
| Sampling | temperature 1 and top_p 1 everywhere. `bench/` and the video send min_p 0.05 per request; GSM8K used the server default, Mistral's 0.005 |
| Dates | Version 1.0: night of 22 to 23 December 2026. Version 1.1: morning of 23 December; the 8-bit GSM8K runs are from 18 December |

Not in `results/`, only seen on the console: the step times outside the Version 1.1 section, µs and kernel comparisons, the card clocks and the 2,705 against 2,514 tokens/s of "What did not help", the speed of the other requests beside the long prompt, disk size and start times. The 2,463 tokens/s of the video come from its recording.

What these numbers do not show: one host, little more than one day, few repetitions. The two final runs at each size differ by under 1%, but earlier 20 s windows of one build differed by 13% or more ([`results/short-windows.json`](results/short-windows.json)). Requests with `min_p` 0 or that ask for logprobs take a slower path for the logits. The earlier GSM8K runs used 8 blocks per exchange; the sums are bit-identical with 32.

## What is in the patches

They apply in order on [mistral/Mistral5-NemoChonk-Preview](https://github.com/mistral/Mistral5-NemoChonk-Preview) at `16916ca8`.

| Patch | Contents | Origin |
|---|---|---|
| [`01-tonyd2wild-4x3090-sm8x.diff`](patches/01-tonyd2wild-4x3090-sm8x.diff) | Everything that makes the model run on sm_86: MXFP4 experts and INT8 trunk on Marlin, BF16 indexer, 8-bit KV | [tonyd2wild/Mistral5-NemoChonk-Nano-4x-RTX3090](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-4x-RTX3090) at `e892d3a`, unmodified |
| [`02-upstream-prs-and-two-rank-host-allreduce.diff`](patches/02-upstream-prs-and-two-rank-host-allreduce.diff) | Four pull requests, the two-rank all-reduce through host memory, and four lines of this work in `sparse_mqa.py` (MTP metadata) | See [Credits](#credits) |
| [`03-128-streams.diff`](patches/03-128-streams.diff) | This work, below | This repository, building on lulakien's kernels |
| [`04-read-prompts-in-two-halves.diff`](patches/04-read-prompts-in-two-halves.diff) | [Version 1.1](#version-11-each-reading-step-in-two-halves). Off by default: the halves need `VLLM_HYBRID_DBO_PREFILL=1` and the `--enable-dbo` flags of `scripts/serve.sh`, the INT8 change `VLLM_SM86_W8_SCALED_WEIGHT=1` | This repository, on vLLM's dual batch overlap |

Almost everything in the third patch is off unless its variable is set, and `scripts/serve.sh` sets them. Three small changes are always on: the size of a Marlin workspace, an event wait in `spec_decode/utils.py`, and a flag the sampler keeps per request.

- **Exchange through host memory for four ranks** (`sm86_hostar/`): sums, gathers, all-to-all, a streamed version for prefill in which the card on the narrow link uses DMA, 11 BF16 values per 16-byte word, and the choice of the sparse attention's top-k across cards. Extends lulakien's two-rank protocol.
- **4-bit KV cache** (`sparse_mqa_4bit_cache.py`): 288 bytes per token and layer instead of 528. Each group of 16 values picks its scale among 8 candidates.
- **Split context for the sparse attention on sm_86** (`--decode-context-parallel-size 4`): each token's cache is stored once instead of four times. Prompts are read with the cache of their context gathered on every card.
- **Kernels for small batches on sm_86:** dense INT8 and BF16 products (`sm86_skinny.py`, adapted from lulakien's), routed experts for up to 4 tokens (`sm86_moe4.py`), the recurrent layers' prefill (`sm86_gdp.py`), top-k selection (`sm86_select.py`).
- **Less waiting between steps:** each card samples its own requests, routed experts run beside the mixer, and, with MTP only, step metadata is replayed from a CUDA graph.
- A few measuring tools, off by default.

[`tests/`](tests/) has the tests of the third and fourth patches: `test_*.py` run without a GPU, and `gpu_*.py` need one or four, with the server stopped. Their comments are in Portuguese. In a shell with `NEMO_HOME` set, from this folder:

```bash
cp -r tests $NEMO_HOME/src/tests_local && cd $NEMO_HOME/src
uv pip install --python $NEMO_HOME/venv/bin/python pytest
for t in tests_local/test_*.py; do CUDA_VISIBLE_DEVICES= PYTHONPATH=. $NEMO_HOME/venv/bin/python -m pytest -q $t; done
PYTHONPATH=. $NEMO_HOME/venv/bin/python tests_local/gpu_junta_kv.py
```

## The video

[`video/record.py`](video/record.py) opens 128 streams at the same time, each with a different prompt, and stores every piece of text with its arrival time. [`video/render.py`](video/render.py) draws that file in real time. The terminals are drawn, not screen-captured, but the texts, their timing, the number of running requests (the server's own counter) and the card readings are all recorded. Tokens per second on screen are counted at the client; the average on the last card is the server's. Grey text is the model's reasoning, white is the answer. Characters missing from the font, such as emoji, are left out. The card names and the pool size are written in the script: change them for another host.

## Credits

- [Mistral AI](https://mistral.ai) for the model and the [vLLM fork](https://github.com/mistral/Mistral5-NemoChonk-Preview), and the [vLLM](https://github.com/vllm-project/vllm) project (Apache-2.0). Version 1.1 builds on its dual batch overlap, in particular on the schedule for tensor parallelism by benenzhu ([#63483](https://github.com/vllm-project/vllm/pull/63483)).
- **[@tonyd2wild](https://github.com/tonyd2wild) (Tech2wild)** for the [4× RTX 3090 recipe](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-4x-RTX3090) this starts from (Apache-2.0). `scripts/install.sh` and the engine flags in `scripts/serve.sh` are adapted from theirs too.
- **[@lulakien](https://github.com/lulakien)** for [qwen4-35b-a3b-2x3090](https://github.com/lulakien/qwen4-35b-a3b-2x3090) (Apache-2.0, commit `40e5cb2`): the exchange through host memory (`hostar.py` is theirs with small changes; the four-rank files here extend it) and the small-batch dense kernel, INT8 path included, that `sm86_skinny.py` is adapted from. Added here: four ranks, up to 128 rows, single passes of 64 rows with plans tuned for this model's shapes, and FP32 output for the routers.
- Pull requests in patch 02: [Mistral fork #15](https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/15) by Sifr-Dev, [#21](https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/21) by moritzscheele, [#24](https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/24) by lhl, and [vLLM #75718](https://github.com/vllm-project/vllm/pull/75718) by gitbisector.
- [OpenUncensored](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored) for the weights used in part of the measurements, [Marlin](https://github.com/IST-DASLab/marlin), [Triton](https://github.com/triton-lang/triton), and [GSM8K](https://github.com/openai/grade-school-math) (Cobbe et al., 2021).

The third and fourth patches, the scripts and this text were written with an AI assistant (Claude) on my hardware and under my direction.

## License

Apache-2.0, like vLLM and the projects it builds on ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)). The model weights have their own license, from Mistral.
