"""One GPU, no server: the real SM8x kernels with the KV split between two simulated ranks must give the
single-rank top-k. Also the pack/select kernels against their torch reference. ~30 s after the imports."""
import sys, time
from types import SimpleNamespace

import torch

from vllm.model_executor.kernels.attention.dsa import dcp_indexer_rocm as cand
from vllm.model_executor.layers import sparse_attn_indexer_sm8x as s

if not torch.cuda.is_available():
    sys.exit("sem placa: nada a testar")
dev, D, H, K = torch.device("cuda:0"), 128, 4, 2048
from vllm.v1.worker.workspace import init_workspace_manager

init_workspace_manager(dev)
g = torch.Generator(dev).manual_seed(7)
bad = 0


def check(name, ok, extra=""):
    global bad
    bad += not ok
    print(("ok    " if ok else "FALHA ") + name, extra, flush=True)


def decode(lens, rank, world, interleave, keys, q, w):
    """`_decode_topk`'s kernels on one rank's shard; returns the packed candidates (or the top-k alone)."""
    own = (torch.arange(keys.shape[0], device=dev) // interleave) % world == rank
    mine = keys[own]
    page = 128
    pages = (mine.shape[0] + page - 1) // page
    order = torch.randperm(pages, generator=g, device=dev)
    cache = torch.zeros(pages, page, D + 4, dtype=torch.uint8, device=dev)
    padded = torch.zeros(pages * page, D + 4, dtype=torch.uint8, device=dev)
    padded[: mine.shape[0]] = mine
    cache[order] = padded.view(pages, page, D + 4)
    table = order.int()[None].repeat(len(lens), 1)
    ends = torch.tensor([int(own[:n].sum()) for n in lens], dtype=torch.int32, device=dev)
    width = max(64, (int(ends.max()) + 63) // 64 * 64)
    logits = s.int8_paged_mqa_logits(q, w, cache, table, ends, width, s._num_sms(dev))
    from vllm.model_executor.layers.indexer_topk import get_indexer_topk

    out = torch.full((len(lens), K), -1, dtype=torch.int32, device=dev)
    get_indexer_topk("auto")(logits, ends, 1, out, K, width)
    return out if world == 1 else (logits, out)


class Pair:
    """Both ranks in one process: the first pass records the scores."""

    def __init__(self):
        self.seen = {}

    def group(self, rank):
        def all_gather(x, dim):
            self.seen[rank] = x.clone()
            return torch.cat([self.seen.get(r, x) for r in range(2)])

        return SimpleNamespace(all_gather=all_gather)


def light(shards, interleave, starts=None):
    pair, out = Pair(), None
    for _ in range(2):
        out = [idx.clone() for _, idx in shards]
        for r in range(2):
            s._keep_own_candidates(shards[r][0], out[r], s.DcpShard(r, 2, interleave), starts, pair.group(r))
    return out, pair.seen


for n in (1, 3, 5000, 60000, 400000):
    lens = [max(1, n - 1), n]
    raw = torch.randint(-127, 128, (n, D), generator=g, device=dev, dtype=torch.int8)
    scale = torch.rand(n, 1, generator=g, device=dev) * 0.02 + 0.001
    keys = torch.cat([raw.view(torch.uint8), scale.contiguous().view(torch.uint8).view(n, 4)], dim=1)
    q = torch.randn(2, H, D, generator=g, device=dev).bfloat16()
    w = torch.rand(2, H, generator=g, device=dev)
    want = decode(lens, 0, 1, 1, keys, q, w).sort(dim=1).values
    for interleave in (1, 64):
        shards = [decode(lens, r, 2, interleave, keys, q, w) for r in range(2)]
        out, seen = light(shards, interleave)
        got = torch.cat(out, dim=1).sort(dim=1).values[:, K:]
        for r in range(2):
            ref = s.dcp_keep_mask_reference(seen[r], seen[1 - r], r, K)
            check(f"  núcleo x referência, placa {r}", torch.equal(out[r] >= 0, ref))
        # Equal scores may swap at the cut; count the positions that differ.
        diff = sum(len(set(a) ^ set(b)) for a, b in zip(got.tolist(), want.tolist()))
        check(f"decode n={n} interleave={interleave}", diff <= 2, f"posições diferentes: {diff}")

# Ties and short lists: the cut falls inside a run of equal scores.
for interleave in (1, 64):
    logits = [(torch.randn(500, 6000, generator=g, device=dev) * 4).round() / 4 for _ in range(2)]
    idx = [lg.topk(K).indices.int() for lg in logits]
    idx[0][:100, 300:] = -1
    idx[1][50:150, 900:] = -1
    out, seen = light(list(zip(logits, idx)), interleave)
    for r in range(2):
        ref = s.dcp_keep_mask_reference(seen[r], seen[1 - r], r, K)
        check(f"empates interleave={interleave} placa {r}", torch.equal(out[r] >= 0, ref))

for rows in (2, 1024):
    logits = torch.randn(rows, 32768, device=dev)
    idx = logits.topk(K).indices.int()
    grp = SimpleNamespace(all_gather=lambda x, dim: torch.cat([x, x]))
    old = lambda: cand.select_dcp_candidates(cand.pack_dcp_candidates(logits, idx, 0, 2, 1).repeat(1, 2), idx.clone())  # noqa: E731
    new = lambda: s._keep_own_candidates(logits, idx.clone(), s.DcpShard(0, 2, 1), None, grp)  # noqa: E731
    for name, fn in (("antiga", old), ("leve", new)):
        [fn() for _ in range(3)]
        torch.cuda.synchronize(); t = time.time()
        [fn() for _ in range(20)]
        torch.cuda.synchronize()
        print(f"junção {name}, {rows} linhas: {(time.time() - t) / 20 * 1e6:.0f} us", flush=True)
sys.exit(1 if bad else 0)
