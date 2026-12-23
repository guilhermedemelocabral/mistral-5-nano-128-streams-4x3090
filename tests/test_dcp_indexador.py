"""Context parallelism in the SM8x indexer: two ranks (threads), each with half
of the keys, must pick the same top-k as one rank with all of them."""
import threading
from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.kernels.attention.dsa import dcp_indexer_rocm as cand
from vllm.model_executor.layers import indexer_topk
from vllm.model_executor.layers import sparse_attn_indexer_sm8x as s
from vllm.v1.attention.backends.mla import indexer as mla
from vllm.v1.worker import workspace as ws

H, D, K = 4, 128, 8
INVALID = torch.iinfo(torch.int64).min


class Group:
    """All-gather between two threads; a rank that does not show up breaks it."""

    def __init__(self):
        self.barrier, self.data, self.calls = threading.Barrier(2, timeout=5), {}, [0, 0]

    def rank(self, r):
        def all_gather(x, dim):
            self.calls[r] += 1
            self.data[r] = x
            self.barrier.wait()
            out = torch.cat([self.data[0], self.data[1]], dim=dim)
            self.barrier.wait()
            return out

        return SimpleNamespace(all_gather=all_gather, world_size=2)


# Torch references of the GPU kernels.
def ref_logits(q, w, k, ks, ke):
    score = (torch.einsum("thd,nd->thn", q.float(), k.float()).clamp(min=0) * w[..., None]).sum(1)
    n = torch.arange(k.shape[0])
    return score.masked_fill((n < ks[:, None]) | (n >= ke[:, None]), float("-inf"))


def ref_topk(logits, ks, out):
    out.fill_(-1)
    for r in range(logits.shape[0]):
        n = min(K, int((logits[r] > float("-inf")).sum()))
        if n:
            out[r, :n] = (logits[r].topk(n).indices - ks[r]).int()


def ref_pack(logits, idx, rank, world, interleave, row_starts=None):
    if logits.shape[1] == 0:  # as the kernel's wrapper does
        return torch.full_like(idx, INVALID, dtype=torch.int64)
    col = idx.long() + (0 if row_starts is None else row_starts[:, None].long())
    valid = idx >= 0
    score = logits.gather(1, col.clamp(0, logits.shape[1] - 1))
    bits = score.view(torch.int32).long()
    order = torch.where(bits < 0, ~bits, bits ^ 0x80000000) - 0x80000000
    i = idx.long()
    gid = (i // interleave * world + rank) * interleave + i % interleave
    return torch.where(valid, (order << 32) | (0xFFFFFFFF - gid), INVALID)


def ref_keep(logits, idx, dcp, row_starts, group):
    """Torch stand-in of the score exchange's kernels."""
    col = idx.long() + (0 if row_starts is None else row_starts[:, None].long())
    own = torch.full(idx.shape, float("-inf"))
    if logits.shape[1]:
        own = logits.gather(1, col.clamp(0, logits.shape[1] - 1)).masked_fill(idx < 0, float("-inf"))
    peer = group.all_gather(own, dim=0).view(2, *own.shape)[1 - dcp.rank]
    keep = s.dcp_keep_mask_reference(own, peer, dcp.rank, idx.shape[1])
    i = idx.long()
    pos = (i // dcp.interleave * 2 + dcp.rank) * dcp.interleave + i % dcp.interleave
    idx.copy_(torch.where(keep, pos, -1).int())


def union(out):
    """The ranks' disjoint shares put together, as one rank's sorted top-k."""
    a, b = out
    assert not ((a >= 0).sum(1) + (b >= 0).sum(1) > K).any()
    return torch.cat([a, b], dim=1).sort(dim=1).values[:, K:]


def ref_select(gathered, out):
    keys = gathered.topk(out.shape[1], dim=-1).values
    out.copy_(torch.where(keys != INVALID, 0xFFFFFFFF - (keys & 0xFFFFFFFF), -1).int())


@pytest.fixture
def cpu(monkeypatch):
    local = threading.local()

    def gather(cache, out, block_table, cu, num_reqs, max_k):
        out.copy_(cache)

    topk = SimpleNamespace(forward_prefill=lambda lg, ks, ke, out, k: ref_topk(lg, ks, out))

    def decode_topk(lg, ends, n, out, k, m):
        ref_topk(lg, torch.zeros(lg.shape[0], dtype=torch.int32), out)

    class Backend:
        forward_prefill = staticmethod(topk.forward_prefill)
        __call__ = staticmethod(decode_topk)

    monkeypatch.setattr(s, "bf16_index_k_gather", gather)
    monkeypatch.setattr(s, "bf16_mqa_logits", ref_logits)
    monkeypatch.setattr(indexer_topk, "get_indexer_topk", lambda b: Backend())
    monkeypatch.setattr(ws, "current_workspace_manager", lambda: SimpleNamespace(
        get_simultaneous=lambda *spec: [torch.empty(shape, dtype=d) for shape, d in spec]))
    monkeypatch.setattr(s, "_keep_own_candidates", ref_keep)
    monkeypatch.setattr(cand, "pack_dcp_candidates", ref_pack)
    monkeypatch.setattr(cand, "select_dcp_candidates", ref_select)
    monkeypatch.setattr(s, "get_dcp_group", lambda: local.group, raising=False)
    monkeypatch.setattr(s, "_num_sms", lambda device: 1)
    return local


def two_ranks(local, fn):
    group, out, err = Group(), [None, None], []

    def run(r):
        local.group = group.rank(r)
        try:
            out[r] = fn(r)
        except Exception as e:  # noqa: BLE001
            err.append(e)
            group.barrier.abort()

    threads = [threading.Thread(target=run, args=(r,)) for r in range(2)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    if err:
        raise err[0]
    return out, group


def owned(pos, rank, world, interleave):
    return (pos // interleave) % world == rank


def prefill_case(seqs, query, rank, world, interleave, seed=0):
    g = torch.Generator().manual_seed(seed)
    keys = [torch.randn(n, D, generator=g).bfloat16() for n in seqs]
    tokens = sum(query)
    q = torch.randn(tokens, H, D, generator=g).bfloat16()
    w = torch.rand(tokens, H, generator=g)
    counts = lambda n, r: sum(owned(p, r, world, interleave) for p in range(n))  # noqa: E731
    mine, ks, ke, base = [], [], [], 0
    for n, nq, key in zip(seqs, query, keys):
        mine.append(key[[owned(p, rank, world, interleave) for p in range(n)]])
        for t in range(nq):
            ks.append(base)
            ke.append(base + counts(n - nq + t + 1, rank))
        base += counts(n, rank)
    chunk = SimpleNamespace(
        pcp_deinterleave_idx=None, local_total_seq_lens=base, skip_kv_gather=False,
        max_local_total_seq_lens=max(sum(counts(n, r) for n in seqs) for r in range(world)),
        local_cu_seq_lens=torch.zeros(1), block_table=None, num_reqs=len(seqs),
        max_seqlen_k=max(seqs), token_start=0, token_end=tokens,
        cu_seqlen_ks=torch.tensor(ks, dtype=torch.int32),
        cu_seqlen_ke=torch.tensor(ke, dtype=torch.int32))
    meta = SimpleNamespace(prefill=SimpleNamespace(shardq_gather_indices=None, chunks=[chunk]))
    return meta, torch.cat(mine), q, w


def run_prefill(seqs, query, rank, world, interleave):
    meta, cache, q, w = prefill_case(seqs, query, rank, world, interleave)
    out = torch.full((q.shape[0], K), -7, dtype=torch.int32)
    extra = {"dcp": s.DcpShard(rank, world, interleave)} if world > 1 else {}
    s._prefill_topk(meta, cache, q, w, K, out, "auto", **extra)
    return out.sort(dim=1).values


@pytest.mark.parametrize("interleave", [1, 4])
@pytest.mark.parametrize("seqs,query", [([300], [40]), ([1, 3, 90], [1, 2, 30]), ([5, 200], [5, 9])])
def test_prefill_matches_a_single_rank(cpu, seqs, query, interleave):
    want = run_prefill(seqs, query, 0, 1, 1)
    out, _ = two_ranks(cpu, lambda r: run_prefill(seqs, query, r, 2, interleave))
    assert torch.equal(union(out), want)


def test_a_rank_without_keys_still_joins_the_exchange(cpu):
    """A one-token prompt lives on rank 0 only; rank 1 must not skip the gather."""
    out, group = two_ranks(cpu, lambda r: run_prefill([1], [1], r, 2, 1))
    assert group.calls == [1, 1]
    assert union(out).max() == 0 and out[1].max() == -1


def test_ranks_split_the_rows_alike(cpu, monkeypatch):
    """The row step follows the logits budget; ranks with different key counts
    must still take the same number of steps."""
    monkeypatch.setattr(mla, "dense_logits_rows", lambda n: max(1, 60 // n))
    want = run_prefill([21], [13], 0, 1, 1)
    out, group = two_ranks(cpu, lambda r: run_prefill([21], [13], r, 2, 1))
    assert group.calls[0] == group.calls[1] > 1
    assert torch.equal(union(out), want)


def test_large_steps_exchange_in_bounded_slices(cpu, monkeypatch):
    monkeypatch.setattr(s, "_DCP_MERGE_ROWS", 16, raising=False)
    want = run_prefill([300], [40], 0, 1, 1)
    out, group = two_ranks(cpu, lambda r: run_prefill([300], [40], r, 2, 1))
    assert group.calls == [3, 3]
    assert torch.equal(union(out), want)


def test_decode_scores_local_rows_and_returns_global_positions(cpu, monkeypatch):
    lens, widths = [1, 2, 77], []
    g = torch.Generator().manual_seed(3)
    keys = torch.randn(80, D, generator=g).bfloat16()
    q, w = torch.randn(3, H, D, generator=g).bfloat16(), torch.rand(3, H, generator=g)

    def paged(q, w, cache, block_table, ends, width, sms):
        widths.append(width)
        n = min(width, cache.shape[0])
        out = torch.full((q.shape[0], width), float("-inf"))
        out[:, :n] = ref_logits(q, w, cache[:n], torch.zeros_like(ends), ends)
        return out

    monkeypatch.setattr(s, "bf16_paged_mqa_logits", paged)

    def run(rank, world):
        ends = torch.tensor([sum(owned(p, rank, world, 1) for p in range(n)) for n in lens], dtype=torch.int32)
        decode = SimpleNamespace(
            global_seq_lens=torch.tensor(lens, dtype=torch.int32) if world > 1 else None,
            requires_padding=False, seq_lens=ends[:, None], block_table=torch.zeros(3, 2, dtype=torch.int32))
        meta = SimpleNamespace(decode=decode, num_decode_tokens=3, max_seq_len=1 << 20)
        out = torch.full((3, K), -7, dtype=torch.int32)
        extra = {"dcp": s.DcpShard(rank, world, 1)} if world > 1 else {}
        s._decode_topk(meta, keys[rank::world], q, w, K, 1 << 20, out, "auto", **extra)
        return out.sort(dim=1).values

    want = run(0, 1)
    out, _ = two_ranks(cpu, lambda r: run(r, 2))
    assert torch.equal(union(out), want)
    assert widths == [1 << 20, 1 << 19, 1 << 19]
