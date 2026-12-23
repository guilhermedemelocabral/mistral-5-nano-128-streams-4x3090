"""Score-only candidate exchange: each rank keeps its own candidates of the
global top-k. Compared with the exact (score, position) merge."""
import pytest
import torch

from vllm.model_executor.layers import sparse_attn_indexer_sm8x as s

K = 64


def lists(rows, seed, ties=False, short=False):
    g = torch.Generator().manual_seed(seed)
    score = torch.randn(rows, 2, K, generator=g) * 10 ** torch.randint(-3, 4, (rows, 1, 1), generator=g)
    if ties:
        score = (score * 2).round() / 2
    if short:
        n = torch.randint(0, K + 1, (rows, 2, 1), generator=g)
        score = score.masked_fill(torch.arange(K) >= n, float("-inf"))
    return score


def kept(score, rank):
    return s.dcp_keep_mask_reference(score[:, rank], score[:, 1 - rank], rank, K)


@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize("short", [False, True])
@pytest.mark.parametrize("seed", range(6))
def test_ranks_keep_the_global_topk_between_them(seed, ties, short):
    score = lists(40, seed, ties, short)
    mask = torch.stack([kept(score, 0), kept(score, 1)], dim=1)
    valid = score > float("-inf")
    assert not (mask & ~valid).any()
    want = valid.flatten(1).sum(1).clamp(max=K)
    assert torch.equal(mask.flatten(1).sum(1), want)  # exactly k, or all there are
    for r in range(score.shape[0]):
        inside = score[r][mask[r]]
        outside = score[r][valid[r] & ~mask[r]]
        if len(outside):
            assert inside.min() >= outside.max()
