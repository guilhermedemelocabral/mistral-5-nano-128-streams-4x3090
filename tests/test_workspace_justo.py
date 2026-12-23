"""BF16 prefill workspace of sparse MQA: sized to what the routing can use."""
from types import SimpleNamespace

import numpy as np
import pytest

from vllm.models.mistral.mistral_large5.nvidia import sparse_mqa as m

M = 1 << 20


def config(dcp=1, max_len=M, batch=4096, heads=8, factor=2):
    return SimpleNamespace(
        attention_config=SimpleNamespace(sparse_mla_prefill_workspace_factor=factor),
        model_config=SimpleNamespace(
            max_model_len=max_len, get_num_attention_heads=lambda parallel: heads
        ),
        parallel_config=SimpleNamespace(decode_context_parallel_size=dcp),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=batch),
    )


def test_default_keeps_the_upstream_size(monkeypatch):
    monkeypatch.delenv("VLLM_SPARSE_MQA_TIGHT_WORKSPACE", raising=False)
    assert m._prefill_workspace_rows(config()) == 2 * M


def test_tight_size_is_the_routing_bound(monkeypatch):
    monkeypatch.setenv("VLLM_SPARSE_MQA_TIGHT_WORKSPACE", "1")
    assert m._prefill_workspace_rows(config()) == 160 * 4096


def test_tight_size_never_exceeds_the_upstream_size(monkeypatch):
    monkeypatch.setenv("VLLM_SPARSE_MQA_TIGHT_WORKSPACE", "1")
    assert m._prefill_workspace_rows(config(max_len=32768)) == 2 * 32768


def test_context_parallelism_reserves_nothing(monkeypatch):
    monkeypatch.setenv("VLLM_SPARSE_MQA_TIGHT_WORKSPACE", "1")
    assert m._prefill_workspace_rows(config(dcp=2)) == 0


@pytest.mark.parametrize("seed", range(20))
def test_routed_contexts_always_fit_the_tight_size(seed, monkeypatch):
    """The claim the size rests on: whatever the batch, the contexts sent to
    the workspace fit it together, so no batch changes route or is split."""
    monkeypatch.setenv("VLLM_SPARSE_MQA_TIGHT_WORKSPACE", "1")
    rows = m._prefill_workspace_rows(config())
    rng = np.random.default_rng(seed)
    for _ in range(500):
        n = int(rng.integers(1, 17))
        cuts = np.sort(rng.integers(0, 4097, n - 1))
        query = np.sort(np.diff(np.concatenate(([0], cuts, [4096]))))
        seq = query + (rng.random(n) ** 4 * (M - 4096)).astype(np.int64)
        short = m.num_fp8_prefills(query, seq, 160)
        assert seq[short:].sum() <= rows
