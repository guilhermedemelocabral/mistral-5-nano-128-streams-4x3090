"""Mixer and routed-expert outputs summed over the TP group in one exchange."""
from types import SimpleNamespace as N

import pytest
import torch
from torch import nn

from vllm.models.mistral.mistral_large5.nvidia import merged_reduce as m
from vllm.models.mistral.mistral_large5.nvidia import model as ml5
from vllm.models.mistral.mistral_large5.nvidia import moe as ml5_moe
from vllm.models.mistral.mistral_large5.nvidia import wide_residual as wr


class Peer:
    """Stands in for the other rank: adds a fixed function of the input."""

    def __init__(self):
        self.shapes = []

    def __call__(self, x):
        self.shapes.append(tuple(x.shape))
        return x + x * 0.5


@pytest.fixture(autouse=True)
def config():
    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config

    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig("cpu"))):
        yield


@pytest.fixture
def peer(monkeypatch):
    p = Peer()
    for mod in (m, ml5, ml5_moe, wr):
        monkeypatch.setattr(mod, "tensor_model_parallel_all_reduce", p, raising=False)
    return p


def test_one_exchange_and_the_same_values(peer):
    a, b = torch.randn(3, 16, dtype=torch.bfloat16), torch.randn(3, 4, dtype=torch.bfloat16)
    x, y = m.reduce_together(a, b)
    assert peer.shapes == [(3 * 5, 4)]
    assert torch.equal(x, a + a * 0.5) and torch.equal(y, b + b * 0.5)
    assert x.is_contiguous() and y.is_contiguous()
    # Both are views of the reduced buffer: nothing is copied after the exchange.
    assert x.untyped_storage().data_ptr() == y.untyped_storage().data_ptr()


def test_rows_of_equal_width_stay_rows(peer, monkeypatch):
    # A packed exchange starts a new word at each row, so it has to see the rows.
    monkeypatch.setattr(m, "MAX_BYTES", 1 << 20)
    a, b = torch.randn(3, 16), torch.randn(3, 16)
    x, y = m.reduce_together(a, b)
    assert peer.shapes == [(6, 16)]
    assert torch.equal(x, a * 1.5) and torch.equal(y, b * 1.5)


def test_large_batches_keep_separate_exchanges(peer):
    n = m.MAX_BYTES // (20 * 2) + 1
    x, y = m.reduce_together(torch.ones(n, 16, dtype=torch.bfloat16), torch.ones(n, 4, dtype=torch.bfloat16))
    assert peer.shapes == [(n, 16), (n, 4)] and x[0, 0] == y[0, 0] == 1.5


order = []


def block(dim=16, latent=4, streams=3):
    """The real block and MoE forwards around small CPU layers."""
    torch.manual_seed(0)

    class Lin(nn.Linear):
        def __init__(self, i, o):
            super().__init__(i, o, bias=False)

        def forward(self, x):
            return super().forward(x), None

    class Experts(nn.Module):
        """Reduces its own output unless told to skip, as the runner does."""

        def __init__(self):
            super().__init__()
            self.w = nn.Linear(latent, latent, bias=False)
            self.moe_config = N(skip_final_all_reduce=False)

        def forward(self, x, logits):
            out = self.w(x) * logits.sigmoid().sum(-1, keepdim=True)
            return out if self.moe_config.skip_final_all_reduce else ml5_moe.tensor_model_parallel_all_reduce(out)

    class Mixer(nn.Module):
        def __init__(self):
            super().__init__()
            self.f, self.o_proj, self.indexer = nn.Linear(dim, dim, bias=False), N(reduce_results=True), None
            self.qkv_proj = self.f

        def forward(self, x, normed_hidden_states=None):
            order.append("mixer")
            y = self.f(x)
            return ml5.tensor_model_parallel_all_reduce(y) if self.o_proj.reduce_results else y

    class Shared(nn.Module):
        def __init__(self):
            super().__init__()
            self.w1, self.w2 = nn.Linear(dim, dim, bias=False), N(reduce_results=True)

        def forward(self, x):
            order.append("shared")
            y = self.w1(x).relu()
            return ml5.tensor_model_parallel_all_reduce(y) if self.w2.reduce_results else y

    norm = lambda d: wr_norm(d)
    moe = ml5_moe.MistralLatentMoE.__new__(ml5_moe.MistralLatentMoE)
    nn.Module.__init__(moe)
    moe.shortcut_wide_residual, moe.shortcut_norm = wr.WideResidualReadout(streams), norm(dim)
    moe.gate, moe.routed_expert_down_proj, moe.routed_expert_up_proj = Lin(dim, 8), Lin(dim, latent), Lin(latent, dim)
    moe.routed_expert_norm, moe.experts, moe.shared_experts, moe.latent_size = norm(latent), Experts(), Shared(), latent
    b = ml5.MistralLarge5DecoderLayer.__new__(ml5.MistralLarge5DecoderLayer)
    nn.Module.__init__(b)
    b.hidden_size, b.fuse_wide_ar, b.routed_moe_overlap, b.next_wide_reads = dim, False, None, None
    b.input_layernorm, b.post_attention_layernorm = norm(dim), norm(dim)
    b.attention_wide_residual, b.ffn_wide_residual = (wr.WideResidualConnection(streams, 0.1) for _ in range(2))
    b.self_attn, b.mlp = Mixer(), moe
    for p in b.parameters():
        nn.init.normal_(p, std=0.3)
    return b


def wr_norm(d):
    from vllm.model_executor.layers.layernorm import RMSNorm

    return RMSNorm(d, eps=1e-5)


def test_moe_block_drops_one_of_three_exchanges(peer):
    b, x = block(), torch.randn(2, 48)
    with torch.no_grad():
        want, _ = b(torch.arange(2), x.clone())
        assert len(peer.shapes) == 3
        peer.shapes.clear()
        b.merge_routed_reduce()
        got, _ = b(torch.arange(2), x.clone())
    assert peer.shapes == [(2 * 5, 4), (2, 16)]
    assert torch.equal(got, want)


class Side:
    """A side branch that runs nothing until the join, so an early read would fail."""

    def __init__(self, fits, late=False):
        self.fits, self.late = lambda *a: fits, lambda n: late

    def start(self, fn, held):
        order.append("fork")
        self.fn = fn

    def join(self):
        order.append("join")
        return self.fn()


@pytest.mark.parametrize("fits", [True, False])
def test_experts_run_beside_the_mixer_and_reduce_with_the_shared_ones(peer, fits):
    b, x = block(), torch.randn(2, 48)
    with torch.no_grad():
        want, _ = b(torch.arange(2), x.clone())
        peer.shapes.clear(), order.clear()
        b.merge_routed_reduce(Side(fits))
        got, _ = b(torch.arange(2), x.clone())
    if fits:
        assert order == ["fork", "mixer", "shared", "join"]
        assert peer.shapes == [(2, 16), (2 * 5, 4)]
    else:  # as without a side branch
        assert order == ["mixer", "shared"]
        assert peer.shapes == [(2 * 5, 4), (2, 16)]
    assert torch.equal(got, want)


def test_experts_of_a_large_step_start_when_the_mixer_only_waits_for_its_exchange(peer):
    b, x = block(), torch.randn(2, 48)
    with torch.no_grad():
        want, _ = b(torch.arange(2), x.clone())
        peer.shapes.clear(), order.clear()
        b.merge_routed_reduce(Side(True, late=True))
        got, _ = b(torch.arange(2), x.clone())
    assert order == ["mixer", "fork", "shared", "join"]
    assert peer.shapes == [(2, 16), (2 * 5, 4)] and torch.equal(got, want)


def test_side_branch_needs_a_stream_and_its_own_scratch(monkeypatch):
    from vllm.models.mistral.mistral_large5.nvidia import side_branch as sb

    side, gpu = sb.SideBranch(), N(is_cuda=True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert not side.fits(2, N(is_cuda=False))
    assert side.fits(2, gpu) and side.fits(sb.MAX_LANE_TOKENS, gpu)
    # Above that the experts use the common scratch, and start only after the mixer is done with it.
    assert side.fits(4096, gpu) and side.late(4096) and not side.late(sb.MAX_LANE_TOKENS)
    # A capture that ends inside the block cannot hold a fork and its join.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    for whole in (True, False):
        monkeypatch.setattr(sb, "_captures_whole_forward", lambda: whole)
        assert side.fits(2, gpu) is whole and not side.fits(4096, gpu)


def test_halves_of_a_step_run_the_experts_between_the_two_exchanges(peer, monkeypatch):
    """With microbatches each exchange overlaps the other half's compute, so both need some: mixer before the first, experts before the second."""
    from vllm.models.mistral.mistral_large5.nvidia import side_branch as sb

    b, x = block(), torch.randn(2, 48)
    troca = lambda y, p=peer: (order.append("troca"), p(y))[1]
    for mod in (m, ml5):
        monkeypatch.setattr(mod, "tensor_model_parallel_all_reduce", troca)
    monkeypatch.setattr(b.mlp.experts.w, "forward", lambda y, w=b.mlp.experts.w.weight: (order.append("experts"), y @ w.t())[1])
    with torch.no_grad():
        want, _ = b(torch.arange(2), x.clone())
        b.merge_routed_reduce(Side(True))
        monkeypatch.setattr(sb, "dbo_enabled", lambda: True)
        peer.shapes.clear(), order.clear()
        got, _ = b(torch.arange(2), x.clone())
    assert order == ["mixer", "troca", "experts", "shared", "troca"]
    assert peer.shapes == [(2, 16), (2 * 5, 4)] and torch.equal(got, want)
