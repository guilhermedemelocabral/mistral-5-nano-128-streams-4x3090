"""Host-memory exchanges of a two-rank DCP group, over a host all-gather stand-in."""
import threading
from types import SimpleNamespace

import pytest
import torch

from vllm.distributed.device_communicators import cuda_communicator as c


class Host:
    """HostAllReduce's gather contract between two threads: rank-major, dim 0."""

    def __init__(self, shared, rank, cap=1 << 20):
        self.shared, self.rank, self.cap, self.calls = shared, rank, cap, 0

    def eligible_gather(self, x):
        n = x.numel() * x.element_size()
        return x.is_contiguous() and n % 16 == 0 and 0 < n <= self.cap

    def all_gather(self, x):
        self.calls += 1
        self.shared["data"][self.rank] = x
        self.shared["barrier"].wait()
        return torch.cat([self.shared["data"][0], self.shared["data"][1]])


def both(fn, **kw):
    shared = {"barrier": threading.Barrier(2, timeout=5), "data": {}}
    hosts, out = [Host(shared, r, **kw) for r in range(2)], [None, None]

    def run(r):
        out[r] = fn(r, hosts[r])

    ts = [threading.Thread(target=run, args=(r,)) for r in range(2)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    return out, hosts


@pytest.mark.parametrize("dim", [0, 1, -1])
def test_gather_concatenates_ranks_along_the_dim(dim):
    x = [torch.arange(24).view(2, 3, 4) + 100 * r for r in range(2)]
    out, _ = both(lambda r, h: c.host_all_gather(h, x[r], dim))
    want = torch.cat(x, dim=dim)
    assert torch.equal(out[0], want) and torch.equal(out[1], want)
    assert out[0].is_contiguous()


def test_exchange_is_an_all_to_all():
    send = [torch.randn(2, 5, 8, 4).bfloat16() for _ in range(2)]
    recv, hosts = both(lambda r, h: c.host_all_to_all(h, send[r]))
    for r in range(2):
        assert torch.equal(recv[r], torch.stack([send[0][r], send[1][r]]))
        assert hosts[r].calls == 1


def test_large_tensors_are_left_to_nccl():
    out, hosts = both(lambda r, h: (c.host_all_gather(h, torch.zeros(64), 0),
                                    c.host_all_to_all(h, torch.zeros(2, 64))), cap=128)
    assert out == [(None, None), (None, None)] and hosts[0].calls == 0


def test_no_host_buffer_means_nccl():
    assert c.host_all_gather(None, torch.zeros(4), 0) is None
    assert c.host_all_to_all(None, torch.zeros(2, 4)) is None


@pytest.mark.parametrize("name,world,env,want", [
    ("tp:0", 2, {"VLLM_HOST_ALLREDUCE": "1"}, True),
    ("tp:0", 2, {}, False),
    ("tp:0", 4, {"VLLM_HOST_ALLREDUCE": "1"}, True),
    ("tp:0", 16, {"VLLM_HOST_ALLREDUCE": "1"}, False),
    ("dcp:0", 4, {"VLLM_HOST_DCP": "1"}, True),
    ("dcp:0", 2, {"VLLM_HOST_ALLREDUCE": "1"}, False),
    ("dcp:0", 2, {"VLLM_HOST_DCP": "1"}, True),
    ("pp:0", 2, {"VLLM_HOST_ALLREDUCE": "1", "VLLM_HOST_DCP": "1"}, False),
])
def test_which_groups_use_the_host(monkeypatch, name, world, env, want):
    for k in ("VLLM_HOST_ALLREDUCE", "VLLM_HOST_DCP"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    assert c.uses_host_collective(name, world) is want


def test_the_attention_combine_uses_the_host(monkeypatch):
    """The whole a2a combine through the host exchange: each rank gets its own
    heads, weighted by both ranks' LSEs."""
    from types import SimpleNamespace as N

    from vllm.v1.attention.ops import dcp

    B, H, D = 3, 4, 8
    out = [torch.randn(B, 2 * H, D) for _ in range(2)]
    lse = [torch.randn(B, 2 * H) for _ in range(2)]

    def pack(o, l, send, *a, **k):
        for r in range(2):
            send[r, :, :, :D] = o[:, r * H : (r + 1) * H]
            send[r, :, :, D] = l[:, r * H : (r + 1) * H]

    def unpack(recv, o, o_lse, **k):
        w = torch.softmax(recv[..., D], dim=0)[..., None]
        o.copy_((recv[..., :D] * w).sum(0))

    monkeypatch.setattr(dcp, "_dcp_a2a_lse_pack_dim", lambda dtype: 1)
    monkeypatch.setattr(dcp, "_dcp_a2a_pack_send", pack)
    monkeypatch.setattr(dcp, "_dcp_a2a_unpack_combine", unpack)
    got, _ = both(lambda r, h: dcp.dcp_a2a_lse_reduce(
        out[r], lse[r], N(world_size=2, device_communicator=N(host_gather=h))))
    w = torch.softmax(torch.stack(lse), dim=0)[..., None]
    want = (torch.stack(out) * w).sum(0)
    for r in range(2):
        assert torch.allclose(got[r], want[:, r * H : (r + 1) * H])


def test_four_ranks_use_the_group_buffer():
    """Beyond two ranks the host object exchanges all peers' parts itself."""
    class Four:
        rank, world = 1, 4
        def eligible_gather(self, x): return True
        def eligible_exchange(self, x): return x.shape[0] == 4
        def all_gather(self, x): return torch.cat([x + r for r in range(4)])
        def all_to_all(self, x): return x + 7
    x = torch.zeros(2, 3)
    assert torch.equal(c.host_all_gather(Four(), x, 1), torch.cat([x + r for r in range(4)], dim=1))
    assert torch.equal(c.host_all_to_all(Four(), torch.zeros(4, 2)), torch.full((4, 2), 7.0))


@pytest.mark.parametrize("name,env,want", [
    ("tp:0", {"VLLM_HOST_TP_GATHER": "1"}, "VLLM_HOST_TP_GATHER_MAX_BYTES"),
    ("tp:0", {"VLLM_HOST_ALLREDUCE": "1"}, None),
    ("dcp:0", {"VLLM_HOST_DCP": "1"}, "VLLM_HOST_DCP_MAX_BYTES"),
    ("dcp:0", {"VLLM_HOST_TP_GATHER": "1"}, None),
])
def test_which_groups_gather_through_the_host(monkeypatch, name, env, want):
    """The TP group's own gathers (target logits) are a separate opt-in, with their own size limit."""
    for k in ("VLLM_HOST_ALLREDUCE", "VLLM_HOST_DCP", "VLLM_HOST_TP_GATHER"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    assert c.host_gather_limit(name, 4) == want and c.host_gather_limit(name, 1) is None
