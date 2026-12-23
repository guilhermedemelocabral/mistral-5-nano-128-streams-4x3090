"""Batch-sharded sampling for ML5: local logits stay in the head's own dtype and rows travel through host memory."""
import threading
from types import SimpleNamespace as N

import pytest
import torch

from vllm.distributed.device_communicators import cuda_communicator as c
from vllm.models.mistral.mistral_large5.nvidia import model as ml5
from vllm.v1.worker.gpu.sample import batch_shard as b


class Host:
    """HostGroupN's row exchange between threads."""

    def __init__(self, shared, rank, world, cap=1 << 20):
        self.shared, self.rank, self.world, self.cap, self.calls = shared, rank, world, cap, 0

    def eligible_gather(self, x):
        return x.is_contiguous() and 0 < x.nbytes <= self.cap

    def eligible_rows(self, x):
        return self.eligible_gather(x) and x[0].nbytes % 16 == 0

    def exchange_rows(self, x, splits):
        self.calls += 1
        self.shared["data"][self.rank] = x
        self.shared["barrier"].wait()
        lo = sum(splits[: self.rank])
        return torch.cat([self.shared["data"][r][lo : lo + splits[self.rank]] for r in range(self.world)], -1)


def test_rows_go_to_their_owner_through_host_memory(monkeypatch):
    world, splits = 4, [2, 1, 0, 2]
    shards = [torch.randn(5, 16).bfloat16() for _ in range(world)]
    shared, out = {"barrier": threading.Barrier(world, timeout=5), "data": {}}, [None] * world
    hosts = [Host(shared, r, world) for r in range(world)]
    local = threading.local()
    monkeypatch.setattr(b, "get_tp_group", lambda: N(device_communicator=N(host_gather=local.host, pynccl_comm=None)))

    def run(r):
        local.host = hosts[r]
        out[r] = b.all_to_all_vocab_shards(shards[r], splits, splits[r])

    ts = [threading.Thread(target=run, args=(r,)) for r in range(world)]
    [t.start() for t in ts], [t.join() for t in ts]
    full, start = torch.cat(shards, -1), 0
    for r in range(world):
        assert torch.equal(out[r], full[start : start + splits[r]]) and hosts[r].calls == 1
        start += splits[r]


@pytest.mark.parametrize("cap,width", [(64, 16), (1 << 20, 4)])
def test_too_large_or_unaligned_rows_are_left_to_nccl(cap, width):
    host = Host(None, 0, 4, cap)
    assert c.host_exchange_rows(host, torch.zeros(4, width, dtype=torch.bfloat16), [1, 1, 1, 1]) is None
    assert c.host_exchange_rows(None, torch.zeros(4, 16), [1, 1, 1, 1]) is None
    assert c.host_exchange_rows(N(world=2, rank=0), torch.zeros(4, 16), [2, 2]) is None  # the two-rank class has no rows


def test_local_logits_keep_the_quantized_heads_dtype():
    m = ml5.MistralLarge5ForCausalLM.__new__(ml5.MistralLarge5ForCausalLM)
    torch.nn.Module.__init__(m)
    w, seen = torch.randn(8, 4).bfloat16(), []
    m.lm_head = N(quant_method=N(is_quantized_head=True, apply=lambda layer, x, bias=None: x @ w.t()))
    m.logits_processor = lambda head, x, skip_gather=False: seen.append(skip_gather) or (x @ w.t()).float()
    m.logits_processor.soft_cap, m.logits_processor.scale = None, 1.0
    x = torch.randn(3, 4).bfloat16()
    assert m.compute_logits_local(x).dtype == torch.bfloat16 and not seen
    m.lm_head.quant_method.is_quantized_head = False
    assert m.compute_logits_local(x).dtype == torch.float32 and seen == [True]
