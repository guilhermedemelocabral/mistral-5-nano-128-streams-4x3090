import torch
from types import SimpleNamespace as N

from vllm.v1.worker.gpu.spec_decode import spec_diag as d


def test_grid_against_simulation():
    """The grid must match drafting and accepting for real."""
    g = torch.Generator().manual_seed(0)
    p = (torch.randn(1, 50, generator=g) * 2).softmax(1)
    z = p.log() + torch.randn(1, 50, generator=g)
    grid = d.acceptance_grid(p, z)[0]
    for i, temp in ((d.TEMPS.index(1.0), 1.0), (d.TEMPS.index(0.5), 0.5)):
        for j in (0, 4):
            s = z[0] / temp
            if d.MIN_PS[j]:
                s = s.masked_fill(s < s.max() + torch.tensor(d.MIN_PS[j]).log(), float("-inf"))
            q = s.softmax(0)
            x = torch.multinomial(q, 400_000, replacement=True, generator=g)
            hit = torch.rand(len(x), generator=g) < (p[0][x] / q[x])
            assert abs(hit.float().mean() - grid[i, j]) < 0.004
    assert torch.allclose(grid[0], p[0, z.argmax()])


def test_rows_are_aligned():
    d._rows.clear()
    logits = torch.randn(5, 64)  # three requests: 2, 1 and 2 logits
    cache = N(row_mapping=None, values=torch.randn(8, 1, 64))
    d.record(logits, cache, torch.tensor([9, 3, 9, 9, -1]), torch.tensor([6, 2, 4]), torch.tensor([0, 2, 3, 5]))
    r = d._rows.pop()
    assert r["state"].tolist() == [6] and r["draft"].tolist() == [3]  # request 4 has no draft
    want = d.acceptance_grid(logits[:1].softmax(1), cache.values[6])
    assert torch.allclose(r["grid"], want)
