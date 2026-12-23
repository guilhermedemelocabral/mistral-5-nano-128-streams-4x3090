from types import SimpleNamespace as N

import numpy as np
import torch

from vllm.v1.worker.gpu.spec_decode import mtp_dump as m


def batch(req_ids, sizes, computed, prefilling):
    loc = np.concatenate([[0], np.cumsum(sizes)])
    return N(req_ids=req_ids, num_reqs=len(req_ids), query_start_loc_np=loc, num_computed_tokens_np=np.array(computed),
             is_prefilling_np=np.array(prefilling), input_ids=torch.arange(100, 100 + int(loc[-1]) + 3))


def test_keeps_prompt_rows_split_by_request(tmp_path):
    d = m.Dump(str(tmp_path), flush_tokens=10**9, outputs=1, min_out=1)
    h = torch.randn(12, 4).to(torch.bfloat16)
    d.record(batch(["a", "b", "c"], [3, 2, 4], [0, 7, 5], [True, False, True]), h, h * 2)
    d.flush()
    r = torch.load(next(tmp_path.glob("*.pt")))
    assert [x["req"] for x in r] == ["a", "c"] and [x["start"] for x in r] == [0, 5]  # "b" is decoding
    assert r[1]["ids"].tolist() == [105, 106, 107, 108]
    assert torch.equal(r[1]["h"], h[5:9]) and torch.equal(r[0]["out"], h[:3] * 2)
    assert "out" not in r[1]  # only the first request keeps the drafter's own output


def test_flushes_by_size_and_empties_the_buffer(tmp_path):
    d = m.Dump(str(tmp_path), flush_tokens=4, outputs=0)
    for i in range(3):
        d.record(batch([str(i)], [4], [0], [True]), torch.zeros(4, 2), torch.zeros(4, 2))
    assert len(list(tmp_path.glob("*.pt"))) == 3 and d.rows == []


def test_warmup_requests_do_not_take_the_output_slots(tmp_path):
    d = m.Dump(str(tmp_path), flush_tokens=10**9, outputs=1, min_out=4)
    d.record(batch(["_warmup"], [2], [0], [True]), torch.zeros(2, 2), torch.zeros(2, 2))
    d.record(batch(["real"], [5], [0], [True]), torch.zeros(5, 2), torch.zeros(5, 2))
    assert ["out" in r for r in d.rows] == [False, True]
