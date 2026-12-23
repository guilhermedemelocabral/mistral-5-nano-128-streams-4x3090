"""Máscara da gramática aplicada por fatia de vocabulário, nas linhas ordenadas por dono: igual, bit a bit, à função original na linha inteira.
Uso: CUDA_VISIBLE_DEVICES=n gpu_mascara.py"""
from types import SimpleNamespace as NS
import numpy as np, torch
from vllm.v1.worker.gpu.sample.batch_shard import grammar_mask_rows, owner_sorted_rows
from vllm.v1.worker.gpu.structured_outputs import StructuredOutputsWorker
d = torch.device("cuda"); V, P = 262144, 4; ruim = 0
for caso in range(12):
    g = np.random.default_rng(caso); n, passo = int(g.integers(1, 17)), 2; w = StructuredOutputsWorker(V, passo)
    quantas = g.integers(1, passo + 1, n); dono = g.permutation(n) % P; ids = [f"p{i}" for i in range(n)]; cu = np.concatenate([[0], np.cumsum(quantas)]); com = [i for i in range(n) if caso == 0 or g.random() < .7]
    masc = g.integers(-2**31, 2**31, (len(com) * passo, V // 32), dtype=np.int64).astype(np.int32); x = torch.randn(int(cu[-1]), V, device=d).bfloat16()
    certo = x.clone(); w.apply_grammar_bitmask(certo, NS(req_ids=ids, cu_num_logits=torch.tensor(cu, dtype=torch.int32, device=d)), [ids[i] for i in com], masc)
    linha_req = owner_sorted_rows(dono, quantas); ordem = torch.tensor(np.concatenate([np.arange(cu[i], cu[i + 1]) for i in np.argsort(dono, kind="stable")]), device=d)
    linhas = grammar_mask_rows(linha_req, ids, [ids[i] for i in com], passo); L = V // P; pedacos = [x[ordem][:, r * L : (r + 1) * L].contiguous() for r in range(P)]
    for r, y in enumerate(pedacos): w.apply_grammar_bitmask_to_rows(y, linhas, masc, r * L)
    if not torch.equal(torch.cat(pedacos, -1), certo[ordem]): ruim += 1; print("RUIM", caso, n, len(com))
print("falhas:", ruim)
