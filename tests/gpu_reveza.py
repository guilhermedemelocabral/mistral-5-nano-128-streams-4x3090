"""Rodízio do rank que amostra: com VLLM_ROTATE_SAMPLING_RANK=1 o primeiro pedido muda de rank a cada passo, e o plano dos quatro ranks
continua fechado (mesmas linhas, mesmos tamanhos, a coleta devolve a ordem do lote). Sem a variável, nada muda."""
import dataclasses, os, sys
from types import SimpleNamespace as N
import numpy as np, torch
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.sample import batch_shard as b
d, W, ruim = torch.device("cuda"), 4, 0


def lote(logits_por_pedido, folga=3):
    n = len(logits_por_pedido); cu = np.concatenate([[0], np.cumsum(logits_por_pedido)]).astype(np.int32); q = np.concatenate([[0], np.cumsum(np.array(logits_por_pedido) + folga)]).astype(np.int32)
    est = np.random.default_rng(n).permutation(16)[:n].astype(np.int32); c = {f.name: None for f in dataclasses.fields(InputBatch)}; t = lambda x: torch.from_numpy(np.asarray(x)).to(d)
    c.update(req_ids=[f"r{i}" for i in range(n)], num_reqs=n, idx_mapping=t(est), idx_mapping_np=est, expanded_idx_mapping=t(np.repeat(est, logits_por_pedido).astype(np.int32)),
             expanded_local_pos=t(np.zeros(cu[-1], np.int32)), query_start_loc=t(q), seq_lens=t(np.arange(100, 100 + n, dtype=np.int32)), seq_lens_cpu_upper_bound=torch.arange(100, 100 + n),
             cu_num_logits=t(cu), cu_num_logits_np=cu, num_draft_tokens=int(cu[-1]) - n, num_draft_tokens_per_req=np.array(logits_por_pedido) - 1)
    return InputBatch(**c), est, q


def ranks():
    r = []
    for i in range(W): b.get_tp_group = lambda i=i: N(rank_in_group=i, world_size=W); r.append(b.BatchSharder(16, 2, d, False))
    return r


for ligado in ("0", "1"):
    os.environ["VLLM_ROTATE_SAMPLING_RANK"] = ligado; R = ranks(); donos = []
    for passo, tam in enumerate([[2]] * 8 + [[2, 1, 2], [1], [2] * 5, [1, 2] * 8, [2], [2, 2]]):
        lt, est, q = lote(tam); P = [s.shard_sampler_inputs(lt, None) for s in R]; loc = [p[0] for p in P]; md = [p[3] for p in P]
        quem = {rid: r for r, l in enumerate(loc) for rid in l.req_ids}; donos.append(quem["r0"]); alvo = [(quem[f"r{i}"], loc[quem[f"r{i}"]].req_ids.index(f"r{i}")) for i in range(len(tam))]
        linhas = {i: list(range(int(q[i + 1]) - tam[i], int(q[i + 1]))) for i in range(len(tam))}; ordem = [x for l in loc for rid in l.req_ids for x in linhas[int(rid[1:])]]
        certo = len(quem) == len(tam) and all(torch.equal(p[1], P[0][1]) for p in P) and P[0][1].tolist() == ordem
        certo &= all(m.num_logits_per_rank == md[0].num_logits_per_rank and m.max_num_reqs_per_rank == md[0].max_num_reqs_per_rank for m in md) and max(len(l.req_ids) for l in loc) - min(len(l.req_ids) for l in loc) <= 1
        certo &= all(m.gathered_src_indices.tolist() == [r * m.max_num_reqs_per_rank + k for r, k in alvo] for m in md)
        for r, l in enumerate(loc):
            ids = [int(x[1:]) for x in l.req_ids]; certo &= l.logits_indices.tolist() == [x for i in ids for x in linhas[i]] and l.idx_mapping.tolist() == [int(est[i]) for i in ids] == l.idx_mapping_np.tolist()
            certo &= l.cu_num_logits.tolist() == l.cu_num_logits_np.tolist() and l.seq_lens.tolist() == [100 + i for i in ids]
        if not certo: ruim += 1; print("RUIM", ligado, passo, tam)
    quer = [0] * len(donos) if ligado == "0" else [i % W for i in range(len(donos))]
    if donos != quer: ruim += 1; print("RUIM: donos do primeiro pedido", ligado, donos)
print("falhas:", ruim); sys.exit(ruim > 0)
