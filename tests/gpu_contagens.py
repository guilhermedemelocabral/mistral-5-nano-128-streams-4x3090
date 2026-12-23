"""Seleção por contagens: N ranks (aqui em revezamento, numa placa só) trocam contagens de dígitos em vez das pontuações e marcam a mesma
parte dos k maiores que `keep_own` marca com todas as pontuações na mão. Confere o tráfego e o tempo dos kernels."""
import sys, torch
from vllm.model_executor.kernels.attention.dsa import sm86_select as sel
from gpu_selecao_casos import pontos
d = torch.device("cuda"); ruim = 0; INF = float("-inf"); IL = 64; g = torch.Generator(d).manual_seed(0)


def revezamento(ranks):  # cada rank é um gerador que pede "sum" ou "gather"; devolve quantos bytes um rank mandou
    pedidos = [next(x, None) for x in ranks]; bytes_ = 0
    while pedidos[0] is not None:
        tipos = {p[0] for p in pedidos}; assert len(tipos) == 1; xs = [p[1] for p in pedidos]; bytes_ += xs[0].numel() * xs[0].element_size()
        volta = torch.stack(xs).sum(0) if tipos == {"sum"} else torch.cat(xs); prox = []
        for x in ranks:
            try: prox.append(x.send(volta.clone()))
            except StopIteration: prox.append(None)
        pedidos = prox
    return bytes_


for n in (2, 3, 4):
    for caso in ("comum", "perto", "empate", "iguais", "negativos", "zeros", "metade", "raros", "nenhum"):
        for linhas, k, folga in ((1, 2048, 0), (17, 2048, 5), (64, 512, 0), (3, 700, 1)):
            s = pontos(n, linhas, k, caso, g); quer, tem = [], []
            for r in range(n):
                loc = torch.stack([torch.randperm(1 << 20, generator=g, device=d)[:k] for _ in range(linhas)]).int(); loc[s[r] == INF] = -1
                a = torch.full((linhas, k + folga), -7, dtype=torch.int32, device=d); a[:, :k] = loc; b = a.clone(); assert sel.keep_own(s, a[:, :k], r, IL); quer.append(a); tem.append(b)
            revezamento([sel.keep_own_by_counts(s[r], tem[r][:, :k], r, n, IL) for r in range(n)])
            for r in range(n):
                if not torch.equal(quer[r], tem[r]): ruim += 1; print("RUIM", n, caso, linhas, k, "rank", r, (quer[r] != tem[r]).sum().item())
# O caminho do indexador: os mesmos pedaços de prefill, com e sem contagens, em quatro linhas de execução; ninguém junta pontuações.
import threading
from vllm.model_executor.layers import sparse_attn_indexer_sm8x as ind
ind._SM86_SELECT = True


def mescla(contagens, linhas, n=4, k=512, chaves=4000):
    ind._SM86_COUNTS = contagens; barreira, caixa, tipos, saida = threading.Barrier(n, timeout=20), {}, set(), {}; g = torch.Generator(d).manual_seed(linhas)
    logits = [(torch.randn(linhas, chaves, generator=g, device=d) * 4).round() / 4 for _ in range(n)]; vizinho = torch.arange(linhas, device=d) % 7
    class Grupo:
        def __init__(self, r): self.r = r
        def troca(self, x, f):
            caixa[self.r] = x; barreira.wait(); y = f([caixa[i] for i in range(n)]); torch.cuda.synchronize(); barreira.wait(); return y
        def all_gather(self, x, dim): tipos.add(("junta", x.shape[-1])); return self.troca(x, lambda v: torch.cat(v, dim))
        def all_reduce(self, x): tipos.add(("soma", x.shape[-1])); return self.troca(x, lambda v: torch.stack(v).sum(0))
    por_linha = threading.local(); antes = ind.get_dcp_group; ind.get_dcp_group = lambda: por_linha.grupo
    def um(r):
        por_linha.grupo = Grupo(r); idx = (logits[r].topk(k).indices - vizinho[:, None]).int(); idx[:, 0] = -1 if r == 2 else idx[:, 0]
        ind._merge_dcp_topk(logits[r], idx, ind.DcpShard(r, n, IL), vizinho.int()); saida[r] = idx
    ts = [threading.Thread(target=um, args=(r,)) for r in range(n)]; [t.start() for t in ts]; [t.join() for t in ts]; ind.get_dcp_group = antes
    return [saida[r] for r in range(n)], tipos


for linhas in (2, 1500):
    (a, ta), (b, tb) = mescla(False, linhas), mescla(True, linhas)
    certo = all(torch.equal(x, y) for x, y in zip(a, b)) and ta == {("junta", 512)} and tb == (ta if linhas == 2 else {("soma", 32), ("junta", linhas)})
    if not certo: ruim += 1; print("RUIM indexador", linhas, ta, tb)
s = pontos(4, 4096, 2048, "perto", g); idx = [torch.arange(2048, device=d, dtype=torch.int32).repeat(4096, 1) for _ in range(4)]
for v in range(2):
    a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2)); a.record(); n = revezamento([sel.keep_own_by_counts(s[r], idx[r].clone(), r, 4, IL) for r in range(4)]); b.record(); torch.cuda.synchronize()
print(f"4096 linhas: {n / 1e6:.2f} MB por rank em vez de {s[0].numel() * 4 / 1e6:.1f}; kernels (com as somas do teste) {a.elapsed_time(b) / 4:.2f} ms por rank"); print("falhas:", ruim); sys.exit(ruim > 0)
