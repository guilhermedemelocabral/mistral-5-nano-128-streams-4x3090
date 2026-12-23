"""Candidatos do DCP com N ranks: cada rank marca, só com as pontuações de todos, a sua parte dos k maiores. Confere contra a
ordenação estável do torch (empate: rank menor primeiro, depois ordem da lista), candidatos ausentes, saída com passo e o tempo."""
import sys, torch
from vllm.model_executor.kernels.attention.dsa import sm86_select as novo
from gpu_selecao_casos import pontos
d = torch.device("cuda"); ruim = 0; INF = float("-inf")


g = torch.Generator(d).manual_seed(0); IL = 64
for n in (2, 3, 4):
    for caso in ("comum", "perto", "empate", "iguais", "negativos", "zeros", "metade", "raros", "nenhum"):
        for linhas, k, folga in ((1, 2048, 0), (2, 2048, 5), (17, 2048, 0), (2, 512, 0), (3, 700, 1)):
            s = pontos(n, linhas, k, caso, g); tudo = s.transpose(0, 1).reshape(linhas, n * k); o = tudo.sort(dim=1, descending=True, stable=True).indices[:, :k]
            fica = (torch.zeros_like(tudo, dtype=torch.bool).scatter_(1, o, True) & (tudo > INF)).view(linhas, n, k)
            for r in range(n):
                loc = torch.stack([torch.randperm(1 << 20, generator=g, device=d)[:k] for _ in range(linhas)]).int(); loc[s[r] == INF] = -1
                buf = torch.full((linhas, k + folga), -7, dtype=torch.int32, device=d); buf[:, :k] = loc
                if not novo.keep_own(s, buf[:, :k], r, IL): ruim += 1; print("não coberto", n, linhas, k); continue
                quer = torch.where(fica[:, r], (loc // IL * n + r) * IL + loc % IL, -1)
                if not (torch.equal(buf[:, :k], quer) and bool((buf[:, k:] == -7).all())): ruim += 1; print("RUIM", n, caso, linhas, k, "rank", r)
for n, linhas, caso in ((2, 2, "comum"), (4, 2, "comum"), (4, 2, "perto"), (4, 2, "raros"), (4, 32, "perto")):
    s = pontos(n, linhas, 2048, caso, g); i = torch.zeros(linhas, 2048, dtype=torch.int32, device=d); novo.keep_own(s, i, 0, IL); gr = torch.cuda.CUDAGraph(); a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    with torch.cuda.graph(gr): [novo.keep_own(s, i, 0, IL) for _ in range(50)]
    gr.replay(); a.record(); gr.replay(); b.record(); torch.cuda.synchronize(); print(f"{n} ranks, {linhas} linhas, {caso}: {a.elapsed_time(b) * 20:.1f} us")
print("falhas:", ruim); sys.exit(ruim > 0)
