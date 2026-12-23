"""Corte dos k melhores entre as placas por contagens, num núcleo só: igual à regra escrita em NumPy (nota, depois placa, depois ordem na lista) e à
seleção que junta todas as notas. Empates, zeros com sinal, listas curtas, placas vazias, notas negativas e de escalas muito diferentes, tamanhos
variados em sequência e grafo CUDA; e os tempos contra os dois caminhos de hoje. Uso: gpu_escolha.py [N=4] [rodadas=80]"""
import os, sys, time
os.environ.setdefault("HOSTAR_GATHER_IN_TURN", "all"); os.environ.setdefault("HOSTAR_OWNERS", "0,2,3"); os.environ.setdefault("HOSTAR_LL_MAX_BYTES", "4096"); os.environ.setdefault("HOSTAR_OWN_MIN_BYTES", "24000")
import numpy as np, torch, torch.multiprocessing as mp
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../vllm/distributed/device_communicators/sm86_hostar"))
INF, PASSO = float("inf"), 64


def regra(notas, idx, k):  # [placas, linhas, k] -> [placas, linhas, k] posições globais, -1 fora
    n, m, _ = notas.shape; out = np.full_like(idx, -1)
    for l in range(m):
        c = [(-notas[r, l, i], r, i) for r in range(n) for i in range(k) if notas[r, l, i] != -INF]
        for _, r, i in sorted(c)[:k]:
            p = idx[r, l, i]; out[r, l, i] = (p // PASSO * n + r) * PASSO + p % PASSO
    return out


def caso(i, n):
    g = np.random.default_rng(i); k = [2048, 300, 2048, 1024][i % 4]; m = int(g.integers(1, [5, 17, 65][i % 3])); m = min(m, 6) if k == 2048 and i % 3 == 2 and i % 2 else m
    x = g.normal(size=(n, m, k)).astype(np.float32) * 4 + 12; t = i % 9
    if t == 1: x = np.round(x)                                    # muitos empates no corte
    if t == 2: x[:] = 3.5                                         # tudo igual
    if t == 3: x = x - 14; x[np.abs(x) < 1] = 0; x[..., ::3] *= -1  # zeros com os dois sinais
    if t == 4: x[g.random(x.shape) < .8] = -INF                    # menos de k no total
    if t == 5: x[i % n] = -INF                                     # placa sem nenhuma chave
    if t == 6: x = (np.exp(x * 5) * g.choice([-1, 1], x.shape)).astype(np.float32)
    if t == 7: x[..., 5:] = -INF; x[0, :, 0] = 1e30
    if t == 8: x = 12 + np.round(g.random(x.shape) * 40).astype(np.float32) * 1e-6 * 12  # diferem só nos últimos bits
    idx = np.stack([np.stack([g.permutation(200000)[:k] for _ in range(m)]) for _ in range(n)]).astype(np.int32); idx[x == -INF] = -1
    return x, idx, k


def roda(r, n, rodadas, bar, erros):
    import hostn, hostpick
    from vllm.model_executor.kernels.attention.dsa import sm86_select as S
    torch.cuda.set_device(r); d = torch.device("cuda", r)
    if r == 0: hostpick.ext(); hostn.ext(); S.ext(); hostpick.create_shm("escolha_teste", n); hostn.create_shm("escolha_teste_n", 1 << 22, n)
    bar.wait(); p = hostpick.HostPick("escolha_teste", r, n, d); h = hostn.HostGroupN("escolha_teste_n", r, n, 1 << 22, d, in_turn_min=65536); bar.wait()
    if r == 0: os.unlink("/dev/shm/escolha_teste"); os.unlink("/dev/shm/escolha_teste_n")
    for i in range(rodadas):
        x, idx, k = caso(i, n); y = torch.tensor(idx[r], device=d); own = torch.tensor(x[r], device=d); p.keep_own(own, y, PASSO)
        z = torch.tensor(idx[r], device=d); S.keep_own(h.all_gather(own).view(n, *own.shape), z, r, PASSO)
        ok = np.array_equal(y.cpu().numpy(), regra(x, idx, k)[r]) if i < 40 or x.shape[1] < 5 else True
        if not ok or not torch.equal(y, z): erros[r] += 1; print("RUIM", r, i, x.shape, "regra", ok, "junta", torch.equal(y, z), int((y != z).sum()), flush=True)
    for m in (65, 100, 128):  # mais linhas do que um núcleo pega: vai em fatias
        g = torch.Generator().manual_seed(m); x = (torch.randn(n, m, 2048, generator=g) * 4).round(decimals=1); idx = torch.stack([torch.randperm(200000, generator=g)[:2048] for _ in range(n)]).int()[:, None].repeat(1, m, 1); x[:, 3, 40:] = -INF; idx[:, 3, 40:] = -1
        y = idx[r].to(d); own = x[r].to(d); z = y.clone(); cabe = p.takes(y); p.keep_own(own, y, PASSO)
        for a in range(0, m, 32): S.keep_own(h.all_gather(own[a : a + 32].contiguous()).view(n, -1, 2048), z[a : a + 32], r, PASSO)
        if not cabe or not torch.equal(y, z): erros[r] += 1; print("RUIM fatias", r, m, "cabe", cabe, int((y != z).sum()), flush=True)
    x, idx, k = caso(0, n); own = torch.tensor(x[r], device=d); y = torch.empty_like(torch.tensor(idx[r], device=d)); gr = torch.cuda.CUDAGraph(); bar.wait()
    with torch.cuda.graph(gr): p.keep_own(own, y, PASSO)
    for i in range(0, 36, 4):
        x2, idx2, _ = caso(4 * i, n); q = min(x2.shape[1], own.shape[0]); own.fill_(-INF); y.fill_(-1); own[:q] = torch.tensor(x2[r][:q]); y[:q] = torch.tensor(idx2[r][:q]).to(d); c = y.clone(); gr.replay(); torch.cuda.synchronize()
        S.keep_own(h.all_gather(own).view(n, *own.shape), c, r, PASSO)
        if not torch.equal(c, y): erros[r] += 1; print("RUIM grafo", r, i, flush=True)
    if [p.takes(torch.empty(f, dtype=dt, device=d)) for f, dt in (((p.max_rows + 1, 2048), torch.int32), ((4, 9000), torch.int32), ((8, 2048), torch.int64), ((8, 2048), torch.int32))] != [False, False, False, True]: erros[r] += 1; print("RUIM limites", flush=True)
    def contagens(own, y):
        s = S.keep_own_by_counts(own, y, r, n, PASSO); a = next(s)
        try:
            while True: a = s.send(h.all_reduce(a[1].contiguous()) if a[0] == "sum" else h.all_gather(a[1]))
        except StopIteration: pass
    for m in (1, 2, 4, 8, 16, 32, 64, 96, 128):
        own = torch.randn(m, 2048, device=d) * 2 + 10; y0 = torch.arange(2048, dtype=torch.int32, device=d).expand(m, 2048).contiguous(); y = y0.clone(); t = {}
        for nome, f in (("núcleo", lambda: p.keep_own(own, y, PASSO)), ("junta", lambda: S.keep_own(h.all_gather(own).view(n, m, 2048), y, r, PASSO)), ("contagens", lambda: contagens(own, y)))[: 3 if m % 4 == 0 else 2]:  # o caminho de sete rodadas pede múltiplo de 4 linhas
            y.copy_(y0); bar.wait(); f(); a, b, gr = torch.cuda.Event(True), torch.cuda.Event(True), torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr): [f() for _ in range(40)]
            y.copy_(y0); gr.replay(); a.record(); gr.replay(); b.record(); torch.cuda.synchronize(); t[nome] = round(a.elapsed_time(b) * 25, 1)
        if r == 1: print(f"{m} linhas, us:", t, flush=True)


if __name__ == "__main__":
    n, rod = (int(v) for v in (sys.argv[1:] + ["4", "80"][len(sys.argv) - 1:])); mp.set_start_method("spawn"); bar = mp.Barrier(n, timeout=90); e = mp.Array("i", n); t = time.time()
    ps = [mp.Process(target=roda, args=(r, n, rod, bar, e)) for r in range(n)]; [p.start() for p in ps]; [p.join(100) for p in ps]
    v = [p for p in ps if p.is_alive()]; [p.kill() for p in v]; ok = not v and not sum(e) and all(p.exitcode == 0 for p in ps); print("falhas:", sum(e), "presos:", len(v), "saídas:", [p.exitcode for p in ps], f"{time.time()-t:.0f}s", "OK" if ok else "RUIM")
