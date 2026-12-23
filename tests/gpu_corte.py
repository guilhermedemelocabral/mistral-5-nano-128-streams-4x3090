"""Troca de linhas que manda só o que o min_p pode manter: igual, bit a bit, a trocar as linhas inteiras e cortar depois em (máximo - limite).
Linhas com limite infinito, planas (quase tudo passa), com -inf e NaN, destinos sem linha, chamadas seguidas de tamanhos variados e intercaladas com
as outras trocas; e os tempos contra a troca inteira. Uso: gpu_corte.py [N=4] [rodadas=60]"""
import math, os, sys, time
os.environ.setdefault("HOSTAR_GATHER_IN_TURN", "all"); os.environ.setdefault("HOSTAR_OWNERS", "0,2,3")
import torch, torch.multiprocessing as mp
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../vllm/distributed/device_communicators/sm86_hostar"))
INF = float("inf")


def cortada(cheia, lim):
    teto = torch.where(cheia.isnan(), -INF, cheia.float()).amax(-1, keepdim=True); piso = teto - torch.tensor(lim)[:, None]
    return torch.where(cheia.float() < piso, -INF, cheia.float()).to(cheia.dtype) if len(lim) else cheia


def roda(r, n, rodadas, bar, erros):
    import hostcut, hostn
    torch.cuda.set_device(r); d = torch.device("cuda", r)
    if r == 0: hostcut.ext(); hostn.ext(); hostcut.create_shm("corte_teste", n, 128); hostn.create_shm("corte_teste_n", 1 << 24, n)
    bar.wait(); c = hostcut.HostCut("corte_teste", r, n, d, 128); h = hostn.HostGroupN("corte_teste_n", r, n, 1 << 24, d, in_turn_min=1); bar.wait()
    if r == 0: os.unlink("/dev/shm/corte_teste"); os.unlink("/dev/shm/corte_teste_n")
    def caso(i):
        g = torch.Generator().manual_seed(i); q = [int(v) for v in torch.randint(0, [2, 5, 9, 33][i % 4], (n,), generator=g)]; q[i % n] += 1; m = sum(q); w = [65536, 65536, 4096][i % 3]
        s = torch.tensor([0.3, 1.0, 4.0, 8.0])[torch.randint(0, 4, (m, 1), generator=g)]; xs = [(torch.randn(m, w, generator=g) * s - 5).bfloat16() for _ in range(n)]
        lim = [[3.0, 0.0, INF, 6.5, 3.0, 3.0][int(v)] for v in torch.randint(0, 6, (m,), generator=g)]
        if i % 4 == 1: xs[i % n][0, 7] = float("nan"); xs[(i + 1) % n][-1, :] = -INF
        if i % 8 == 3: [x[0].fill_(-INF) for x in xs]
        if i % 5 == 2: xs[(i + 2) % n][:, :300] += 40.0  # todos os que passam num pedaço só: vai inteiro
        return xs, q, lim
    for i in range(rodadas):
        xs, q, lim = caso(i); a = sum(q[:r]); y = c.exchange(xs[r].to(d), q, lim)
        if i % 3 == 0: h.all_reduce(torch.ones(4, 768, device=d))
        b = cortada(torch.cat([x[a : a + q[r]] for x in xs], -1), lim[a : a + q[r]])
        y = y.cpu(); y[y.isnan()] = b[b.isnan()] = 1e30  # o corte de referência passa por FP32 e troca os bits do NaN
        if y.shape != b.shape or not torch.equal(y.view(torch.int16), b.view(torch.int16)):
            erros[r] += 1; k = (y.view(torch.int16) != b.view(torch.int16)) if y.shape == b.shape else None; print("RUIM", r, i, tuple(y.shape), tuple(b.shape), None if k is None else (int(k.sum()), k.nonzero()[:3].tolist()), flush=True)
    if not c.eligible(torch.empty(c.max_rows, 65536, device=d, dtype=torch.bfloat16)) or c.eligible(torch.empty(c.max_rows + 1, 65536, device=d, dtype=torch.bfloat16)) or c.eligible(torch.empty(2, 65536, device=d)): erros[r] += 1; print("RUIM elegível", flush=True)
    for pedidos in (1, 8, 16, 32, 64):
        q = [2 * len(range(k, pedidos, n)) for k in range(n)]; x = (torch.randn(2 * pedidos, 65536, device=d) * 3.0).bfloat16(); x[:, 17] = 16.0; lim = [-math.log(0.05)] * len(x)
        for nome, f in (("cortada", lambda: c.exchange(x, q, lim)), ("inteira", lambda: h.exchange_rows(x, q))):
            bar.wait(); [f() for _ in range(5)]; torch.cuda.synchronize(); t0 = time.perf_counter(); [f() for _ in range(20)]; cpu = (time.perf_counter() - t0) / 20 * 1e6; a, b, gr = torch.cuda.Event(True), torch.cuda.Event(True), torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr): [f() for _ in range(40)]
            gr.replay(); a.record(); gr.replay(); b.record(); torch.cuda.synchronize()
            if os.environ.get("HOSTCUT_STAMPS") == "1" and nome == "cortada" and pedidos in (1, 8): s = c.arrived[1:9].tolist(); print(f"  placa {r}, {pedidos} pedido(s): fases em us (máximos, chega, espera, lê topo, separa, escreve, espera, lê):", [round(((s[k + 1] - s[k]) & 0xffffffff) / 1600, 1) for k in range(7)], flush=True)
            if r in (0, 1): print(f"placa {r}, {pedidos} pedido(s), troca {nome}: {a.elapsed_time(b) / 40 * 1000:.0f} us; CPU para lançar {cpu:.0f} us", flush=True)


if __name__ == "__main__":
    n, rod = (int(v) for v in (sys.argv[1:] + ["4", "60"][len(sys.argv) - 1:])); mp.set_start_method("spawn"); bar = mp.Barrier(n, timeout=90); e = mp.Array("i", n); t = time.time()
    ps = [mp.Process(target=roda, args=(r, n, rod, bar, e)) for r in range(n)]; [p.start() for p in ps]; [p.join(100) for p in ps]
    v = [p for p in ps if p.is_alive()]; [p.kill() for p in v]; ok = not v and not sum(e) and all(p.exitcode == 0 for p in ps); print("falhas:", sum(e), "presos:", len(v), "saídas:", [p.exitcode for p in ps], f"{time.time()-t:.0f}s", "OK" if ok else "RUIM")
