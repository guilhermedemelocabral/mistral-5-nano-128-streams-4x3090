"""Trocas de N ranks pela memória do host: valores iguais aos calculados em cada rank, bit a bit iguais entre ranks, em sequência
de tamanhos variados e em grafo CUDA. Uso: gpu_hostn.py [N=4] [rodadas=60]"""
import os, sys, time, uuid
os.environ.setdefault("HOSTAR_LL_MAX_BYTES", "16384"); os.environ.setdefault("HOSTAR_LL_BLOCKS", "8"); os.environ.setdefault("HOSTAR_LL_THREADS", "128")
import torch, torch.multiprocessing as mp
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../vllm/distributed/device_communicators/sm86_hostar"))


def soma(xs):  # a ordem dos ranks é parte do contrato: todos somam 0, 1, 2, 3 em FP32 e arredondam uma vez
    a = xs[0].float()
    for x in xs[1:]: a = a + x.float()
    return a.to(xs[0].dtype)


def roda(r, n, nome, rodadas, bar, erros):
    import hostn
    torch.cuda.set_device(r); d = torch.device("cuda", r); hostn.ext() if r == 0 else None; bar.wait(); hostn.ext(); bar.wait()
    if r == 0: hostn.create_shm(nome, 1 << 22, n)
    bar.wait(); h = hostn.HostGroupN(nome, r, n, 1 << 22, d, blocks=int(os.environ.get("BLOCOS", "8")), in_turn_min=int(os.environ.get("EM_ORDEM", "1")), gather_in_turn=os.environ.get("JUNTA_ORDEM", "all")); bar.wait()
    if r == 0: os.unlink("/dev/shm/" + nome)
    def dados(sem, forma, dt): return [torch.randn(forma, generator=torch.Generator().manual_seed(1000 * sem + k)).to(dt) for k in range(n)]
    def confere(nome_, a, b):
        if not torch.equal(a.cpu(), b): erros[r] += 1; print("RUIM", r, nome_, tuple(b.shape), b.dtype, flush=True)
    for i in range(rodadas):
        g = torch.Generator().manual_seed(i); m = int(torch.randint(1, 40, (1,), generator=g)); w = [768, 3072, 24, 8][i % 4]; dt = [torch.bfloat16, torch.float32][i // 4 % 2]
        xs = dados(i, (m, w), dt); x = xs[r].to(d)
        confere("soma", h.all_reduce(x), soma(xs)); confere("junta", h.all_gather(x), torch.cat(xs)); y = x.clone(); h.all_reduce(y, y); confere("no lugar", y, soma(xs))
        ts = dados(5000 + i, (n, m, w), dt); confere("troca", h.all_to_all(ts[r].to(d)), torch.stack([ts[k][r] for k in range(n)]))
        q = [int(v) for v in torch.randint(0, 4, (n,), generator=g)]; q[i % n] += 1; c0 = sum(q[:r]); vs = dados(9000 + i, (sum(q), [768, 65536, 256][i % 3]), dt)  # linhas por destino, com ranks sem nenhuma
        confere("linhas", h.exchange_rows(vs[r].to(d), q), torch.cat([v[c0:c0 + q[r]] for v in vs], -1))
    x = torch.empty(2, 3072, device=d, dtype=torch.bfloat16); x.copy_(dados(9, (2, 3072), torch.bfloat16)[r]); h.all_reduce(x); bar.wait()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr): y = h.all_reduce(x); z = h.all_reduce(y[:, :768].contiguous())
    for i in range(20):
        xs = dados(100 + i, (2, 3072), torch.bfloat16); x.copy_(xs[r]); gr.replay(); torch.cuda.synchronize(); s = soma(xs); confere("grafo", y, s); confere("grafo 2", z, soma([s[:, :768]] * n))
    for forma in [(2, 768), (2, 3072), (2, 3840), (4, 3072), (16, 768), (16, 3072), (32, 3072), (64, 3072), (86, 3072)]:
        x = torch.randn(forma, device=d, dtype=torch.bfloat16); bar.wait(); [h.all_reduce(x) for _ in range(20)]; a, b = torch.cuda.Event(True), torch.cuda.Event(True); gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr): [h.all_reduce(x) for _ in range(100)]
        gr.replay(); a.record(); gr.replay(); b.record(); torch.cuda.synchronize()
        if r == 0: print(f"{forma}: {a.elapsed_time(b) * 10:.1f} us por soma", flush=True)

    for forma in [(2, 2048), (8, 2048), (16, 2048), (31, 2048)]:  # notas dos candidatos do contexto dividido
        x = torch.randn(forma, device=d); bar.wait(); [h.all_gather(x) for _ in range(20)]; a, b = torch.cuda.Event(True), torch.cuda.Event(True); gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr): [h.all_gather(x) for _ in range(60)]
        gr.replay(); a.record(); gr.replay(); b.record(); torch.cuda.synchronize()
        if r == 0: print(f"junta {forma}: {a.elapsed_time(b) * 1000 / 60:.1f} us", flush=True)
    for pedidos in (1, 2, 4, 8, 16):  # logits em BF16, duas linhas por pedido, pedidos em rodízio entre os ranks
        q = [2 * len(range(k, pedidos, n)) for k in range(n)]; x = torch.randn(2 * pedidos, 65536, device=d, dtype=torch.bfloat16)
        for nome_, f in (("linhas", lambda: h.exchange_rows(x, q)), ("junta", lambda: h.all_gather(x))):
            bar.wait(); [f() for _ in range(5)]; a, b = torch.cuda.Event(True), torch.cuda.Event(True); a.record(); [f() for _ in range(30)]; b.record(); torch.cuda.synchronize()
            us = torch.tensor(a.elapsed_time(b) / 30 * 1000)
            if r == 0: print(f"logits de {pedidos} pedido(s), {nome_}: {us:.0f} us", flush=True)


if __name__ == "__main__":
    n, rod = (int(v) for v in (sys.argv[1:] + ["4", "60"][len(sys.argv) - 1:])); mp.set_start_method("spawn"); bar = mp.Barrier(n, timeout=90); e = mp.Array("i", n); t = time.time()
    ps = [mp.Process(target=roda, args=(r, n, f"hostn_{uuid.uuid4().hex[:8]}" if False else "hostn_teste", rod, bar, e)) for r in range(n)]; [p.start() for p in ps]; [p.join(100) for p in ps]
    v = [p for p in ps if p.is_alive()]; [p.kill() for p in v]; ok = not v and not sum(e) and all(p.exitcode == 0 for p in ps); print("falhas:", sum(e), "presos:", len(v), "saídas:", [p.exitcode for p in ps], f"{time.time()-t:.0f}s", "OK" if ok else "RUIM"); sys.exit(not ok)
