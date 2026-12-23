"""Soma grande em fluxo pela memória do host: igual à conta feita em cada rank, bit a bit iguais entre ranks, tamanhos
que não fecham pedaço, chamadas seguidas e outra soma no meio; depois os tempos. Uso: gpu_fluxo.py [N=4] [rodadas=12]"""
import os, sys, time, uuid
import torch, torch.multiprocessing as mp
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../vllm/distributed/device_communicators/sm86_hostar"))
from gpu_hostn import soma


def roda(r, n, nome, rodadas, bar, erros):
    import hoststream as hs
    torch.cuda.set_device(r); d = torch.device("cuda", r); hs.ext() if r == 0 else None; bar.wait(); hs.ext(); bar.wait()
    dma = [int(v) for v in os.environ.get("DMA", "1").split(",") if v]; outros = [torch.cuda.Stream() for _ in range(10)]; q = torch.randn(3000, 3000, device=d)
    if r == 0: hs.create_shm(nome, n, dma)
    bar.wait(); h = hs.HostStream(nome, r, n, d, bar.wait, dma=dma); bar.wait()
    if r == 0: os.unlink("/dev/shm/" + nome)
    def dados(sem, forma, dt): return [torch.randn(forma, generator=torch.Generator().manual_seed(1000 * sem + k)).to(d, dt) for k in range(n)]
    def confere(nome_, a, b):
        if not torch.equal(a, b): erros[r] += 1; print("RUIM", r, nome_, tuple(b.shape), b.dtype, (a != b).float().mean().item(), flush=True)
    for i in range(rodadas):
        m = [4096, 3237, 1, 513, 2048, 77][i % 6]; w = [3072, 768, 1536][i % 3]; dt = [torch.bfloat16, torch.float32][i // 3 % 2]
        xs = dados(i, (m, w), dt)
        for s in outros[i % 3:]:  # contas em outras filas ao mesmo tempo: nenhuma pode prender a troca
            with torch.cuda.stream(s): q @ q
        a = h.all_reduce(xs[r]); c = h.all_reduce(a); confere("soma", a, soma(xs)); confere("soma da soma", c, soma([soma(xs)] * n))
    def tempo(nome_, f, mb):
        bar.wait(); [f() for _ in range(2)]; a, b = torch.cuda.Event(True), torch.cuda.Event(True); a.record(); [f() for _ in range(8)]; b.record(); torch.cuda.synchronize(); ms = a.elapsed_time(b) / 8
        if r == 0: print(f"{nome_}: {ms:.2f} ms ({mb / ms / 1.048576:.1f} GB/s por placa)", flush=True)
    x = torch.randn(4096, 3072, device=d, dtype=torch.bfloat16); tempo("soma de 4096x3072 bf16", lambda: h.all_reduce(x), 24)
    x2 = x[:, :768].contiguous(); tempo("soma de 4096x768 bf16", lambda: h.all_reduce(x2), 6); x3 = x[:512].contiguous(); tempo("soma de 512x3072 bf16", lambda: h.all_reduce(x3), 3)


if __name__ == "__main__":
    n, rod = (int(v) for v in (sys.argv[1:] + ["4", "12"][len(sys.argv) - 1:])); mp.set_start_method("spawn"); bar = mp.Barrier(n, timeout=90); e = mp.Array("i", n); t = time.time()
    nome = f"fluxo_{uuid.uuid4().hex[:8]}"; ps = [mp.Process(target=roda, args=(r, n, nome, rod, bar, e)) for r in range(n)]; [p.start() for p in ps]; [p.join(max(1, 85 - time.time() + t)) for p in ps]
    v = [p for p in ps if p.is_alive()]; [p.kill() for p in v]; ok = not v and not sum(e) and all(p.exitcode == 0 for p in ps); print("falhas:", sum(e), "presos:", len(v), "saídas:", [p.exitcode for p in ps], f"{time.time()-t:.0f}s", "OK" if ok else "RUIM"); sys.exit(not ok)
