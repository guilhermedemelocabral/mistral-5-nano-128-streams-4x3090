"""Soma entre 4 placas nos tamanhos de um passo com 16 a 128 pedidos (linhas x 3072 em BF16), em grafo: varre blocos da `hostn` e a `hoststream` sem DMA.
Uso: gpu_troca_media.py hostn BLOCOS[,THREADS][,ordem] ...  |  gpu_troca_media.py stream   (LANES, PIECE e RING vêm do ambiente)"""
import os, sys, time
import torch, torch.multiprocessing as mp
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../vllm/distributed/device_communicators/sm86_hostar"))


def toca(nome, r, d):  # cada placa escreve em memória do próprio nó
    import ctypes, mmap, hostn, sm86_numa
    n, cap = 4, 1 << 21; f = os.open("/dev/shm/" + nome, os.O_RDWR); m = mmap.mmap(f, hostn.shm_size(cap, n)); os.close(f); b = ctypes.addressof(ctypes.c_char.from_buffer(m)); F = hostn.MAXB * 128
    sm86_numa.touch(b + r * F, F, d); sm86_numa.touch(b + n * F + r * 2 * cap, 2 * cap, d); sm86_numa.touch(b + n * (F + 2 * cap) + r * F, F, d); sm86_numa.touch(b + n * (2 * F + 2 * cap) + r * 4 * hostn.LL_MAX, 4 * hostn.LL_MAX, d); VIVOS.append(m)


VIVOS = []


def roda(r, modo, args, bar):
    torch.cuda.set_device(r); d = torch.device("cuda", r); import hostn, hoststream
    m = hostn if modo == "hostn" else hoststream
    m.ext() if r == 0 else None; bar.wait(); m.ext(); bar.wait()
    for i, a in enumerate(args or [""]):
        nome = f"troca_{os.getppid()}_{i}"
        if modo == "hostn":
            p = a.split(","); r or hostn.create_shm(nome, 1 << 21, 4); bar.wait(); "perto" in p and toca(nome, r, d); bar.wait(); dono = next((v[1:] for v in p if v[0] == "d"), "023"); hostn.OWNERS[:] = [int(c) for c in dono]; h = hostn.HostGroupN(nome, r, 4, 1 << 21, d, blocks=int(p[0]), threads=int(next((v[1:] for v in p if v[0] == "t"), 256)), in_turn_min=0 if "solto" in p else 1)
        else: r or hoststream.create_shm(nome, 4); bar.wait(); h = hoststream.HostStream(nome, r, 4, d, meet=bar.wait, shares=[1, 0, 1, 1])
        VIVOS.append(h); bar.wait(); r or os.unlink("/dev/shm/" + nome); saida = []
        for n in (16, 32, 64, 96, 128):
            xs = [torch.randn(n, 3072, generator=torch.Generator().manual_seed(k)).bfloat16() for k in range(4)]; x = xs[r].to(d); certo = (((xs[0].float() + xs[1].float()) + xs[2].float()) + xs[3].float()).bfloat16()
            ok = torch.equal(h.all_reduce(x).cpu(), certo); bar.wait(); g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for _ in range(100): y = h.all_reduce(x)
            g.replay(); torch.cuda.synchronize(); ok &= torch.equal(y.cpu(), certo); bar.wait(); t = time.perf_counter()
            for _ in range(5): g.replay()
            torch.cuda.synchronize(); saida.append(f"{n}: {(time.perf_counter() - t) * 2000:.0f}" + ("" if ok else " ERRADO")); bar.wait()
        if r == 0: print(modo, a or {k: v for k, v in os.environ.items() if k.startswith("HOSTSTREAM")}, "| us por soma,", " | ".join(saida), flush=True)


if __name__ == "__main__":
    mp.set_start_method("spawn"); bar = mp.Barrier(4, timeout=60); ps = [mp.Process(target=roda, args=(r, sys.argv[1], sys.argv[2:], bar), daemon=True) for r in range(4)]; [p.start() for p in ps]; [p.join(100) for p in ps]; [p.kill() for p in ps if p.is_alive()]
