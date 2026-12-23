"""Troca em 11 valores por 16 bytes, nas somas grandes (hoststream) e médias (hostn), com as quatro placas: igual à referência em fp64, bit a bit igual entre ranks, tamanhos que não fecham palavra nem pedaço,
dentro de um grafo gravado, chamadas seguidas, NaN que não some; depois os tempos contra BF16. Uso: gpu_onze.py [4] [só=grande|media] (sempre quatro placas)"""
import os, sys, time, uuid
os.environ.setdefault("HOSTAR_OWNERS", "0,2,3"); os.environ.setdefault("HOSTAR_OWN_MIN_BYTES", "24000"); os.environ.setdefault("HOSTAR_PACK_MIN_BYTES", "1")  # sem donos o hostn não compacta
import torch, torch.multiprocessing as mp
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../vllm/distributed/device_communicators/sm86_hostar"))
from onze_ref import soma


def roda(r, n, nome, so, bar, erros):
    torch.cuda.set_device(r); d = torch.device("cuda", r)
    import hoststream as hs, hostn as hn
    for m in (hs, hn):
        if r == 0: m.ext()
        bar.wait(); m.ext(); bar.wait()
    if r == 0: hs.create_shm(nome + "g", n, [1]); hn.create_shm(nome + "m", 1 << 20, n)
    bar.wait(); G = hs.HostStream(nome + "g", r, n, d, bar.wait, shares=[1, 0, 1, 1], dma=[1]); M = hn.HostGroupN(nome + "m", r, n, 1 << 20, d, blocks=32, in_turn_min=65536); bar.wait()
    if r == 0: [os.unlink("/dev/shm/" + nome + k) for k in "gm"]
    def dados(sem, forma, dt=torch.bfloat16):
        g = [torch.Generator().manual_seed(1000 * sem + k) for k in range(n)]  # escalas bem diferentes por coluna, como no modelo
        return [(torch.randn(forma, generator=q) * torch.exp(2 * torch.randn(forma[-1], generator=q))).to(d, dt) for q in g]
    def confere(nome_, a, xs):
        b = soma(xs); dif = (a != b).float().mean().item(); pior = ((a - b).abs() / b.abs().clamp_min(1e-20)).max().item()
        todos = [torch.empty_like(a) for _ in range(n)]
        if dif > 2e-6 or a.shape != b.shape or a.dtype != b.dtype: erros[r] += 1; print("RUIM", r, nome_, tuple(b.shape), f"{dif:.2e} diferentes, pior {pior:.2e}", flush=True)
        return a.view(torch.int16).long().mul_(torch.arange(1, a.numel() + 1, device=d).view_as(a)).sum().item()
    def iguais(v, nome_):  # a soma de verificação tem de ser a mesma em todos os ranks
        arq = f"/dev/shm/{nome}-{nome_}"; open(f"{arq}-{r}", "w").write(str(v)); bar.wait(); t = {open(f"{arq}-{k}").read() for k in range(n)}; bar.wait(); os.unlink(f"{arq}-{r}")
        if len(t) > 1: erros[r] += 1; print("RANKS DIFERENTES", r, nome_, flush=True)
    for nome_, H, formas in (("grande", G, [(4096, 3072), (3237, 768), (1, 1536), (513, 3072), (77, 3072)]), ("media", M, [(128, 3072), (64, 3072), (17, 3072), (100, 3840), (32, 3072), (9, 3072)])):
        if so not in ("", nome_): continue
        H.pack_min = 1
        # O caminho tem de ser mesmo o compactado: com valores de tamanhos bem diferentes no mesmo grupo ele arredonda, e a soma em BF16 não.
        x = torch.full(formas[1], 1e-6, dtype=torch.bfloat16, device=d); x[:, ::11] = 1.; a = H.all_reduce(x); H.pack_min = 0; b = H.all_reduce(x); H.pack_min = 1
        if torch.equal(a, b): erros[r] += 1; print("NÃO COMPACTOU", r, nome_, flush=True)
        for i, f in enumerate(formas):
            xs = dados(i, f); a = H.all_reduce(xs[r]); iguais(confere(nome_, a, xs), f"{nome_}{i}")
            c = H.all_reduce(a); iguais(confere(nome_ + " seguida", c, [soma(xs)] * n), f"{nome_}s{i}")
        xs = dados(99, formas[1]); xs[2][3, 5] = float("nan"); a = H.all_reduce(xs[r])
        if not a[3, 5].isnan(): erros[r] += 1; print("NaN sumiu", r, nome_, flush=True)
        # Uma linha é um token: lixo numa (as sobras de um grafo) não muda nem um bit das vizinhas.
        xs = dados(98, formas[1]); limpo = H.all_reduce(xs[r]); L = formas[1][0]
        for k, lixo in enumerate((float("nan"), float("inf"), 1e30)):
            ys = [x.clone() for x in xs]
            for y in ys: y[[2, L - 1]] = lixo
            a = H.all_reduce(ys[r]); boas = [i for i in range(L) if i not in (2, L - 1)]
            if not torch.equal(a[boas], limpo[boas]): erros[r] += 1; print("LINHA VIZINHA ESTRAGADA", r, nome_, lixo, sorted({int(i) for i in (a[boas] != limpo[boas]).nonzero()[:, 0]})[:4], flush=True)
        z = torch.zeros(formas[1], dtype=torch.bfloat16, device=d); a = H.all_reduce(z)
        if a.any(): erros[r] += 1; print("zero virou outra coisa", r, nome_, flush=True)
        if nome_ == "media":  # gravado num grafo e repetido
            x = torch.empty((128, 3072), dtype=torch.bfloat16, device=d); g = torch.cuda.CUDAGraph(); bar.wait()
            with torch.cuda.graph(g): y = H.all_reduce(x)
            for i in range(4): xs = dados(50 + i, (128, 3072)); x.copy_(xs[r]); bar.wait(); g.replay(); iguais(confere("grafo", y, xs), f"g{i}")
    def tempo(H, forma, pack):
        H.pack_min = 1 if pack else 0; x = dados(1, forma)[r]; k = 8 if x.nbytes > 1 << 20 else 200; bar.wait(); [H.all_reduce(x) for _ in range(3)]; a, b = torch.cuda.Event(True), torch.cuda.Event(True); a.record(); [H.all_reduce(x) for _ in range(k)]; b.record(); torch.cuda.synchronize()
        return 1000 * a.elapsed_time(b) / k
    for H, formas in ((G, [(4096, 3072), (4096, 768), (2048, 3072), (512, 3072)]), (M, [(128, 3072), (96, 3072), (64, 3072), (48, 3072), (32, 3072), (16, 3072)])):
        if so not in ("", "grande" if H is G else "media"): continue
        for f in formas:
            torch.cuda.empty_cache(); v = [[tempo(H, f, p) for p in (0, 1)] for _ in range(3)]; a, b = (sorted(x[j] for x in v)[1] for j in (0, 1))
            if r == 0: print(f"{f[0]}x{f[1]}: BF16 {a:.1f} us, 11 por palavra {b:.1f} us ({100 * (b / a - 1):+.1f}%)", flush=True)


if __name__ == "__main__":
    n, so = int((sys.argv[1:] + ["4"])[0]), (sys.argv[2:] + [""])[0]; mp.set_start_method("spawn"); bar = mp.Barrier(n, timeout=95); e = mp.Array("i", n); t = time.time(); nome = f"onze_{uuid.uuid4().hex[:8]}"
    ps = [mp.Process(target=roda, args=(r, n, nome, so, bar, e)) for r in range(n)]; [p.start() for p in ps]; [p.join(max(1, 105 - time.time() + t)) for p in ps]
    v = [p for p in ps if p.is_alive()]; [p.kill() for p in v]; ok = not v and not sum(e) and all(p.exitcode == 0 for p in ps); print("falhas:", sum(e), "presos:", len(v), "saídas:", [p.exitcode for p in ps], f"{time.time() - t:.0f}s", "OK" if ok else "RUIM"); sys.exit(not ok)
