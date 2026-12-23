"""KV em 4 bits, gravação e leitura contra a referência independente (kv4_ref.py). Na placa: CUDA_VISIBLE_DEVICES=n python gpu_kv4.py. Sem placa, só a lógica:
TRITON_INTERPRET=1 CUDA_VISIBLE_DEVICES= python gpu_kv4.py cpu"""
import functools, os, sys, time
import torch
import kv4_ref as r
D = sys.argv[1] if len(sys.argv) > 1 else "cuda"; CPU = D == "cpu"
from vllm.models.mistral.mistral_large5.nvidia import sparse_mqa_4bit_cache as C, sparse_mqa_triton as T
from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa_fp8_cache import write_fp8_rows
if CPU: T.num_compute_units = lambda *_: 82
g = torch.Generator().manual_seed(0); ruim = 0; bf = torch.bfloat16


def falha(*a):
    global ruim; ruim += 1; print("RUIM", *a, flush=True)


def dados(n):  # escalas de linha, colunas desiguais, extremos e zeros
    x = torch.randn(n, 256, generator=g) * torch.logspace(-3, 3, n)[:, None] * torch.exp(.7 * torch.randn(256, generator=g)); x[::7, ::31] *= 12; x[3] = 0; x[5, :128] = 0; return x.to(bf)


NB, BS, N = (3, 16, 40) if CPU else (9, 512, 4096)
for nome, fmt in (("nvfp4", 1), ("int4", 2)):
    k, v = dados(N), dados(N); passo = BS * 288 + 1152; vagas = torch.randperm(NB * BS, generator=g)[:N].int(); vagas[1] = -1
    mem = torch.full((NB * passo,), 171, dtype=torch.uint8, device=D); cache = mem.as_strided((NB, BS, 288), (passo, 288, 1))
    C.write_4bit_rows(k.to(D), v.to(D), cache, vagas.to(D), fmt); lidas = cache.reshape(-1, 288).cpu(); alvo = r.linhas(k, v, nome); vale = vagas >= 0
    got = lidas[vagas[vale].long()]; iguais = (got == alvo[vale]).float().mean().item(); erro = lambda l: sum((((a.float() - b[vale].float()) ** 2).sum(1) / (b[vale].float() ** 2).sum(1).clamp(min=1e-30)) for a, b in zip(r.abre(l, nome), (k, v))).mean().item()
    if iguais < .995 or erro(got) > erro(alvo[vale]) * 1.00001: falha("gravação", nome, iguais, erro(got), erro(alvo[vale]))
    livres = torch.ones(NB * BS, dtype=torch.bool); livres[vagas[vale].long()] = False
    if not (lidas[livres] == 171).all() or not (mem.cpu().view(NB, passo)[:, BS * 288:] == 171).all(): falha("gravou fora do lugar", nome)
    # leitura exata: uma linha por consulta e q com um só 1 por cabeça -> a saída é V, e a LSE é um valor de K
    linhas = alvo.to(D); kr, vr = r.abre(alvo, nome); H = 64; ql = torch.zeros(256, H, 256); ql[torch.arange(256)[:, None], torch.arange(H)[None], (torch.arange(256)[:, None] * 4 + torch.arange(H)) % 256] = 1
    esc = torch.arange(256) * 13 % N; esc = torch.where(vagas[esc] >= 0, esc, 0); passo_q = 16 if CPU else 256
    for a0 in range(0, 16 if CPU else 256, passo_q):
        f = slice(a0, a0 + passo_q); saida, _, lse = T.triton_sparse_mqa_4bit_fwd(ql[f].to(bf).to(D), linhas[:, None], esc[f].int()[:, None, None].to(D), 1.0, kv4=fmt)
        ks = kr[esc[f]].float().gather(1, (torch.arange(256)[f][:, None] * 4 + torch.arange(H)) % 256)
        if not torch.equal(saida.cpu().float(), vr[esc[f]].float()[:, None].expand(-1, H, -1)): falha("V lido", nome)
        if ((lse.cpu() - ks).abs() > 2e-6 * ks.abs()).any(): falha("K lido", nome, (lse.cpu() - ks).abs().max().item())
    # atenção inteira contra a mesma conta em FP64, com índices vazios, comprimentos e divisões
    ka, va = (x.double() for x in (kr, vr)); normal = (kr.float().abs().amax(1) > .05) & (kr.float().abs().amax(1) < 5); bons = normal.nonzero()[:, 0]
    for Q, H, K, div in ((2, 16, 70, 1), (1, 64, 40, 2)) if CPU else ((1, 64, 2048, None), (32, 64, 2048, 1), (300, 64, 2048, None), (3, 16, 700, 4), (5, 7, 130, 2)):
        q = (torch.randn(Q, H, 256, generator=g) * .3).to(bf); ind = bons[torch.randint(0, len(bons), (Q, 1, K), generator=g)].int(); ind[torch.rand(ind.shape, generator=g) < .1] = -1; nv = torch.randint(1, K + 1, (Q,), generator=g).int(); ind[0, 0, 1:] = -1
        o, _, l = T.triton_sparse_mqa_4bit_fwd(q.to(D), linhas[:, None], ind.to(D), .0625, None, nv.to(D), None, div, kv4=fmt)
        for c in range(Q):
            z = ind[c, 0, :nv[c]].long(); z = z[z >= 0]
            if not len(z): continue
            lg = q[c].double() @ ka[z].T * .0625; ref = lg.softmax(-1) @ va[z]
            if (o[c].cpu().double() - ref).abs().max() > .02 * va[z].abs().max() or (l[c].cpu().double() - lg.logsumexp(-1)).abs().max() > 1e-3: falha("atenção", nome, Q, H, K, div, c, (o[c].cpu().double() - ref).abs().max().item(), (l[c].cpu().double() - lg.logsumexp(-1)).abs().max().item()); break
    print(nome, f"bytes iguais à referência {iguais:.5%}, erro relativo médio {erro(got) / 2:.5f}", flush=True)
if not CPU:
    k, v = dados(N).cuda(), dados(N).cuda(); fp8 = torch.zeros(8, 512, 528, dtype=torch.uint8, device=D); kv4 = torch.zeros(8, 512, 288, dtype=torch.uint8, device=D); vg = torch.arange(N, device=D)

    def tempo(f, n):
        f(); gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            for _ in range(n): f()
        gr.replay(); torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(5): gr.replay()
        torch.cuda.synchronize(); return 1e6 * (time.perf_counter() - t) / n / 5

    for n in (1, 32, 2048):
        print(f"gravar {n}: INT8 {tempo(lambda: write_fp8_rows(k[:n], v[:n], fp8, vg[:n]), 20):.0f} us", *(f"{m} {tempo(lambda: C.write_4bit_rows(k[:n], v[:n], kv4, vg[:n], f), 20):.0f} us" for m, f in (("nvfp4", 1), ("int4", 2))))
    write_fp8_rows(k, v, fp8, vg); C.write_4bit_rows(k, v, kv4, vg, 1)
    for Q in (1, 2, 16, 32, 64, 2048):
        q = torch.randn(Q, 64, 256, device=D).to(bf); ind = torch.randint(0, N, (Q, 1, 2048), device=D).int(); nv = torch.full((Q,), 512, device=D).int(); n = 20 if Q < 2048 else 2
        print(f"ler {Q} consultas, 512 linhas: INT8 {tempo(lambda: T.triton_sparse_mqa_fp8_fwd(q, fp8.view(-1, 1, 528), ind, .0625, None, nv), n):.0f} us", *(f"{m} {tempo(lambda: T.triton_sparse_mqa_4bit_fwd(q, kv4.view(-1, 1, 288), ind, .0625, None, nv, kv4=f), n):.0f} us" for m, f in (("nvfp4", 1), ("int4", 2))), flush=True)
print("falhas:", ruim); sys.exit(bool(ruim))
