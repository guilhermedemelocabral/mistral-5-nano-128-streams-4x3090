"""Fatias do núcleo enxuto na placa: iguais às de 32 linhas feitas à parte, reprodução em grafo e tempo contra o caminho normal. Uso: CUDA_VISIBLE_DEVICES=n python gpu_skinny_fatias.py"""
import os, sys, time
os.environ["VLLM_SM86_SKINNY"] = "1"; os.environ["VLLM_SM86_SKINNY_MAX_ROWS"] = "128"
import torch
import torch.nn.functional as F
from vllm.model_executor.kernels.linear import sm86_skinny as S
torch.manual_seed(0); d = "cuda"; ruim = 0; soma = {}; dif = []


def tempo(f, n=30):
    """Tempo na placa por chamada: n chamadas gravadas num grafo, como no servidor; fora dele o que se mede é o disparo pelo processador."""
    f(); g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(n): f()
    g.replay(); torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(5): g.replay()
    torch.cuda.synchronize(); return 1e6 * (time.perf_counter() - t) / n / 5


for w8, planos in ((True, S.PLANS_W8), (False, S.PLANS)):
    for (n, k) in planos:
        w = torch.randn(n, k, device=d, dtype=torch.bfloat16) * .02
        q, e = S.quantize_w8(w) if w8 else (w, None)
        for m in (32, 48, 64, 96, 128):
            x = torch.randn(m, k, device=d, dtype=torch.bfloat16); y = S.skinny_rows(x, q, scale=e)
            normal = (lambda: F.linear(x, q.to(x.dtype)).mul_(e)) if w8 else (lambda: F.linear(x, q))
            if y is None: soma.setdefault((w8, m), []).append((n, k, None, tempo(normal))); continue
            partes = torch.cat([S.skinny_rows(p.contiguous(), q, scale=e) for p in x.split(32)]); ref = (x.double() @ q.double().t()) * (e.double() if w8 else 1)
            err = lambda z: ((z.double() - ref).abs().max().item(), (z.double() - ref).abs().mean().item()); (a1, a2), (b1, b2) = err(y), err(partes); um = 64 in planos[(n, k)]
            # Fatias iguais dão os mesmos bits; um passe de 64 soma em outra ordem: o erro contra a conta exata não pode crescer.
            if not (um or torch.equal(y, partes)) or a1 > ref.abs().max() / 200 or a2 > 1.01 * b2: ruim += 1; print("RUIM", w8, n, k, m, f"erro médio {a2:.3e} contra {b2:.3e}, pior {a1:.3e} contra {b1:.3e}")
            if um and m == 64: dif.append(f"{n}x{k}: {(y != partes).float().mean().item():.1e} diferentes, erro médio {a2 / b2:.4f}x")
            soma.setdefault((w8, m), []).append((n, k, tempo(lambda: S.skinny_rows(x, q, scale=e)), tempo(normal)))
        x = torch.randn(48, k, device=d, dtype=torch.bfloat16); g = torch.cuda.CUDAGraph()
        if S.skinny_rows(x, q, scale=e) is None: continue
        with torch.cuda.graph(g): y = S.skinny_rows(x, q, scale=e)
        for i in range(3):
            x.copy_(torch.randn_like(x)); g.replay(); torch.cuda.synchronize()
            if not torch.equal(y, S.skinny_rows(x, q, scale=e)): ruim += 1; print("RUIM grafo", w8, n, k)
for (w8, m), v in soma.items():
    print("INT8" if w8 else "BF16", m, "linhas |", " ".join(f"{n}x{k}: {'sem plano' if a is None else round(a)}/{round(b)}us" for n, k, a, b in v))
print("um passe contra fatias |", " | ".join(dif)); print("falhas:", ruim); sys.exit(bool(ruim))
