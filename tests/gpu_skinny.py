"""Correção da GEMM enxuta na placa: contra a soma em FP32, repetição bit a bit e reprodução em grafo. Uso: CUDA_VISIBLE_DEVICES=n python gpu_skinny.py"""
import itertools, os, sys
os.environ["VLLM_SM86_SKINNY"] = "1"
import torch
from vllm.model_executor.kernels.linear import sm86_skinny as S
FORMAS = [tuple(map(int, a.split('x'))) for a in sys.argv[1:]] or [(48, 3072), (512, 3072), (132, 3072), (768, 3072), (3072, 768)]
torch.manual_seed(0); ruim = 0; d = "cuda"
for (n, k), m, sk, (bn, bk), fp32 in itertools.product(FORMAS, [1, 2, 3, 8, 16, 17, 32], [1, 4, 8], [(16, 64), (32, 128)], [False, True]):
    x = torch.randn(m, k, device=d, dtype=torch.bfloat16); w = torch.randn(n, k, device=d, dtype=torch.bfloat16) * .02
    ref = x.double() @ w.double().t(); cfg = (bn, bk, sk, 2, 3)
    a = S.skinny_gemm(x, w, cfg, fp32=fp32); b = S.skinny_gemm(x, w, cfg, fp32=fp32)
    e = (a.double() - ref).abs().max().item(); soma = (x.double().abs() @ w.double().abs().t()).max().item(); lim = soma * 6e-8 * k ** .5 + (0 if fp32 else ref.abs().max().item() / 200)  # erro típico de uma soma de k termos em FP32
    if e > lim or not torch.equal(a, b) or a.shape != (m, n): ruim += 1; print("RUIM", n, k, m, cfg, fp32, e, lim, torch.equal(a, b))
x = torch.randn(4, 3072, device=d, dtype=torch.bfloat16); w = torch.randn(48, 3072, device=d, dtype=torch.bfloat16); cfg = (16, 64, 8, 2, 3)
S.skinny_gemm(x, w, cfg); g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g): y = S.skinny_gemm(x, w, cfg)
for i in range(5):
    x.copy_(torch.randn_like(x)); g.replay(); torch.cuda.synchronize(); z = S.skinny_gemm(x, w, cfg)
    if not torch.equal(y, z): ruim += 1; print("RUIM grafo", i)
for (n, k), m, sk in itertools.product(FORMAS, [1, 2, 16, 17, 32], [1, 4]):
    x = torch.randn(m, k, device=d, dtype=torch.bfloat16); q, e = S.quantize_w8(torch.randn(n, k, device=d, dtype=torch.bfloat16) * .02); ref = (x.double() @ q.double().t()) * e.double()
    a = S.skinny_gemm_w8(x, q, e, (32, 128, sk, 2, 3)); b = S.skinny_gemm_w8(x, q, e, (32, 128, sk, 2, 3))
    if (a.double() - ref).abs().max() > ref.abs().max() / 200 or not torch.equal(a, b): ruim += 1; print("RUIM w8", n, k, m, sk)
    if m == 32: g = S.sm86_skinny_w8_linear(x.repeat(4, 1), q, e); ruim += int((g[:32].double() - ref).abs().max() > ref.abs().max() / 100)
print("falhas:", ruim); sys.exit(bool(ruim))
