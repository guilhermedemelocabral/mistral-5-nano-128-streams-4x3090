"""Especialistas MXFP4 num par de núcleos próprio para lotes pequenos: contra a conta em FP64 a partir dos códigos originais, contra o
Marlin, repetição bit a bit, linhas de enchimento (-1) e grafo CUDA; depois os tempos. Uso: CUDA_VISIBLE_DEVICES=n gpu_moe4.py [E=512]"""
import os, sys
os.environ["VLLM_SM86_MOE4"] = "1"
import torch
from vllm.model_executor.kernels.moe import sm86_moe4 as S
from vllm.model_executor.layers.fused_moe.activation import MoEActivation, ApplyMoEActivationConfig
from vllm.model_executor.layers.fused_moe.experts import marlin_moe as MM
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import prepare_moe_mxfp4_layer_for_marlin
from vllm.scalar_type import scalar_types
from types import SimpleNamespace as NS
E = int(sys.argv[1]) if len(sys.argv) > 1 else 512; K, N, T, LIM = 768, 1024, 10, 16.0; d = "cuda"; ruim = 0; torch.manual_seed(0)
VAL = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6], device=d, dtype=torch.float64); VAL = torch.cat([VAL, -VAL])


def pesos(n, k):
    c = torch.randint(0, 256, (E, n, k // 2), dtype=torch.uint8, device=d); e = torch.randint(118, 124, (E, n, k // 32), dtype=torch.uint8, device=d); return c, e


def denso(c, e, i):  # códigos originais -> matriz: o nibble baixo vem primeiro
    v = torch.stack([VAL[(c[i] & 15).long()], VAL[(c[i] >> 4).long()]], -1).flatten(-2); return v * torch.pow(2.0, e[i].double() - 127).repeat_interleave(32, -1)


c1, e1 = pesos(N, K); c2, e2 = pesos(K, N)
w1, w2, s1, s2, _, _ = prepare_moe_mxfp4_layer_for_marlin(NS(params_dtype=torch.bfloat16), c1, c2, e1, e2, None, None)
cfg = ApplyMoEActivationConfig(activation_clamped_relu2_limit=LIM)


def entrada(m, vazio=0):
    x = torch.randn(m, K, device=d, dtype=torch.bfloat16); ids = torch.stack([torch.randperm(E, device=d)[:T] for _ in range(m)]).int(); p = torch.rand(m, T, device=d); p = p / p.sum(-1, keepdim=True) * 3.16
    if vazio: ids[-vazio:] = -1; p[-vazio:] = 0
    return x, ids, p


def ref(x, ids, p):
    out = torch.zeros(x.shape[0], K, device=d, dtype=torch.float64)
    for m in range(x.shape[0]):
        for t in range(T):
            i = int(ids[m, t])
            if i < 0: continue
            a = (denso(c1, e1, i) @ x[m].double()).float().bfloat16(); a = (LIM * torch.tanh(a.float() / LIM)).bfloat16().relu().square(); out[m] += (denso(c2, e2, i) @ a.double()) * p[m, t].double()
    return out


def marlin(x, ids, p): return MM.fused_marlin_moe(x, w1, w2, None, None, s1, s2, p, ids, quant_type_id=scalar_types.float4_e2m1f.id, activation=MoEActivation.CLAMPED_RELU2_NO_MUL, activation_config=cfg)
def novo(x, ids, p): return S.moe4(x, w1, w2, s1, s2, p, ids, LIM)


os.environ["VLLM_SM86_MOE4"] = "0"; S.ENABLED = False
for m, v in [(1, 0), (2, 0), (3, 1), (8, 0), (16, 5), (32, 0)]:
    x, ids, p = entrada(m, v); r = ref(x, ids, p); a, b, k = novo(x, ids, p), novo(x, ids, p), marlin(x, ids, p); vale = (ids[:, 0] >= 0)[:, None]; k = torch.where(vale, k, 0); esc = r.abs().amax(-1, keepdim=True).clamp_min(1e-9)
    ea, ek = ((a.double() - r).abs() / esc).max().item(), ((k.double() - r).abs() / esc).max().item(); ok = ea <= max(1.1 * ek, 0.004) and torch.equal(a, b) and a.shape == (m, K)
    ruim += not ok; print(f"m={m} vazias={v}: erro relativo novo {ea:.5f}, marlin {ek:.5f}, repete {torch.equal(a, b)}", "" if ok else "RUIM", flush=True)
S.ENABLED = True
x, ids, p = entrada(2); g = torch.cuda.CUDAGraph(); novo(x, ids, p)
with torch.cuda.graph(g): y = MM.fused_marlin_moe(x, w1, w2, None, None, s1, s2, p, ids, quant_type_id=scalar_types.float4_e2m1f.id, activation=MoEActivation.CLAMPED_RELU2_NO_MUL, activation_config=cfg)
for _ in range(5):
    a, b, c = entrada(2); x.copy_(a); ids.copy_(b); p.copy_(c); g.replay(); torch.cuda.synchronize()
    if not torch.equal(y, novo(a, b, c)): ruim += 1; print("RUIM grafo")
chama = lambda x, i, p, **k: MM.fused_marlin_moe(x, w1, w2, None, None, s1, s2, p, i, quant_type_id=scalar_types.float4_e2m1f.id, activation=MoEActivation.CLAMPED_RELU2_NO_MUL, activation_config=cfg, activation_func=lambda *a, **k: 1 / 0, moe_sum=lambda *a, **k: 1 / 0, standard_hooks=True, **k)
x, ids, p = entrada(3); destino = torch.zeros_like(x); volta = chama(x, ids, p, output=destino)
if not (torch.equal(destino, novo(x, ids, p)) and torch.equal(volta, destino)): ruim += 1; print("RUIM destino")
x, ids, p = entrada(5); grande = marlin(x, ids, p); S.ENABLED = False
if not torch.equal(grande, marlin(x, ids, p)): ruim += 1; print("RUIM acima do teto")
S.ENABLED = True


def tempo(f, reps=40):
    f(0); g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): [f(i) for i in range(reps)]
    g.replay(); a, b = torch.cuda.Event(True), torch.cuda.Event(True); t = 1e9
    for _ in range(5): a.record(); g.replay(); b.record(); torch.cuda.synchronize(); t = min(t, a.elapsed_time(b) * 1e3 / reps)
    return t


for m in [1, 2, 3, 4, 6]:
    es = [entrada(m) for _ in range(8)]; S.ENABLED = False; t0 = tempo(lambda i: marlin(*es[i % 8])); t1 = tempo(lambda i: novo(*es[i % 8])); print(f"m={m}: marlin {t0:.1f} us, novo {t1:.1f} us", flush=True)
print("falhas:", ruim); sys.exit(bool(ruim))
