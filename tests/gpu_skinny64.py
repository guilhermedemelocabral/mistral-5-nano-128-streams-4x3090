"""Matriz densa INT8 com 64 linhas: um passe só (BM=64) contra as duas fatias de 32 e o Marlin. Uso: CUDA_VISIBLE_DEVICES=n gpu_skinny64.py FORMA..."""
import os, sys, itertools, time
os.environ["VLLM_SM86_SKINNY"] = "1"; os.environ["VLLM_SM86_SKINNY_MAX_ROWS"] = "64"
import torch
from vllm.model_executor.kernels.linear import sm86_skinny as S
from vllm.models.mistral.mistral_large5.nvidia.mxfp4_routed_experts import OnlineInt8MarlinLinearMethod as O
CFG = [(32, 64, 1, 4, 3), (32, 128, 1, 4, 2), (64, 64, 1, 4, 3), (64, 64, 1, 8, 3), (64, 64, 2, 4, 3), (32, 64, 2, 4, 3), (64, 128, 1, 8, 2), (32, 64, 4, 4, 3)]
def tempo(fn, reps=64):
    fn(0); fn(1); g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): [fn(i) for i in range(reps)]
    g.replay(); torch.cuda.synchronize(); m = 1e9
    for _ in range(5):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True); a.record(); g.replay(); b.record(); torch.cuda.synchronize(); m = min(m, a.elapsed_time(b) * 1e3 / reps)
    return m
S._warm_up = lambda d: None
for f in sys.argv[1:]:
    n, k = map(int, f.split("x")); c = max(2, min(12, (48 << 20) // (n * k) + 1)); ws = [torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * .02 for _ in range(c)]; mar = []
    for w in ws:
        l = torch.nn.Module(); m = O(); m._enabled = True; m._input_size_per_partition, m._output_size_per_partition = k, n
        l.weight = torch.nn.Parameter(w.clone(), requires_grad=False); m.process_weights_after_loading(l); mar.append((m, l))
    qs = [S.quantize_w8(w) for w in ws]; x = torch.randn(64, k, device="cuda", dtype=torch.bfloat16); ref = (x.double() @ qs[0][0].double().t()) * qs[0][1].double()
    fat = tempo(lambda i: S.skinny_rows(x, qs[i % c][0], scale=qs[i % c][1])); S.ENABLED, S.MAX_ROWS = False, 0; marlin = tempo(lambda i: mar[i % c][0].apply(mar[i % c][1], x)); S.ENABLED, S.MAX_ROWS = True, 64; r = []
    for cfg in CFG:
        if cfg[0] > n or cfg[1] * cfg[2] > k: continue
        t = tempo(lambda i: S.skinny_gemm_w8(x, *qs[i % c], cfg)); e = (S.skinny_gemm_w8(x, *qs[0], cfg).double() - ref).abs().max().item() / ref.abs().max().item(); r.append((round(t, 1), cfg, round(e, 5)))
    r.sort(); print(f, f"fatias {fat:.1f} | marlin {marlin:.1f} | um passe", r[:3], flush=True)
