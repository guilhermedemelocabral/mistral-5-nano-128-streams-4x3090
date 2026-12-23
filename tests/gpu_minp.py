"""min_p em paralelo: mesmo resultado, bit a bit, que o kernel de uma CTA por linha. Uso: CUDA_VISIBLE_DEVICES=n python gpu_minp.py"""
import sys, torch
from vllm.v1.worker.gpu.sample import min_p as M
torch.manual_seed(0); ruim = 0; d = "cuda"
for m, v, dt in [(1, 262144, torch.float32), (2, 262144, torch.float32), (32, 262144, torch.float32), (5, 100003, torch.float32), (3, 77, torch.float32), (2, 262144, torch.bfloat16)]:
    a = (torch.randn(m, v, device=d) * 4).to(dt); a[0, 5] = float("-inf"); a[m - 1, v - 1] = 40; b = a.clone(); mp = torch.tensor([0.05, 0.0, 0.5, 1.0], device=d); ix = torch.arange(m, device=d, dtype=torch.int32) % 4
    M._min_p_kernel[(m,)](a, a.stride(0), ix, mp, v, BLOCK_SIZE=1024); M.apply_min_p_parallel(b, ix, mp)
    if not torch.equal(a, b): ruim += 1; print("RUIM", m, v, dt, (a != b).sum().item())
    if m > 1 and not torch.equal(b[1], b[1].clone()): ruim += 1
a = torch.randn(2, 262144, device=d); mp = torch.tensor([.05], device=d); ix = torch.zeros(2, dtype=torch.int32, device=d)
def t(f):
    f(); torch.cuda.synchronize(); s, e = torch.cuda.Event(True), torch.cuda.Event(True); s.record(); [f() for _ in range(50)]; e.record(); torch.cuda.synchronize(); return s.elapsed_time(e) * 20
print("us: uma CTA %.1f | paralelo %.1f" % (t(lambda: M._min_p_kernel[(2,)](a, a.stride(0), ix, mp, 262144, BLOCK_SIZE=1024)), t(lambda: M.apply_min_p_parallel(a, ix, mp)))); print("falhas:", ruim); sys.exit(bool(ruim))
