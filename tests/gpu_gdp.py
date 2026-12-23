"""Núcleo próprio da camada recorrente (GDP) na leitura: convolução + regra + estados num par de lançamentos. Confere contra a definição escrita em
NumPy de precisão dupla e contra a pilha Triton de hoje; partir a sequência em qualquer ponto tem de dar os MESMOS bits; o ponto de cache salvo no
meio tem de ser igual, bit a bit, ao estado de quem parou ali; e mede os dois. Uma placa só. Uso: gpu_gdp.py [rodadas=24]"""
import sys, time
import numpy as np, torch
from vllm.model_executor.kernels.linear import sm86_gdp
from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn
from vllm.models.mistral.mistral_large5.nvidia.gdp import gated_delta_net_prefill
from vllm.models.mistral.mistral_large5.nvidia.gdp_log_decay import gdp_gates
from vllm.v1.attention.backends.utils import compute_causal_conv1d_metadata

HD, K, V, H, DIM, d = 6, 128, 64, 3, 6 * 128 + 3 * 6 * (128 + 64), torch.device("cuda", 0)
torch.cuda.set_per_process_memory_fraction(.035, d)  # cabe ao lado da produção parada
f64 = lambda t: t.float().cpu().numpy().astype(np.float64)
bf = lambda a: torch.tensor(a, dtype=torch.float32).to(torch.bfloat16).to(d)


def cena(i, lens, linhas=9):
    g = np.random.default_rng(i); n = sum(lens); c = {}
    c["x"] = bf(g.normal(size=(n, DIM)) * [1, .2, 4][i % 3]); c["w"] = bf(g.normal(size=(DIM, 4)) * .5 + [0, 0, 0, .7]); c["decay"] = bf(g.normal(size=(n, HD)) * 2 - [2, 6, 0][i % 3])
    c["beta"] = bf(g.normal(size=(n, HD * H)) * 3); c["a_log"] = torch.tensor(g.normal(size=HD) * .5, dtype=torch.float32, device=d); c["dt"] = torch.tensor(g.normal(size=HD), dtype=torch.float32, device=d)
    c["conv"] = bf(g.normal(size=(linhas, DIM, 4))); c["ssm"] = torch.tensor(g.normal(size=(linhas, HD, V, K)), dtype=torch.float32, device=d)
    c["rows"] = torch.tensor(g.permutation(np.arange(1, linhas))[: len(lens)], dtype=torch.int32, device=d); c["tem"] = torch.tensor(g.random(len(lens)) < .6, device=d); c["cu"] = torch.tensor(np.cumsum([0, *lens]), dtype=torch.int32, device=d)
    return c


def nucleo(c, ck=None, lb=None):
    conv, ssm = c["conv"].clone(), c["ssm"].clone(); out = torch.full((c["x"].shape[0], HD, V), 7., dtype=torch.bfloat16, device=d)
    global Y; Y = sm86_gdp.prefill(c["x"], c["w"], conv, c["decay"], c["beta"], c["a_log"], c["dt"], lb, ssm, c["rows"], c["tem"], c["cu"], out, *(ck or (None, None)))
    return out, conv, ssm


def convolucao_triton(c, conv):
    m = type("M", (), {})(); m.nums_dict, m.batch_ptr, m.token_chunk_offset_ptr = compute_causal_conv1d_metadata(c["cu"].cpu(), device=d)
    return causal_conv1d_fn(c["x"].transpose(0, 1), c["w"], None, activation="silu", conv_states=conv, has_initial_state=c["tem"], cache_indices=c["rows"], query_start_loc=c["cu"], metadata=m).transpose(0, 1)


def definicao(c, yt, lb=None):
    yt = f64(yt)
    x, w, conv0, ssm = f64(c["x"]), f64(c["w"]), f64(c["conv"]), f64(c["ssm"]); al, dt, dec, be = (f64(c[k]) for k in ("a_log", "dt", "decay", "beta")); out = np.zeros((len(x), HD, V)); conv = conv0.copy(); cu = c["cu"].tolist()
    for s, (row, tem) in enumerate(zip(c["rows"].tolist(), c["tem"].tolist())):
        a, b = cu[s], cu[s + 1]
        if a == b: continue
        hist = np.concatenate([conv0[row, :, :3].T if tem else np.zeros((3, DIM)), x[a:b]]); conv[row, :, :3] = hist[-3:].T
        y = sum(hist[j : j + b - a] * w[:, j] for j in range(4)); y = y / (1 + np.exp(-y)); assert np.abs(y - yt[a:b]).max() <= 2**-7 * np.abs(y).max(); y = yt[a:b]  # a do núcleo, conferida
        q, k, v = y[:, : HD * K].reshape(-1, HD, K), y[:, HD * K : HD * K * (1 + H)].reshape(-1, HD, H, K), y[:, HD * K * (1 + H) :].reshape(-1, HD, H, V); S = ssm[row] if tem else np.zeros((HD, V, K))
        for t in range(b - a):
            g = -np.exp(al) * np.log1p(np.exp(dec[a + t] + dt)); S = S * np.exp(np.maximum(g, lb) if lb is not None else g)[:, None, None]
            for u in range(H):
                kk = k[t, :, u] / np.sqrt((k[t, :, u] ** 2).sum(-1, keepdims=True) + 1e-6); r = (v[t, :, u] - np.einsum("hvk,hk->hv", S, kk)) / (1 + np.exp(-be[a + t].reshape(HD, H)[:, u : u + 1])); S = S + r[..., None] * kk[:, None]
            out[a + t] = np.einsum("hvk,hk->hv", S, q[t] / np.sqrt((q[t] ** 2).sum(-1, keepdims=True) + 1e-6) / np.sqrt(K))
        ssm[row] = S
    return out, conv, ssm


def triton_hoje(c, lb=None):
    conv, ssm = c["conv"].clone(), c["ssm"].clone(); y = convolucao_triton(c, conv)
    q, k, v = y.split([HD * K, HD * K * H, HD * V * H], -1); n = len(y); r = c["rows"].long(); s0 = ssm[r]; s0[~c["tem"]] = 0; g, b = gdp_gates(c["a_log"], c["decay"], c["dt"], c["beta"].unflatten(-1, (HD, H)), lb)
    o, f = gated_delta_net_prefill(q.view(n, HD, K), k.view(n, HD, H, K), v.view(n, HD, H, V), g, b, s0, c["cu"]); ssm[r] = f.to(ssm.dtype); return o, conv, ssm


def erro(a, b): return float(np.abs(f64(a) - b).max() / (np.abs(b).max() + 1e-30))


falhas = 0; pior = {"núcleo": 0., "triton": 0.}
def exige(ok, *m):
    global falhas
    if not ok: falhas += 1; print("RUIM", *m, flush=True)


for i in range(int(sys.argv[1]) if len(sys.argv) > 1 else 24):
    g = np.random.default_rng(1000 + i); lens = [[1], [2], [3], [14], [65], [320], [1, 40, 1], [5, 64, 2, 130], [17, 1, 1, 1, 200, 3]][i % 9]; lb = -.05 if i % 5 == 4 else None; c = cena(i, lens); N = sum(lens)
    out, conv, ssm = nucleo(c, lb=lb); yn, yt = Y, convolucao_triton(c, c["conv"].clone()); ro, rc, rs = definicao(c, yn, lb); dif = (yn != yt).float().mean().item(); exige(dif < 2e-3 and ((yn.float() - yt.float()).abs() <= yt.float().abs() * 2**-7 + 1e-30).all(), i, "convolução", dif); to, tc, ts = triton_hoje(c, lb); usadas = c["rows"].tolist(); outras = [r for r in range(9) if r not in usadas]
    e = max(erro(out, ro), erro(ssm[usadas], rs[usadas])); et = max(erro(to, ro), erro(ts[usadas], rs[usadas])); pior["núcleo"], pior["triton"] = max(pior["núcleo"], e), max(pior["triton"], et)
    if et > 1e-2: print("triton longe da definição:", i, lens, "lb", lb, "saída", erro(to, ro), "estado", erro(ts[usadas], rs[usadas]), "por sequência", [round(erro(ts[u], rs[u]), 6) for u in usadas], flush=True)
    exige(e < 6e-3, i, lens, "erro", e, "triton", et); exige(erro(ssm[usadas], rs[usadas]) < 2e-5, i, "estado", erro(ssm[usadas], rs[usadas]))
    exige(torch.equal(conv[:, :, :3], tc[:, :, :3]), i, "estado da convolução"); exige(torch.equal(ssm[outras], c["ssm"][outras]) and torch.equal(conv[outras], c["conv"][outras]), i, "mexeu em linha alheia")
    for corte in sorted({1, 2, 3, 63, 64, 128, *g.integers(1, max(2, N), 3).tolist()}):  # sequência única partida em dois passos e ponto de cache no meio
        if len(lens) > 1 or corte >= N: continue
        c1 = c | {k: c[k][:corte] for k in ("x", "decay", "beta")} | {"cu": torch.tensor([0, corte], dtype=torch.int32, device=d)}; o1, v1, s1 = nucleo(c1, lb=lb)
        c2 = c | {k: c[k][corte:] for k in ("x", "decay", "beta")} | {"cu": torch.tensor([0, N - corte], dtype=torch.int32, device=d), "conv": v1, "ssm": s1, "tem": torch.ones(1, dtype=torch.bool, device=d)}; o2, v2, s2 = nucleo(c2, lb=lb); r = usadas[0]
        exige(torch.equal(torch.cat([o1, o2]), out) and torch.equal(s2[r], ssm[r]) and torch.equal(v2[r, :, :3], conv[r, :, :3]), i, "partida em", corte)
        if corte >= 3:
            livre = outras[1]; o3, v3, s3 = nucleo(c, (torch.tensor([corte], dtype=torch.int32, device=d), torch.tensor([livre], dtype=torch.int32, device=d)), lb)
            exige(torch.equal(o3, out) and torch.equal(s3[r], ssm[r]) and torch.equal(s3[livre], s1[r]) and torch.equal(v3[livre, :, :3], v1[r, :, :3]), i, "ponto de cache em", corte)
    if len(lens) > 1:  # várias juntas = cada uma sozinha
        cu = c["cu"].tolist()
        for s in range(len(lens)):
            a, b = cu[s], cu[s + 1]; o1, v1, s1 = nucleo(c | {k: c[k][a:b] for k in ("x", "decay", "beta")} | {"cu": torch.tensor([0, b - a], dtype=torch.int32, device=d), "rows": c["rows"][s : s + 1], "tem": c["tem"][s : s + 1]}, lb=lb)
            exige(torch.equal(o1, out[a:b]) and torch.equal(s1[usadas[s]], ssm[usadas[s]]), i, "junta x sozinha", s)
print("pior erro relativo contra a definição:", {k: f"{v:.1e}" for k, v in pior.items()}, flush=True)
for n in (1, 14, 64, 320, 1024, 2048, 4096):
    c = cena(2, [n]); t = {}
    for nome, fn in (("núcleo", nucleo), ("triton", triton_hoje)):
        [fn(c) for _ in range(3)]; torch.cuda.synchronize(); a, b = torch.cuda.Event(True), torch.cuda.Event(True); t0 = time.perf_counter(); a.record(); [fn(c) for _ in range(12)]; b.record(); cpu = time.perf_counter() - t0; torch.cuda.synchronize(); t[nome] = (round(cpu / 12 * 1e6), round(a.elapsed_time(b) / 12 * 1e3))
    print(f"{n:5d} tokens, us (CPU, placa):", t, flush=True)
print("falhas:", falhas, "OK" if not falhas else "RUIM")
