"""Metadados do passo gravados num grafo CUDA (v1/worker/gpu/step_graphs.py): grava na terceira vez que vê a chave, repete com conteúdo novo,
mantém viva a memória do host copiada durante a gravação, separa chaves, desiste sem quebrar se a função não puder ser gravada,
atualiza os campos de Python e, no modo de conferência, acusa valor de CPU que mudou sem estar na chave."""
import dataclasses, gc, sys, torch, triton, triton.language as tl
from vllm.utils.torch_utils import async_tensor_h2d, current_stream
from vllm.v1.worker.gpu.step_graphs import StepGraphs, tensor_key
d, ruim = torch.device("cuda"), 0
def erro(qual): global ruim; ruim += 1; print("RUIM:", qual)


@triton.jit
def soma(x_ptr, y_ptr, n, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B); m = i < n; tl.store(y_ptr + i, tl.load(x_ptr + i, mask=m, other=0) + 1, mask=m)


@dataclasses.dataclass
class Meta:
    fixo: torch.Tensor
    novo: torch.Tensor
    max_seq_len: int


with torch.inference_mode(), torch.cuda.stream(current_stream()):
    ent, sai, chamadas = torch.zeros(64, dtype=torch.int32, device=d), torch.zeros(64, dtype=torch.int32, device=d), [0]

    def monta(n, topo, peso=1):
        def f():
            chamadas[0] += 1; soma[(1,)](ent, sai, n, B=64); sai[n:].fill_(-1); masc = async_tensor_h2d([i % 3 for i in range(n)], d, torch.int32)
            m = Meta(sai[:n], torch.repeat_interleave(ent[:n], 2, output_size=2 * n) * peso + masc.repeat(2), topo); return {"a": m, "b": m, "c": Meta(sai[:n] // 2, masc, topo)}
        return f

    def confere(o, n, base, topo):
        x = torch.arange(n, device=d, dtype=torch.int32) + base; masc = torch.arange(n, device=d) % 3
        return torch.equal(o["a"].fixo, x + 1) and torch.equal(o["a"].novo, x.repeat_interleave(2) + masc.repeat(2)) and torch.equal(o["c"].fixo, (x + 1) // 2) and torch.equal(o["c"].novo, masc.int()) and bool((sai[n:] == -1).all()) \
            and o["a"].max_seq_len == o["c"].max_seq_len == topo and o["a"] is o["b"]

    G = StepGraphs()
    for passo in range(12):
        for n in (4, 7):
            ent.copy_(torch.arange(64, device=d) + 100 * passo + n); o = G.run((tensor_key(ent), n), monta(n, passo), {"max_seq_len": passo}); gc.collect(); lixo = [torch.full((64,), 77, dtype=torch.int32).pin_memory() for _ in range(20)]
            if not confere(o, n, 100 * passo + n, passo): erro(f"conteúdo no passo {passo}, n={n}")
    if chamadas[0] != 6 or G.captured != 2 or G.replayed != 20: erro(f"chamadas {chamadas[0]}, gravados {G.captured}, repetidos {G.replayed}")
    chamadas[0] = 0
    for passo in range(5): G.run(None, monta(4, 0), {})
    if chamadas[0] != 5: erro("chave nula tem de rodar sempre a função")
    teimosa = lambda: (monta(4, 0)(), int(ent.sum().item()))[1]
    for passo in range(6):
        ent.fill_(passo)
        if G.run("sinc", teimosa, {}) != 64 * passo: erro("função que sincroniza")
    if G.captured != 2 or not confere((ent.copy_(torch.arange(64, device=d) + 5), G.run((tensor_key(ent), 4), monta(4, 9), {"max_seq_len": 9}))[1], 4, 5, 9): erro("grafos bons depois da desistência")
    C = StepGraphs(check=True)
    for passo in range(6): ent.copy_(torch.arange(64, device=d) + passo); o = C.run("ok", monta(4, passo), {"max_seq_len": passo}, watch=lambda: {"sai": sai})
    if C.checked != 4 or not confere(o, 4, 5, 5): erro(f"conferidos {C.checked}")
    try:
        for passo in range(6): C.run("ruim", monta(4, 0, peso=passo), {}); 
        erro("a conferência não viu o valor de CPU fora da chave")
    except RuntimeError as e: print("conferência acusou:", str(e)[:120])
print("falhas:", ruim); sys.exit(ruim > 0)
