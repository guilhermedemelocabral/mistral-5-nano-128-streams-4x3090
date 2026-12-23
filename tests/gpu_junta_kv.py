"""Uma placa, sem servidor: na leitura com DCP, juntar as linhas de KV de 4 bits dos prompts e atender só as cabeças próprias tem de dar o mesmo que uma placa só com o KV inteiro.
Quatro ranks simulados um a um: a primeira passada grava as linhas de cada um, a segunda recebe as de todos. Cada rank só conhece as escolhas do indexador que ele guarda, como no servidor. O que sobra das páginas é lixo. Passa pelo construtor de metadados e pelo forward de verdade. ~40 s"""
import os, sys, time
os.environ.update(VLLM_ML5_KV_4BIT="int4", VLLM_SPARSE_MQA_TIGHT_WORKSPACE="1", VLLM_ML5_DCP_PREFILL_ROWS="24576")
from types import SimpleNamespace as S
import numpy as np, torch
from vllm.models.mistral.mistral_large5.nvidia import sparse_mqa as m, sparse_mqa_triton as T
from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa_4bit_cache import unpack_4bit_rows, write_4bit_rows
from vllm.v1.attention.backends.mla.sparse_utils import triton_convert_req_index_to_global_index as converte
from vllm.v1.worker.workspace import init_workspace_manager
d = torch.device("cuda", 0); torch.cuda.set_device(0); init_workspace_manager(d); g = torch.Generator(d).manual_seed(3); N, H, K, PAG, ruim = 4, 4, 2048, 576, 0
def confere(nome, ok, extra=""):
    global ruim; ruim += not ok; print(("ok    " if ok else "FALHA ") + nome, extra, flush=True)
def cache_de(k, v, donos, r, w, intercala):  # (cache em páginas embaralhadas, tabela) com as linhas do rank r de cada pedido
    tab, tot, partes = [], 0, []
    for a, b in donos:
        p = torch.arange(b - a, device=d); meu = a + p[(p // intercala) % w == r]; n = (len(meu) + PAG - 1) // PAG; partes.append((meu, tot)); tab.append(range(tot, tot + n)); tot += n
    ordem = torch.randperm(tot, generator=g, device=d); c = torch.randint(0, 256, (tot, PAG, 288), dtype=torch.uint8, device=d, generator=g); t = torch.zeros((len(donos), max(map(len, tab)) + 1), dtype=torch.int32, device=d)
    for i, (meu, ini) in enumerate(partes):
        pos = torch.arange(len(meu), device=d); write_4bit_rows(k[meu], v[meu], c, ordem[ini + pos // PAG] * PAG + pos % PAG, 2); t[i, : len(tab[i])] = ordem[torch.tensor(list(tab[i]), dtype=torch.long, device=d)].int()
    return c, t
def caso(nome, lens, novos, intercala, espera, linhas=None):
    """lens: contexto de cada pedido; novos: tokens dele neste passo (1 = decode). espera: tokens que ficam no caminho antigo."""
    fim = np.cumsum([0, *lens]); donos = list(zip(fim[:-1], fim[1:])); n = int(fim[-1]); k, v = (torch.randn(n, 256, device=d, generator=g).bfloat16() * 3 for _ in range(2)); q0 = np.cumsum([0, *novos]); nt = int(q0[-1])
    q = torch.randn(nt, H * N, 256, device=d, generator=g).bfloat16() * 2; tr = torch.repeat_interleave(torch.arange(len(lens), device=d), torch.tensor(novos, device=d)).int(); top = torch.full((nt, K), -1, dtype=torch.int32, device=d)
    for i in range(len(lens)):
        for j in range(novos[i]): c = lens[i] - novos[i] + j + 1; e = torch.randperm(c, device=d, generator=g)[:K]; top[q0[i] + j, : len(e)] = e.int()
    c1, t1 = cache_de(k, v, donos, 0, 1, 1); li, passo = m.flat_kv_row_view(c1, PAG); idx, cnt = converte(tr, t1, top, BLOCK_SIZE=PAG, BLOCK_STRIDE_ROWS=passo, NUM_TOPK_TOKENS=K, return_valid_counts=True)
    certo = T.triton_sparse_mqa_4bit_fwd(q, li.unsqueeze(1), idx.unsqueeze(1), 0.0625, None, cnt, kv4=2)[0]
    b = object.__new__(m.SparseMQAMetadataBuilder); cfg = S(attention_config=S(sparse_mla_prefill_workspace_factor=2), model_config=S(max_model_len=1 << 20), parallel_config=S(decode_context_parallel_size=N)); linhas = linhas or m._prefill_workspace_rows(cfg)
    b.__dict__.update(dcp_size=N, dcp_interleave=intercala, is_fp8=True, workspace_rows=linhas, rows_per_prefill_query=m.DCP_ROWS_PER_PREFILL_QUERY, device=d, token_to_req_buffer=None, reorder_batch_threshold=1, decode_query_len=1)
    vistas, saidas = {}, []
    for passada in range(2):
        for r in range(N):
            cr, tab = cache_de_r[r] if passada else cache_de_r.setdefault(r, cache_de(k, v, donos, r, N, intercala)); sl = torch.tensor(lens, dtype=torch.int32)
            com = S(num_actual_tokens=nt, block_table_tensor=tab, slot_mapping=None, token_to_req_indices=lambda _: tr, dcp_local_seq_lens=sl, max_query_len=max(novos), num_reqs=len(lens), query_start_loc_cpu=torch.tensor(q0, dtype=torch.int32), seq_lens_cpu_upper_bound=sl, seq_lens=sl.to(d), is_prefilling=None)
            md = b.build(0, com); im = object.__new__(m.SparseMQAImpl); velho = []
            def junta(x, r=r, cont=[0]): vistas[(r, cont[0])] = x.clone(); y = torch.cat([vistas.get((j, cont[0]), x) for j in range(N)]); cont[0] += 1; return y
            def antigo(qq, rows, ttr, bt, tk, ps, bs): velho.append(len(qq)); return certo[: len(qq), r * H : (r + 1) * H]
            im.__dict__.update(dcp_world_size=N, dcp_rank=r, kv4=2, is_fp8=True, scale=0.0625, cp_kv_cache_interleave_size=intercala, prefill_kernel=T.triton_sparse_mqa_fwd, workspace_spec=((linhas, 1, 512), torch.bfloat16), _gather_contexts=junta, _forward_dcp=antigo)
            out = torch.full((nt, H, 256), float("nan"), dtype=torch.bfloat16, device=d); im.forward(S(topk_indices_buffer=torch.where((top // intercala) % N == r, top, -1)), q[:, r * H : (r + 1) * H].contiguous(), None, None, cr[:, None], md, out)
            if passada: saidas.append((out, sum(velho)))
    for r, (out, velho) in enumerate(saidas):
        e = certo[:, r * H : (r + 1) * H].float(); erro = ((out.float() - e).abs().max() / e.abs().max()).item(); confere(f"{nome}, rank {r}", velho == espera and erro < 0.012, f"antigo {velho} tokens, erro relativo máximo {erro:.4f}")
x = torch.randn(1000, 512, device=d).bfloat16() * 5; c = torch.zeros((2, 576, 288), dtype=torch.uint8, device=d); write_4bit_rows(x[:, :256], x[:, 256:], c, torch.arange(1000, device=d), 2)
from kv4_ref import abre
y = unpack_4bit_rows(c.view(-1, 288)[:1000], torch.empty((1000, 1, 512), dtype=torch.bfloat16, device=d), 2)[:, 0]; confere("linhas abertas iguais à referência", torch.equal(y.float().cpu(), torch.cat(abre(c.view(-1, 288)[:1000].cpu(), "int4"), -1).float()))
for nome, *a in (("um prompt", [5000], [2000], 1, 0), ("dois prompts e três decodes", [900, 3001, 77, 7003, 4098], [1, 1, 1, 1500, 1800], 1, 3), ("dois grupos no mesmo passo", [17001, 9002], [600, 900], 1, 0), ("intercalado de 64 em 64", [130, 5003], [1, 2000], 64, 1), ("contexto que não cabe: tudo pelo caminho antigo", [40000, 3000], [900, 900], 1, 1800), ("contexto maior do que o mapa de bits cobre", [140000], [2300], 1, 2300, 262144)):
    cache_de_r = {}; t0 = time.time(); caso(nome, *a)
print("FALHAS:" if ruim else "TUDO OK", ruim); sys.exit(bool(ruim))
