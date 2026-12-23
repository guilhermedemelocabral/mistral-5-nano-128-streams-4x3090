"""Leitura com o KV juntado (DCP) e MTP ligado: pedidos que só conferem o rascunho (2 tokens) nunca entram nela. O tamanho deles na placa é corrigido depois
da conta da CPU, e a rota junta exatamente as linhas que a CPU contou: em 2026-12-22 o servidor do modo agente caiu no aquecimento por isso."""
from types import SimpleNamespace as S

import numpy as np
import pytest
import torch

from vllm.models.mistral.mistral_large5.nvidia import sparse_mqa as m


@pytest.fixture
def constroi(monkeypatch):
    monkeypatch.setenv("VLLM_ML5_KV_4BIT", "int4")
    monkeypatch.setenv("VLLM_ML5_DCP_PREFILL_ROWS", "49152")
    monkeypatch.setenv("VLLM_SPARSE_MQA_TIGHT_WORKSPACE", "1")

    def f(rascunho, lens, novos):
        spec = None if rascunho is None else S(num_speculative_tokens=rascunho, max_num_new_slots_for_drafting=0)
        cfg = S(attention_config=S(sparse_mla_prefill_workspace_factor=2), model_config=S(max_model_len=1 << 20, get_num_attention_heads=lambda p: 8),
                parallel_config=S(decode_context_parallel_size=4, cp_kv_cache_interleave_size=1), scheduler_config=S(max_num_batched_tokens=2048), speculative_config=spec)
        b = m.SparseMQAMetadataBuilder(S(dtype=torch.uint8), ["c"], cfg, torch.device("cpu"))
        b._build_prefill = lambda com, primeiro, quantos, tokens: (primeiro, quantos, tokens)
        sl = torch.tensor(lens, dtype=torch.int32); q0 = torch.tensor(np.cumsum([0, *novos]), dtype=torch.int32)
        return b.build(0, S(num_actual_tokens=int(q0[-1]), block_table_tensor=None, slot_mapping=None, token_to_req_indices=lambda _: None, dcp_local_seq_lens=sl, max_query_len=max(novos),
                            num_reqs=len(lens), query_start_loc_cpu=q0, seq_lens_cpu_upper_bound=sl, seq_lens=sl, is_prefilling=None))
    return f


def test_so_conferencia_de_rascunho_nao_junta_nada(constroi):
    assert constroi(1, [100, 90], [2, 2]).prefill is None


def test_rascunho_e_passo_simples_curtos_ficam_no_caminho_antigo(constroi):
    assert constroi(1, [100, 40], [2, 1]).prefill is None


def test_prompt_no_mesmo_passo_ainda_e_juntado(constroi):
    md = constroi(1, [100, 40, 3000], [2, 1, 1500])
    assert (md.prefill, md.num_fp8_tokens) == ((2, 1, 3), 3)


def test_sem_rascunho_nada_muda(constroi):
    md = constroi(None, [100, 3000], [1, 1500])
    assert (md.prefill, md.num_fp8_tokens) == ((1, 1, 1), 1)
