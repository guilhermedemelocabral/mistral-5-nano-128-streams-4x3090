"""Leitura de prompts em duas metades do lote ao mesmo tempo (VLLM_HYBRID_DBO_PREFILL): o corte cai entre dois pedidos ou dentro de um, cada metade leva os próprios pontos de retomada, e as duas trocas do bloco saem numa vez só, sem que a outra metade escreva por cima."""
from types import SimpleNamespace as N

import numpy as np
import pytest
import torch
from test_metades_hibrido import config, lote

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.models.mistral.mistral_large5.nvidia import merged_reduce as mr
from vllm.v1.worker import ubatching
from vllm.v1.worker.gpu import dp_utils
from vllm.v1.worker.gpu import ubatch_utils as uu
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor as D


@pytest.mark.parametrize("tokens,pontos,corte", [
    ([2048, 2048], None, 2048),
    ([1728, 1728, 576], None, 1728 + 256),            # dentro do segundo prompt, em múltiplo de 64 a partir do começo dele
    ([4032], None, 1984),                              # um prompt só: 31 x 64
    ([1] * 90 + [1728], None, 90 + 832),               # as linhas de escrita ficam na primeira metade
    ([4032], {5: {0: (1984, 9)}}, 1984 + 64),          # nunca em cima de um ponto de retomada: a segunda metade não saberia gravá-lo
    ([4032], {5: {0: (1920, 9)}}, 1984),
    ([1990, 2042], None, 1990),                        # perto do meio, prefere a divisa entre pedidos
    ([1] * 2000 + [40], None, 1020),                   # só linhas de um token no meio: a divisa já serve
])  # fmt: skip
def test_split_is_near_half_and_keeps_the_grid(tokens, pontos, corte):
    assert uu.prefill_split_point(np.array(tokens, np.int32), pontos) == corte


def leitura(tokens, pontos=None):
    n, t = len(tokens), sum(tokens)
    b = lote(n, n)
    inicio = np.concatenate(([0], np.cumsum(tokens))).astype(np.int32)
    b.num_scheduled_tokens, b.num_tokens, b.num_tokens_after_padding = np.array(tokens, np.int32), t, t
    b.query_start_loc, b.query_start_loc_np = torch.from_numpy(inicio.copy()), inicio
    b.input_ids = b.positions = torch.arange(t)
    b.is_padding, b.is_prefilling_np = torch.zeros(t, dtype=torch.bool), np.array([x > 1 for x in tokens])
    b.mamba_prefill_checkpoints = pontos
    return b


def parte(b, s):
    n = s.request_slice.stop - s.request_slice.start
    return uu._slice_input_batch(b, s, torch.zeros(n + 1, dtype=torch.int32), torch.zeros(n, dtype=torch.int32))


def test_a_cut_prompt_keeps_the_state_row_of_the_whole_step():
    """As duas metades usam a linha de estado do passo inteiro: a cópia do começo do passo pôs o estado ali, e a segunda metade lê o que a primeira deixou."""
    b = leitura([1, 100], {7: {1: (64, 90)}})
    b.seq_lens = torch.tensor([11, 700], dtype=torch.int32)
    a, c = (parte(b, s) for s in uu.create_ubatch_slices(b, 2, None, split_point=1 + 64 - 32))
    assert a.seq_lens.tolist() == [11, 700 - 68] and c.seq_lens.tolist() == [700]
    assert a.state_seq_lens.tolist() == [11, 700] and c.state_seq_lens.tolist() == [700]
    assert (a.first_req, c.first_req) == (0, 1)
    assert a.num_scheduled_tokens.tolist() == [1, 32] and c.num_scheduled_tokens.tolist() == [68]


def test_checkpoint_of_a_cut_prompt_goes_to_the_half_that_has_it():
    for ponto, dele, outro in ((64, 0, 1), (192, 1, 0)):
        b = leitura([1, 300], {7: {1: (ponto, 90)}})
        p = [parte(b, s) for s in uu.create_ubatch_slices(b, 2, None, split_point=1 + 128)]
        assert p[dele].mamba_prefill_checkpoints == {7: {1 - dele: (ponto - 128 * dele, 90)}}
        assert p[outro].mamba_prefill_checkpoints == {7: {}}


def test_state_rows_come_from_the_whole_step(monkeypatch):
    from vllm.v1.worker.gpu.model_states import mamba_hybrid as mh

    visto, alinhados = [], torch.zeros(1, 4, 2, dtype=torch.int32)
    m = mh.MambaHybridModelState.__new__(mh.MambaHybridModelState)
    m.__dict__.update(num_speculative_tokens=0, _mamba_num_accepted_tokens_batch=None, prefix_caching=True, recoverssm=None, _use_replayssm_trackers=False, _step_graphs=None, max_model_len=1000,
                      _mamba_ctx=N(mamba_group_ids=[0], aligned_state_indices=alinhados, compute_aligned_state_indices=lambda s, n, first_row=0: visto.append((s.tolist(), n, first_row)) or alinhados[:, first_row : first_row + n]))  # fmt: skip
    monkeypatch.setattr(mh, "build_attn_metadata", lambda **k: {})
    b = leitura([1, 100])
    b.seq_lens, b.seq_lens_cpu_upper_bound = torch.tensor([11, 700], dtype=torch.int32), torch.tensor([11, 700])
    for i, s in enumerate(uu.create_ubatch_slices(b, 2, None, split_point=33)):
        m.prepare_attn(parte(b, s), CUDAGraphMode.NONE, (torch.zeros(2, 4),), torch.zeros(1, 101), [[N(get_metadata_builder=lambda i: N(mamba_aligned_state_indices=None))]], None, ubatch_idx=i)
    assert visto == [([11, 700], 2, 0), ([700], 1, 1)]


def test_no_request_is_in_both_halves():
    b = leitura([1, 1, 40, 38])
    a, c = uu.create_ubatch_slices(b, 2, None, split_point=42)
    assert (a.request_slice, a.token_slice) == (slice(0, 3), slice(0, 42))
    assert (c.request_slice, c.token_slice) == (slice(3, 4), slice(42, 80))
    assert parte(b, a).num_scheduled_tokens.tolist() == [1, 1, 40] and parte(b, c).num_scheduled_tokens.tolist() == [38]


def test_each_half_takes_its_own_checkpoints():
    b = leitura([1, 1, 40, 38], {7: {2: (16, 90), 3: (32, 91)}, 8: {3: (32, 95)}})
    a, c = (parte(b, s) for s in uu.create_ubatch_slices(b, 2, None, split_point=42))
    assert a.mamba_prefill_checkpoints == {7: {2: (16, 90)}, 8: {}}
    assert c.mamba_prefill_checkpoints == {7: {0: (32, 91)}, 8: {0: (32, 95)}}
    assert b.mamba_prefill_checkpoints[7] == {2: (16, 90), 3: (32, 91)}


PC = dict(use_ubatching=True, enable_dbo=True, num_ubatches=2, ubatch_size=0, dbo_schedule="all-reduce-overlap", dbo_decode_token_threshold=1 << 20, dbo_prefill_token_threshold=2048)


@pytest.mark.parametrize("ligado,modo,tokens,le,metades", [
    ("1", CUDAGraphMode.NONE, 4096, True, 2),
    ("0", CUDAGraphMode.NONE, 4096, True, 1),
    ("1", CUDAGraphMode.NONE, 4096, False, 1),   # passo de aquecimento ou de medida de memória
    ("1", CUDAGraphMode.NONE, 1500, True, 1),    # abaixo do mínimo
    ("1", CUDAGraphMode.FULL, 4096, True, 1),    # passo com grafo gravado fica como está
])  # fmt: skip
def test_only_eager_reading_steps_split(monkeypatch, ligado, modo, tokens, le, metades):
    monkeypatch.setenv("VLLM_HYBRID_DBO_PREFILL", ligado)
    monkeypatch.setenv("VLLM_HYBRID_DBO", "1" if ligado == "0" else "0")

    def despacha(num_reqs, num_tokens, uniforme, num_active_loras, max_query_len=None, num_ubatches=1):
        assert num_ubatches == 1, "não procura grafo de metades"
        return D(cg_mode=modo, num_tokens=num_tokens, num_reqs=num_reqs)

    d, _ = dp_utils.dispatch_cg_and_sync_dp(N(dispatch=despacha), 2, tokens, None, 1, 0, parallel_config=N(**PC), allow_ubatching=True, uniform_decode=False, reads_prompts=le)
    assert (d.num_ubatches, d.cg_mode) == (metades, modo)


@pytest.mark.parametrize("ligado,mudanca,aceita", [
    ("1", {"prefill": 2048}, True), ("0", {"prefill": 2048}, False), ("1", {"prefill": 2048, "spec": N()}, False), ("1", {"prefill": 2048, "schedule": "dispatch-combine-overlap"}, False),
])  # fmt: skip
def test_hybrid_takes_prefill_halves_only_with_the_switch(monkeypatch, ligado, mudanca, aceita):
    monkeypatch.setenv("VLLM_HYBRID_DBO", "0")
    monkeypatch.setenv("VLLM_HYBRID_DBO_PREFILL", ligado)
    assert (not any("hybrid" in r for r in VllmConfig._get_dbo_unsupported_features(config(**mudanca)))) is aceita


def test_large_pair_goes_in_one_turn_and_survives_the_other_half(monkeypatch):
    """A saída dos especialistas mora no rascunho comum: a outra metade escreve ali assim que recebe a vez."""
    rascunho, ordem = torch.arange(8.0).view(2, 4), []

    def soma(x):
        ordem.append("troca")
        return lambda: x * 2  # a placa só lê a entrada depois, junto com a outra metade

    def passa(schedule=None):
        ordem.append("vez")
        rascunho.fill_(-1)

    monkeypatch.setattr(mr, "MAX_BYTES", 1)
    monkeypatch.setattr(mr, "dbo_enabled", lambda s=None: True)
    monkeypatch.setattr(mr, "dbo_switch_to_comm_sync", lambda schedule=None: ordem.append("fila"))
    monkeypatch.setattr(mr, "dbo_yield_and_switch_from_comm_to_compute", passa)
    monkeypatch.setattr(mr, "get_tp_group", lambda: N(device_communicator=N(all_reduce=soma)))
    a, b = mr.reduce_together(torch.ones(2, 16), rascunho)
    assert ordem == ["fila", "troca", "troca", "vez"]
    assert torch.equal(a(), torch.full((2, 16), 2.0))
    assert torch.equal(b(), torch.arange(8.0).view(2, 4) * 2)


def test_outside_halves_the_large_pair_is_unchanged(monkeypatch):
    feitas = []
    monkeypatch.setattr(mr, "MAX_BYTES", 1)
    monkeypatch.setattr(mr, "tensor_model_parallel_all_reduce", lambda x: feitas.append(x) or x)
    a, b = torch.ones(2, 16), torch.ones(2, 4)
    assert not ubatching.dbo_enabled()
    x, y = mr.reduce_together(a, b)
    assert x is a and y is b and len(feitas) == 2
