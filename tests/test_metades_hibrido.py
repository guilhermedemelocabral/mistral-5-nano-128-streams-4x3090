"""Duas metades do lote ao mesmo tempo (DBO, all-reduce-overlap) em modelo híbrido: cada metade usa as próprias linhas de estado e os próprios construtores, e a configuração só libera o caso coberto."""
from types import SimpleNamespace as N

import numpy as np
import pytest
import torch

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu import ubatch_utils as uu
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.model_states import mamba_hybrid as mh


def lote(n, cheio):
    campos = {f: None for f in InputBatch._fields} if hasattr(InputBatch, "_fields") else {f: None for f in InputBatch.__dataclass_fields__}
    z = np.zeros(cheio, np.int32)
    campos.update(req_ids=[str(i) for i in range(n)], num_reqs=n, num_reqs_after_padding=cheio, idx_mapping=torch.arange(cheio), idx_mapping_np=np.arange(cheio), num_scheduled_tokens=np.ones(n, np.int32), num_tokens=n,
                  num_tokens_after_padding=cheio, query_start_loc=torch.arange(cheio + 1, dtype=torch.int32), query_start_loc_np=np.minimum(np.arange(cheio + 1), n).astype(np.int32), seq_lens=torch.arange(cheio, dtype=torch.int32) + 10,
                  seq_lens_cpu_upper_bound=torch.arange(cheio) + 10, num_computed_tokens_np=z, prefill_len_np=z, num_computed_prefill_tokens_np=z, is_prefilling_np=np.zeros(cheio, bool), input_ids=torch.arange(cheio),
                  positions=torch.arange(cheio), is_padding=torch.zeros(cheio, dtype=torch.bool), first_req=0)
    return InputBatch(**{k: v for k, v in campos.items() if k in getattr(InputBatch, "__dataclass_fields__", campos)})


def test_each_half_knows_its_first_row():
    b = lote(7, 8)
    metades = uu.create_ubatch_slices(b, 2, 1)
    partes = [uu._slice_input_batch(b, s, torch.zeros(9, dtype=torch.int32), torch.zeros(8, dtype=torch.int32)) for s in metades]
    assert [p.first_req for p in partes] == [0, 4]
    assert [(p.num_reqs, p.num_reqs_after_padding) for p in partes] == [(4, 4), (3, 4)]


def test_second_half_binds_its_own_builder_and_rows(monkeypatch):
    alinhados = torch.arange(16).view(1, 8, 2)
    construtores, pedidos, visto = [N(mamba_aligned_state_indices=None) for _ in range(2)], [], {}

    def linhas(seq_lens, n, first_row=0):
        pedidos.append((seq_lens.tolist(), n, first_row))
        return alinhados[:, first_row : first_row + n]

    m = mh.MambaHybridModelState.__new__(mh.MambaHybridModelState)
    m.__dict__.update(num_speculative_tokens=0, _mamba_num_accepted_tokens_batch=None, prefix_caching=True, recoverssm=None, _use_replayssm_trackers=False, _step_graphs=None, max_model_len=100,
                      _mamba_ctx=N(mamba_group_ids=[0], aligned_state_indices=alinhados, compute_aligned_state_indices=linhas))
    monkeypatch.setattr(mh, "build_attn_metadata", lambda **k: visto.update(k) or {})
    b = lote(8, 8)
    s = uu.create_ubatch_slices(b, 2, 1)[1]
    parte = uu._slice_input_batch(b, s, torch.zeros(9, dtype=torch.int32), torch.zeros(8, dtype=torch.int32))
    m.prepare_attn(parte, CUDAGraphMode.FULL, (torch.zeros(4, 4),), torch.zeros(1, 4), [[N(get_metadata_builder=lambda i: construtores[i])]], None, ubatch_idx=1)
    assert pedidos == [([14, 15, 16, 17], 4, 4)] and visto["ubatch_idx"] == 1
    assert construtores[0].mamba_aligned_state_indices is None
    assert construtores[1].mamba_aligned_state_indices.tolist() == alinhados[0, 4:].tolist()


def config(**k):
    base = dict(schedule="all-reduce-overlap", spec=None, prefill=1 << 20, hibrido=True); base.update(k)
    return N(model_config=N(is_multimodal_model=True, is_encoder_decoder=False, is_hybrid=base["hibrido"]), lora_config=None, compilation_config=N(cudagraph_mode=CUDAGraphMode.FULL), is_mm_encoder_only=False, speculative_config=base["spec"],
             scheduler_config=N(max_num_batched_tokens=4096), parallel_config=N(dbo_schedule=base["schedule"], pipeline_parallel_size=1, prefill_context_parallel_size=1, dbo_prefill_token_threshold=base["prefill"]))


@pytest.mark.parametrize("ligado,mudanca,aceita", [
    ("1", {}, True), ("0", {}, False), ("1", {"schedule": "dispatch-combine-overlap"}, False),
    ("1", {"spec": N()}, False), ("1", {"prefill": 4096}, False), ("0", {"hibrido": False}, True),
])  # fmt: skip
def test_hybrid_needs_the_switch_and_plain_decode(monkeypatch, ligado, mudanca, aceita):
    monkeypatch.setenv("VLLM_HYBRID_DBO", ligado)
    recusas = VllmConfig._get_dbo_unsupported_features(config(**mudanca))
    assert (not any("hybrid" in r for r in recusas)) is aceita


@pytest.mark.parametrize("tem_grafo,pede_solto,tokens,metades,modo", [
    (True, False, 64, 2, CUDAGraphMode.FULL), (False, False, 64, 1, CUDAGraphMode.FULL), (True, False, 16, 1, CUDAGraphMode.FULL), (True, True, 64, 1, CUDAGraphMode.NONE),
])  # fmt: skip
def test_split_steps_replay_their_graph(monkeypatch, tem_grafo, pede_solto, tokens, metades, modo):
    from vllm.v1.worker.gpu import dp_utils
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor as D
    monkeypatch.setenv("VLLM_HYBRID_DBO", "1")

    def despacha(num_reqs, num_tokens, uniforme, num_active_loras, max_query_len=None, num_ubatches=1):
        achou = num_ubatches == 1 or tem_grafo
        return D(cg_mode=CUDAGraphMode.FULL if achou else CUDAGraphMode.NONE, num_tokens=num_tokens, num_reqs=num_reqs, num_ubatches=num_ubatches)

    pc = N(use_ubatching=True, enable_dbo=True, num_ubatches=2, ubatch_size=0, dbo_schedule="all-reduce-overlap", dbo_decode_token_threshold=32, dbo_prefill_token_threshold=1 << 20)
    d, _ = dp_utils.dispatch_cg_and_sync_dp(N(dispatch=despacha), tokens, tokens, 1, 1, 0, need_eager=pede_solto, parallel_config=pc, allow_ubatching=True, uniform_decode=True)
    assert (d.num_ubatches, d.cg_mode) == (metades, modo)
