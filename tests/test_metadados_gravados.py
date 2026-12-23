"""Repetição do grafo de metadados no estado híbrido: os construtores voltam a apontar para as linhas do lote atual, mesmo quando o lote mudou de tamanho."""
from types import SimpleNamespace as N

import numpy as np
import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.model_states import mamba_hybrid as mh


class Grafos:
    """StepGraphs sem GPU: na segunda vez devolve o que a função retornou na primeira, sem rodá-la."""

    def __init__(self):
        self.guardado, self.rodou = {}, 0

    def run(self, key, fn, fields, watch=None):
        if key not in self.guardado:
            self.rodou += 1
            self.guardado[key] = fn()
        return self.guardado[key]


def lote(n):
    q = np.arange(n + 1, dtype=np.int32) * 2
    return N(num_reqs=n, num_tokens=2 * n, num_reqs_after_padding=n, num_tokens_after_padding=2 * n, query_start_loc_np=q, max_query_len=None, num_scheduled_tokens=np.full(n, 2),
             seq_lens_cpu_upper_bound=torch.full((n,), 9), is_prefilling_np=np.zeros(n, bool), prefill_runs_as_decode_np=None, num_draft_tokens_per_req=np.ones(n, np.int32), idx_mapping=torch.arange(n),
             seq_lens=SEQ[:n], query_start_loc=INI[: n + 1], positions=POS[: 2 * n], dcp_local_seq_lens=None, prompt_lens=None, mamba_prefill_checkpoints=None, first_req=0, state_seq_lens=None)


SEQ, INI, POS = torch.zeros(8), torch.zeros(9), torch.zeros(16)


def test_replay_points_builders_at_the_current_rows(monkeypatch):
    alinhados, construtor = torch.zeros(1, 8, 2), N(mamba_aligned_state_indices=None)
    ctx = N(mamba_group_ids=[0], aligned_state_indices=alinhados, compute_aligned_state_indices=lambda s, n, first_row: alinhados[:, :n])
    m = mh.MambaHybridModelState.__new__(mh.MambaHybridModelState)
    m.__dict__.update(num_speculative_tokens=1, _mamba_num_accepted_tokens_batch=torch.ones(8, dtype=torch.int32), num_accepted_tokens_gpu=torch.ones(8, dtype=torch.int32), prefix_caching=True, _mamba_ctx=ctx,
                      recoverssm=None, _use_replayssm_trackers=False, _step_graphs=Grafos(), max_model_len=100)
    monkeypatch.setattr(mh, "build_attn_metadata", lambda **k: {"camada": N(max_seq_len=k["max_seq_len"])})
    grupos, tab, slots = [[N(get_metadata_builder=lambda i: construtor)]], torch.zeros(8, 4), torch.zeros(1, 16)
    for n in (2, 3, 2, 3, 2):
        md = m.prepare_attn(lote(n), CUDAGraphMode.FULL, (tab[:n],), slots[:, : 2 * n], grupos, None)
        assert construtor.mamba_aligned_state_indices.shape == (n, 2) and set(md) == {"camada"}
    assert m._step_graphs.rodou == 2
