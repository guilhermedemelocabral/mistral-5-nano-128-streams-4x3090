"""Quando o indexador usa o corte por contagens num núcleo só (hostpick) e quando fica nos caminhos de antes."""
from types import SimpleNamespace as NS

import pytest
import torch

from vllm.model_executor.kernels.attention.dsa import sm86_select
from vllm.model_executor.layers import sparse_attn_indexer_sm8x as s

DCP = s.DcpShard(rank=1, world_size=4, interleave=64)


class Pick:
    max_rows = 64

    def __init__(self):
        self.calls = []

    def takes(self, idx):
        return 0 < idx.shape[0] <= self.max_rows

    def keep_own(self, own, idx, interleave):
        self.calls.append((own.clone(), interleave))
        idx.fill_(7)


@pytest.fixture
def cena(monkeypatch):
    usados = []

    class Notas:  # o núcleo que lê a nota de cada candidato
        def __getitem__(self, grid):
            return lambda logits, ls, idx, ist, starts, own, **kw: own.copy_(torch.where(idx < 0, -float("inf"), logits.gather(1, idx.clamp(min=0).long())))

    def all_gather(x, dim):
        usados.append("junta"); return torch.cat([x] * 4, dim)

    monkeypatch.setattr(s, "_dcp_candidate_scores_kernel", Notas()); monkeypatch.setattr(s, "_SM86_SELECT", True); monkeypatch.setattr(s, "_SM86_COUNTS", False)
    monkeypatch.setattr(sm86_select, "keep_own", lambda *a: usados.append("escolhe") or True)
    pick = Pick(); grupo = NS(all_gather=all_gather, device_communicator=NS(host_pick=pick)); monkeypatch.setattr(s, "get_dcp_group", lambda: grupo)
    return NS(usados=usados, pick=pick, grupo=grupo)


def chama(linhas):
    logits, idx = torch.randn(linhas, 32), torch.stack([torch.randperm(32)[:8] for _ in range(linhas)]).int(); idx[0, 3] = -1; antes = idx.clone()
    s._merge_dcp_topk(logits, idx, DCP); return logits, antes, idx


def test_usa_o_nucleo_com_as_notas_e_sem_juntar(cena):
    logits, antes, idx = chama(16)
    (own, passo), = cena.pick.calls
    assert passo == 64 and cena.usados == [] and (idx == 7).all()
    assert own[0, 3] == -float("inf") and torch.equal(own[1], logits[1].gather(0, antes[1].long()))


def test_poucas_linhas_ou_linhas_demais_ficam_como_antes(cena):
    for linhas in (s._HOST_PICK_MIN_ROWS - 1, 65):
        cena.usados.clear(); chama(linhas); assert cena.usados == ["junta", "escolhe"] and not cena.pick.calls


def test_sem_o_nucleo_nada_muda(cena):
    cena.grupo.device_communicator.host_pick = None; chama(16); assert cena.usados == ["junta", "escolhe"]
    del cena.grupo.device_communicator; cena.usados.clear(); chama(16); assert cena.usados == ["junta", "escolhe"]


def test_tem_preferencia_sobre_as_contagens_em_sete_rodadas(cena, monkeypatch):
    monkeypatch.setattr(s, "_SM86_COUNTS", True); chama(32); assert len(cena.pick.calls) == 1 and cena.usados == []
