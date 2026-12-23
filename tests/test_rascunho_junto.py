"""Rascunhos que chegam junto da saída do passo: o motor monta a máscara sem perguntar aos processos (VLLM_DRAFTS_WITH_OUTPUT)."""
from types import SimpleNamespace as N

import numpy as np

from vllm.v1.engine import core
from vllm.v1.outputs import DraftTokenIds, ModelRunnerOutput
from vllm.v1.worker.gpu.spec_decode import utils as u


def passo(**specs):
    return N(scheduled_spec_decode_tokens=specs, has_structured_output_spec_decode=True)


def saida(ids, linhas):
    return ModelRunnerOutput(req_ids=ids, draft_token_ids=linhas)


def test_usa_os_da_saida_quando_cobrem_o_passo():
    r = core.drafts_from_output(saida(["a", "b", "c"], [[1], [2], [3]]), passo(c=[-1], a=[-1]))
    assert r == DraftTokenIds(["c", "a"], [[3], [1]])


def test_pergunta_aos_processos_quando_falta_alguem():
    assert core.drafts_from_output(saida(["a"], [[1]]), passo(a=[-1], b=[-1])) is None
    assert core.drafts_from_output(saida(["a"], None), passo(a=[-1])) is None


def test_nao_divide_a_lista_com_a_saida():  # o agendador corta e completa a lista que recebe
    s = saida(["a"], [[1, 2]])
    core.drafts_from_output(s, passo(a=[-1])).draft_token_ids[0].clear()
    assert s.draft_token_ids == [[1, 2]]


class Copia:
    esperas = 0

    def wait(self):
        self.esperas += 1


def test_linhas_do_ultimo_passo_na_ordem_dos_pedidos():
    h = u.DraftTokensHandler.__new__(u.DraftTokensHandler)
    c = Copia()
    h._draft_tokens_by_req = {"b": (np.array([7]), c), "a": (np.array([5]), c), "velho": (np.array([9]), c)}
    f = h.drafts_for(["a", "b"])
    assert c.esperas == 0  # só espera a cópia quando a saída é montada
    assert f() == [[5], [7]] and c.esperas


def test_sem_gramatica_nao_manda_nada():
    h = u.DraftTokensHandler.__new__(u.DraftTokensHandler)
    h._draft_tokens_by_req = {"a": 1}
    assert h.drafts_for(["a"]) is None
