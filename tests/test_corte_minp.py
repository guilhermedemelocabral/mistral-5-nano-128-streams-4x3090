"""O limite por linha da troca cortada: cortar em (máximo - limite) antes do min_p não muda o que o min_p deixa, e só vale para pedido
em que nada mais lê ou muda as pontuações antes dele."""
import math
from types import SimpleNamespace as NS

import numpy as np
import torch

from vllm.v1.worker.gpu.sample.batch_shard import grammar_mask_rows, min_p_row_limits, owner_sorted_rows

INF = float("inf")


def amostrador(temp, minp, muda=None, logprobs=None):
    n = len(temp)
    return NS(
        sampling_states=NS(temperature=NS(np=np.array(temp, np.float32)), min_p=NS(np=np.array(minp, np.float32))),
        changes_logits=np.array(muda or [False] * n), get_logprobs_dims=lambda idx: logprobs,
    )


def limites(s, idx, linhas=None):
    return min_p_row_limits(s, np.array(idx), np.arange(len(idx)) if linhas is None else linhas)


def test_o_corte_nao_muda_o_que_o_min_p_deixa():
    g = torch.Generator().manual_seed(0)
    for t, m in [(1.0, 0.05), (0.7, 0.05), (1.0, 0.005), (2.0, 0.5), (0.1, 1.0), (1.3, 0.001)]:
        (lim,) = limites(amostrador([t], [m]), [0])
        x = (torch.randn(200, 4096, generator=g) * 4 + 20).bfloat16()
        cortada = torch.where(x.float() < x.float().amax(-1, keepdim=True) - lim, -INF, x.float())
        def min_p(l):
            l = l.float() / torch.tensor(t); return torch.where(l < l.amax(-1, keepdim=True) + torch.log(torch.tensor(m)), -INF, l)
        assert torch.equal(min_p(cortada), min_p(x))
        assert lim < 1.01 * -t * math.log(m) + 0.01  # justo: não manda à toa


def test_linha_inteira_quando_outra_coisa_usa_as_pontuacoes():
    s = amostrador([1.0, 0.0, 1.0, 1.0], [0.05, 0.05, 0.0, 0.05], muda=[False, False, False, True])
    lim = limites(s, [0, 1, 2, 3])
    assert math.isfinite(lim[0]) and lim[1:] == [INF] * 3


def test_sem_nada_a_cortar_fica_a_troca_comum():
    assert limites(amostrador([0.0, 1.0], [0.05, 0.0]), [0, 1]) is None
    assert limites(amostrador([1.0], [0.05], logprobs=(5, 0)), [0]) is None


def test_limite_segue_as_linhas_ordenadas_por_dono():
    # donos 1, 0, 1 e 2, 1, 3 linhas por pedido: primeiro o pedido 1 (dono 0), depois o 0 e o 2
    linhas = owner_sorted_rows(np.array([1, 0, 1]), np.array([2, 1, 3]))
    assert linhas.tolist() == [1, 0, 0, 2, 2, 2]
    s = amostrador([1.0, 0.5, 1.0, 1.0], [0.05, 0.05, 0.0, 0.05])
    lim = limites(s, [3, 1, 2], linhas=linhas)
    assert lim[0] == limites(s, [1])[0] and lim[1] == lim[2] == limites(s, [3])[0] and lim[3:] == [INF] * 3


def test_linha_de_cada_mascara_na_ordem_dos_donos():
    # donos 1, 0, 1 com 2, 1, 2 linhas: a ordem é p1, p0, p0, p2, p2; p1 só tem uma linha e a segunda máscara dele sobra
    linha_req = owner_sorted_rows(np.array([1, 0, 1]), np.array([2, 1, 2]))
    assert grammar_mask_rows(linha_req, ["p0", "p1", "p2"], ["p2", "p1"], 2).tolist() == [3, 4, 0, -1]
    assert grammar_mask_rows(linha_req, ["p0", "p1", "p2"], [], 2).tolist() == []
