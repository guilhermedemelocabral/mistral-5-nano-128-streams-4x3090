"""Quantas linhas a troca cortada do sorteio aceita: 32 por padrão, até 128 por variável (mais vagas por passo), em chamadas de até 64."""
import sys

import pytest

from vllm.distributed.device_communicators import cuda_communicator as c


@pytest.mark.parametrize("valor,linhas", [(None, 32), ("32", 32), ("64", 64), ("128", 128)])
def test_linhas(monkeypatch, valor, linhas):
    monkeypatch.delenv("VLLM_HOST_SAMPLING_CUT_ROWS", raising=False)
    if valor:
        monkeypatch.setenv("VLLM_HOST_SAMPLING_CUT_ROWS", valor)
    assert c.host_cut_rows() == linhas


@pytest.mark.parametrize("valor", ["0", "129", "-1"])
def test_fora_do_limite_recusa(monkeypatch, valor):
    monkeypatch.setenv("VLLM_HOST_SAMPLING_CUT_ROWS", valor)
    with pytest.raises(ValueError):
        c.host_cut_rows()


@pytest.mark.parametrize("splits", [[32, 32, 32, 32], [16, 16, 16, 16], [1, 0, 90, 5], [0, 0, 0, 65], [64, 64, 0, 0]])
def test_chamadas_cobrem_cada_linha_uma_vez(splits):
    """Cada chamada leva até 64 linhas seguidas; juntas, dão a cada dono as linhas dele, em ordem."""
    sys.path.insert(0, c._SM86_HOSTAR_DIR)
    from hostcut import calls

    dono = [r for r, n in enumerate(splits) for _ in range(n)]
    partes = calls(splits, 64)
    assert sum(sum(q) for _, q in partes) == sum(splits) and all(0 < sum(q) <= 64 for _, q in partes)
    for inicio, q in partes:
        assert [r for r, n in enumerate(q) for _ in range(n)] == dono[inicio : inicio + sum(q)]
