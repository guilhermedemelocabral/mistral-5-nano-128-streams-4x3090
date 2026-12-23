"""Leitura com pesos INT8 na GEMM de fábrica (VLLM_SM86_W8_SCALED_WEIGHT): a escala entra na conversão do peso, e não numa passada sobre a saída; a segunda metade do passo usa o peso que a primeira converteu."""
import importlib

import pytest
import torch

MOD = "vllm.model_executor.kernels.linear.sm86_skinny"


@pytest.fixture
def sk(monkeypatch):
    monkeypatch.setenv("VLLM_SM86_W8_SCALED_WEIGHT", "1")
    m = importlib.reload(importlib.import_module(MOD))
    yield m
    monkeypatch.delenv("VLLM_SM86_W8_SCALED_WEIGHT", raising=False)
    importlib.reload(m)


@pytest.fixture
def camada(sk):
    torch.manual_seed(3)
    w = (torch.randn(64, 256) * .02).bfloat16()
    return (*sk.quantize_w8(w), torch.randn(300, 256).bfloat16())


def conta(sk, monkeypatch):
    vezes, real = [], sk._scaled_weight
    monkeypatch.setattr(sk, "_scaled_weight", lambda *a: vezes.append(1) or real(*a))
    return vezes


def test_product_is_as_close_as_scaling_the_output(sk, camada):
    q, s, x = camada
    exato = (x.double() @ q.double().t()) * s.double()
    antes = (torch.nn.functional.linear(x, q.bfloat16()).mul_(s)).double()
    y = sk.sm86_skinny_w8_linear(x, q, s)
    assert y.dtype == torch.bfloat16
    erro = lambda v: ((v.double() - exato).norm() / exato.norm()).item()
    assert erro(y) < 1.1 * erro(antes)


def test_the_output_is_not_scaled_again(sk, camada, monkeypatch):
    q, s, x = camada
    pesos = []
    monkeypatch.setattr(sk.F, "linear", lambda x, w: pesos.append(w) or torch.zeros(1))
    sk.sm86_skinny_w8_linear(x, q, s)
    assert torch.equal(pesos[0], (q.float() * s[:, None]).bfloat16())


def test_second_half_takes_the_weight_the_first_converted(sk, camada, monkeypatch):
    q, s, x = camada
    metade = [0]
    monkeypatch.setattr(sk, "dbo_enabled", lambda schedule=None: True)
    monkeypatch.setattr(sk, "dbo_current_ubatch_id", lambda: metade[0])
    vezes = conta(sk, monkeypatch)
    a = sk.sm86_skinny_w8_linear(x[:200], q, s)
    p = -q
    outra = sk.sm86_skinny_w8_linear(x[:200], p, s)  # outra camada no meio não se mistura
    metade[0] = 1
    assert torch.equal(sk.sm86_skinny_w8_linear(x[:200], q, s), a) and len(vezes) == 2
    assert torch.equal(sk.sm86_skinny_w8_linear(x[:200], p, s), outra) and len(vezes) == 2
    assert not sk._HELD, "nada fica guardado depois da segunda metade"


def test_outside_halves_nothing_is_held(sk, camada, monkeypatch):
    q, s, x = camada
    vezes = conta(sk, monkeypatch)
    for _ in range(2):
        sk.sm86_skinny_w8_linear(x, q, s)
    assert len(vezes) == 2 and not sk._HELD


def test_off_by_default(monkeypatch, camada):
    monkeypatch.delenv("VLLM_SM86_W8_SCALED_WEIGHT", raising=False)
    m = importlib.reload(importlib.import_module(MOD))
    q, s, x = camada
    assert torch.equal(m.sm86_skinny_w8_linear(x, q, s), torch.nn.functional.linear(x, q.bfloat16()).mul_(s))
