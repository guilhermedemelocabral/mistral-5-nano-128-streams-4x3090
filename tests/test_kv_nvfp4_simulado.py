"""Arredondamento do KV para NVFP4 (blocos de 16, E2M1, escala E4M3), só para medir qualidade antes de escrever o formato."""
import pytest
import torch

from vllm.models.mistral.mistral_large5.nvidia import kv_nvfp4_sim as s

VALORES = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])


def referencia(x):
    """A regra escrita sem atalhos: um bloco de 16 por vez, vizinho mais próximo por busca."""
    y = torch.zeros_like(x, dtype=torch.float64)
    x = x.double()
    for i, linha in enumerate(x):
        pico = linha.abs().max().item()
        if pico == 0:
            continue
        base = 2.0 ** (torch.tensor(pico / 6 / 448).log2().ceil().item())
        e4m3 = sorted({m / 8 * 2.0**-6 for m in range(8)} | {(1 + m / 8) * 2.0**e for e in range(-6, 9) for m in range(8) if (1 + m / 8) * 2.0**e <= 448})
        for b in range(0, linha.numel(), 16):
            bloco = linha[b : b + 16]
            escala = min(e4m3, key=lambda v: abs(v - bloco.abs().max().item() / 6 / base)) * base
            if escala == 0:
                continue
            for j, v in enumerate(bloco):
                perto = min(VALORES.tolist(), key=lambda c: abs(c - abs(v.item()) / escala))
                y[i, b + j] = perto * escala * (1 if v >= 0 else -1)
    return y


def test_igual_a_regra_por_extenso():
    g = torch.Generator().manual_seed(1)
    x = torch.randn(6, 256, generator=g) * torch.logspace(-3, 2, 6)[:, None]
    x[2, 16:32] = 0
    x[3, 0] = 900.0
    torch.testing.assert_close(s.arredonda(x).double(), referencia(x), rtol=1e-6, atol=0)


def test_valores_do_formato_passam_intactos():
    linha = torch.cat([VALORES, -VALORES]).repeat(16)
    assert torch.equal(s.arredonda(linha[None] * 0.25), linha[None] * 0.25)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_mantem_forma_tipo_e_zeros(dtype):
    x = torch.zeros(3, 256, dtype=dtype)
    y = s.arredonda(x)
    assert y.dtype == dtype and y.shape == x.shape and not y.any()


def test_erro_relativo_na_faixa_do_nvfp4():
    x = torch.randn(512, 256, generator=torch.Generator().manual_seed(2))
    erro = ((s.arredonda(x) - x).norm() / x.norm()).item()
    assert 0.05 < erro < 0.13


@pytest.mark.parametrize("partes,k,v", [("", False, False), ("kv", True, True), ("v", False, True), ("k", True, False)])
def test_so_age_quando_ligado(monkeypatch, partes, k, v):
    monkeypatch.setenv("VLLM_ML5_KV_NVFP4_SIM", partes)
    x = torch.randn(4, 256, generator=torch.Generator().manual_seed(3))
    a, b = s.talvez(x, x)
    assert torch.equal(a, x) != k and torch.equal(b, x) != v


def test_nome_errado_recusa(monkeypatch):
    monkeypatch.setenv("VLLM_ML5_KV_NVFP4_SIM", "1")
    with pytest.raises(ValueError):
        s.talvez(torch.zeros(1, 256), torch.zeros(1, 256))
