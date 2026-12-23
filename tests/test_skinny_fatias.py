"""Lotes acima de 32 linhas no núcleo enxuto: em fatias de até 32, só quando VLLM_SM86_SKINNY_MAX_ROWS permite."""
import pytest
import torch

from vllm.model_executor.kernels.linear import sm86_skinny as S


@pytest.mark.parametrize("teto,m,fatias", [
    (32, 1, [1]), (32, 32, [32]), (32, 33, None), (32, 48, None),
    (128, 32, [32]), (128, 33, [32, 1]), (128, 48, [32, 16]), (128, 64, [32, 32]), (128, 128, [32] * 4), (128, 129, None), (128, 0, None),
])  # fmt: skip
def test_fatias(monkeypatch, teto, m, fatias):
    monkeypatch.setattr(S, "MAX_ROWS", teto)
    assert S.row_slices(m) == fatias


def test_cada_fatia_usa_o_plano_do_seu_tamanho_e_escreve_no_seu_lugar(monkeypatch):
    monkeypatch.setattr(S, "MAX_ROWS", 128)
    monkeypatch.setattr(S, "PLANS_W8", {(8, 64): {16: ("p16",), 32: ("p32",)}})
    vistos = []

    def falso(x, w, cfg, fp32=False, scale=None, out=None):
        vistos.append((x.shape[0], cfg))
        return out.copy_(torch.nn.functional.linear(x, w.to(x.dtype)) * scale)

    monkeypatch.setattr(S, "skinny_gemm", falso)
    x, q, e = torch.randn(48, 64, dtype=torch.bfloat16), torch.randint(-127, 128, (8, 64), dtype=torch.int8), torch.rand(8)
    y = S.skinny_rows(x, q, scale=e)
    assert vistos == [(32, ("p32",)), (16, ("p16",))]
    assert torch.equal(y, torch.cat([torch.nn.functional.linear(p, q.to(x.dtype)) * e for p in x.split(32)]).to(x.dtype))


def test_sem_plano_para_uma_fatia_volta_ao_caminho_normal(monkeypatch):
    monkeypatch.setattr(S, "MAX_ROWS", 128)
    monkeypatch.setattr(S, "PLANS_W8", {(8, 64): {16: None, 32: ("p32",)}})
    assert S.skinny_rows(torch.randn(48, 64), torch.zeros(8, 64, dtype=torch.int8), scale=torch.ones(8)) is None


def test_teto_da_troca_conjunta(monkeypatch):
    from vllm.models.mistral.mistral_large5.nvidia import merged_reduce as M
    monkeypatch.delenv("VLLM_ML5_MERGE_REDUCE_MAX_BYTES", raising=False)
    assert M.max_bytes() == 256 << 10
    monkeypatch.setenv("VLLM_ML5_MERGE_REDUCE_MAX_BYTES", "1048576")
    assert M.max_bytes() == 1 << 20


@pytest.mark.parametrize("m,vistos_certos", [(64, [(64, ("p64",))]), (48, [(48, ("p64",))]), (96, [(64, ("p64",)), (32, ("p32",))]), (32, [(32, ("p32",))])])
def test_forma_com_plano_de_64_linhas_le_os_pesos_uma_vez(monkeypatch, m, vistos_certos):
    monkeypatch.setattr(S, "MAX_ROWS", 128)
    monkeypatch.setattr(S, "PLANS_W8", {(8, 64): {32: ("p32",), 64: ("p64",)}})
    vistos = []
    monkeypatch.setattr(S, "skinny_gemm", lambda x, w, cfg, *a, **k: vistos.append((x.shape[0], cfg)))
    S.skinny_rows(torch.randn(m, 64), torch.zeros(8, 64, dtype=torch.int8), scale=torch.ones(8))
    assert vistos == vistos_certos
