"""Ligação do núcleo próprio da camada recorrente (sm86_gdp) no modelo: quando entra, o que recebe, e o ponto de cache dentro do passo."""
from types import SimpleNamespace as NS

import pytest
import torch

from vllm.model_executor.kernels.linear import sm86_gdp
from vllm.models.mistral.mistral_large5.nvidia import gdp


@pytest.fixture
def camada(monkeypatch):
    chamadas = []
    monkeypatch.setattr(sm86_gdp, "prefill", lambda *a, **k: chamadas.append((a, k)))
    conv, ssm = torch.zeros(5, 4224, 4, dtype=torch.bfloat16), torch.zeros(5, 6, 64, 128)
    c = NS(prefills_in_sm86=True, prefills_in_cudnn=False, _exports_checkpoints=True, kv_cache=(conv, ssm), A_log=torch.zeros(6), dt_bias=torch.ones(6), decay_lower_bound=None,
           _conv_state_and_weight=lambda: (conv, torch.zeros(4224, 4)), chamadas=chamadas)
    c.roda = lambda m, n: gdp.MistralGDPAttention._forward_non_spec(c, m, torch.zeros(n, 4224, dtype=torch.bfloat16), torch.zeros(n, 6), torch.zeros(n, 18), torch.zeros(n, 6, 64))
    return c


def lote(prefills, decodes, checkpoint=None):
    n = prefills + decodes
    return NS(num_prefills=prefills, num_decodes=decodes, num_decode_tokens=decodes, non_spec_state_indices_tensor=torch.arange(1, n + 1), non_spec_query_start_loc=torch.arange(n + 1), has_initial_state=torch.ones(n, dtype=torch.bool), checkpoint=checkpoint)


def test_uma_chamada_para_leituras_e_decodes_de_um_token(camada):
    m = lote(2, 1); camada.roda(m, 3); (a, _), = camada.chamadas
    assert a[0].shape == (3, 4224) and a[2] is camada.kv_cache[0] and a[8] is camada.kv_cache[1] and a[9] is m.non_spec_state_indices_tensor and a[10] is m.has_initial_state and a[11] is m.non_spec_query_start_loc
    assert a[13] is None and a[14] is None


def test_ponto_de_cache_vai_junto(camada):
    ck = NS(checkpoint_offsets=torch.tensor([64, 0]), state_indices=torch.tensor([4, 0])); camada.roda(lote(2, 0, ck), 2); (a, _), = camada.chamadas
    assert a[13] is ck.checkpoint_offsets and a[14] is ck.state_indices
    camada._exports_checkpoints = False; camada.chamadas.clear(); camada.roda(lote(2, 0, ck), 2); assert camada.chamadas[0][0][13] is None


def test_desligado_ou_so_decodes_segue_o_caminho_de_antes(camada, monkeypatch):
    class Antes(Exception): pass
    def antes(*a, **k): raise Antes
    monkeypatch.setattr(gdp, "causal_conv1d_fn", antes); monkeypatch.setattr(gdp, "causal_conv1d_update", antes)
    with pytest.raises(Antes): camada.roda(lote(0, 2), 2)
    camada.prefills_in_sm86 = False
    with pytest.raises(Antes): camada.roda(lote(2, 0), 2)
    assert not camada.chamadas


@pytest.mark.parametrize("cache, nativo, esperado", [(True, True, 64), (True, False, None), (False, True, None)])
def test_alinhamento_do_ponto_de_cache(cache, nativo, esperado):
    assert gdp.gdp_prefill_checkpoint_alignment(NS(cache_config=NS(enable_prefix_caching=cache)), nativo) == esperado


def test_so_as_formas_escritas(monkeypatch):
    monkeypatch.setattr(sm86_gdp, "ENABLED", True); monkeypatch.setattr(torch.cuda, "is_available", lambda: True); monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (8, 6))
    assert sm86_gdp.supports(6, 128, 64, 3, 4, torch.float32)
    assert not any((sm86_gdp.supports(9, 128, 64, 3, 4, torch.float32), sm86_gdp.supports(6, 128, 128, 3, 4, torch.float32), sm86_gdp.supports(6, 128, 64, 1, 4, torch.float32), sm86_gdp.supports(6, 128, 64, 3, 4, torch.bfloat16)))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (9, 0)); assert not sm86_gdp.supports(6, 128, 64, 3, 4, torch.float32)
