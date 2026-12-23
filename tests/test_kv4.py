"""KV em 4 bits (VLLM_ML5_KV_4BIT=nvfp4|int4): linha de 288 bytes só quando ligado, e só com DCP. A gravação e a leitura na placa estão em gpu_kv4.py."""
import kv4_ref as r
import pytest
import torch

from vllm.models.mistral.mistral_large5.nvidia import sparse_mqa as M
from vllm.models.mistral.mistral_large5.nvidia import sparse_mqa_4bit_cache as C
from vllm.v1.kv_cache_interface import AttentionSpec


def especificacao():
    return M.MistralSparseMQABackend.customize_spec(AttentionSpec(block_size=64, num_kv_heads=1, head_size=256, dtype=torch.uint8))


@pytest.mark.parametrize("valor,linha", [(None, 528), ("", 528), ("nvfp4", 288), ("int4", 288)])
def test_tamanho_da_linha(monkeypatch, valor, linha):
    monkeypatch.delenv("VLLM_ML5_KV_4BIT", raising=False)
    if valor is not None: monkeypatch.setenv("VLLM_ML5_KV_4BIT", valor)
    e = especificacao()
    assert e.page_size_bytes == 64 * linha and e.get_block_stride_alignment() % linha == 0


def test_valor_desconhecido_recusa(monkeypatch):
    monkeypatch.setenv("VLLM_ML5_KV_4BIT", "fp4")
    with pytest.raises(ValueError, match="VLLM_ML5_KV_4BIT"): C.kv4_format()


def test_exige_dcp(monkeypatch):
    monkeypatch.setenv("VLLM_ML5_KV_4BIT", "nvfp4"); monkeypatch.setattr(M.SparseMQAImpl, "dcp_world_size", 1, raising=False)
    with pytest.raises(NotImplementedError, match="decode context parallelism"):
        M.SparseMQAImpl(16, 256, 1.0, num_kv_heads=1, kv_cache_dtype="fp8_ds_mla")


@pytest.mark.parametrize("alfabeto", ["nvfp4", "int4"])
def test_referencia_abre_sem_arredondar_e_erra_pouco(alfabeto):
    x = (torch.randn(64, 256, generator=torch.Generator().manual_seed(1)) * torch.logspace(-3, 3, 64)[:, None]).bfloat16()
    l = r.linhas(x, -x, alfabeto); k, v = r.abre(l, alfabeto)
    assert l.shape == (64, 288)
    assert ((k.float() - x.float()) ** 2).sum(1).div((x.float() ** 2).sum(1)).max() < .012
    assert ((v.float() + x.float()) ** 2).sum(1).div((x.float() ** 2).sum(1)).max() < .012
    assert all(t.isfinite().all() for t in r.abre(r.linhas(torch.zeros(2, 256), x[:2], alfabeto), alfabeto))


@pytest.mark.parametrize("valor,rascunho,bloco", [("", 0, 384), ("nvfp4", 0, 576), ("int4", 0, 576), ("", 1, 320), ("int4", 1, 512)])
def test_bloco_contado_com_a_linha_de_verdade(monkeypatch, valor, rascunho, bloco):
    """A plataforma passa a página do primeiro backend, que é o do índice (512 B), e não a da atenção."""
    import types

    from vllm.models.mistral.mistral_large5.nvidia import indexer as I

    monkeypatch.setenv("VLLM_ML5_KV_4BIT", valor)
    camada = lambda linear: types.SimpleNamespace(is_linear_attention=linear, has_indexer=not linear)
    monkeypatch.setattr(I, "get_ml5_layer_specs", lambda c: [camada(i % 5 != 4) for i in range(40)])
    monkeypatch.setattr(I, "indexer_cache_row", lambda c, v=None: (132, torch.uint8))
    texto = types.SimpleNamespace(index_topk=2048, model_type="mistral_large5_mtp", layer_types=["full_attention"])
    spec = types.SimpleNamespace(draft_model_config=types.SimpleNamespace(hf_config=types.SimpleNamespace(get_text_config=lambda: texto)))
    v = types.SimpleNamespace(model_config=types.SimpleNamespace(hf_text_config=texto), cache_config=types.SimpleNamespace(cache_dtype="fp8_ds_mla", block_size=16), speculative_config=spec if rascunho else None)
    assert I.packed_hybrid_block_size(v, 512, 230400 if rascunho else 221952, 64) == bloco


@pytest.mark.parametrize("camadas,estado,bloco", [(8, 221952, 576), (9, 230400, 512)])
def test_bloco_quase_sem_sobra(camadas, estado, bloco):
    """O passo do bloco é múltiplo da linha do KV e da página de 64 linhas do índice; com 292 bytes sobravam 26% do bloco."""
    from math import lcm

    passo = lcm(C.ROW_BYTES, 64 * 132); util = max(bloco * camadas * (C.ROW_BYTES + 132), 8 * estado)
    assert passo * -(-util // passo) < 1.02 * util


def test_leitor_e_gravador_usam_a_mesma_linha_da_referencia():
    assert C.ROW_BYTES == r.linhas(torch.zeros(1, 256), torch.zeros(1, 256), "int4").shape[1]


@pytest.mark.parametrize("alfabeto", ["nvfp4", "int4"])
def test_grupos_de_tamanhos_diferentes_tem_base_propria(alfabeto):
    x = torch.randn(64, 256, generator=torch.Generator().manual_seed(2)); x[:, 128:] *= 2.0**-20
    k, _ = r.abre(r.linhas(x, x, alfabeto), alfabeto)
    for g in (slice(0, 128), slice(128, 256)): assert ((k[:, g].float() - x[:, g]) ** 2).sum() < .012 * (x[:, g] ** 2).sum()
