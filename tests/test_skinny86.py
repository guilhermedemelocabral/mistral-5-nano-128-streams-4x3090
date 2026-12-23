"""GEMM enxuta do sm_86: escolha do plano, reserva para o caminho normal e pesos do roteador em BF16."""
import importlib
import json

import pytest
import torch

MOD = "vllm.model_executor.kernels.linear.sm86_skinny"


@pytest.fixture
def ligado(monkeypatch, tmp_path):
    p = tmp_path / "planos.json"
    p.write_text(json.dumps({"48x3072": {"2": [16, 128, 8, 2, 3], "4": None, "16": [16, 64, 8, 2, 3]}}))
    monkeypatch.setenv("VLLM_SM86_SKINNY", "1")
    monkeypatch.setenv("VLLM_SM86_SKINNY_PLANS", str(p))
    return importlib.reload(importlib.import_module(MOD))


def test_plano_arredonda_o_lote_para_cima(ligado):
    assert ligado.plan_for(48, 3072, 1) == (16, 128, 8, 2, 3)
    assert ligado.plan_for(48, 3072, 5) == (16, 64, 8, 2, 3)
    assert ligado.plan_for(48, 3072, 3) is None, "null = o kernel de fábrica ganha nesse lote"
    assert ligado.plan_for(48, 3072, 17) is None
    assert ligado.plan_for(49, 3072, 2) is None


def test_desligado_por_padrao(monkeypatch):
    monkeypatch.delenv("VLLM_SM86_SKINNY", raising=False)
    assert not importlib.reload(importlib.import_module(MOD)).ENABLED


@pytest.mark.parametrize("fp32", [False, True])
def test_sem_plano_ou_fora_da_placa_da_o_mesmo_que_o_produto_normal(ligado, fp32):
    x, w = torch.randn(3, 64).bfloat16(), torch.randn(20, 64).bfloat16()
    y = ligado.sm86_skinny_linear(x, w, fp32)
    assert y.dtype == (torch.float32 if fp32 else torch.bfloat16)
    ref = x.float() @ w.float().t()
    assert (y.float() - ref).abs().max() <= (1e-4 if fp32 else ref.abs().max() / 128)


def test_formato_falso_para_o_compilador(ligado):
    from torch._subclasses.fake_tensor import FakeTensorMode
    with FakeTensorMode():
        y = torch.ops.vllm.sm86_skinny_linear(torch.empty(5, 64, dtype=torch.bfloat16), torch.empty(20, 64, dtype=torch.bfloat16), True)
    assert y.shape == (5, 20) and y.dtype == torch.float32


# ---- ligação nas camadas ----------------------------------------------------------------------------------
@pytest.fixture
def chamadas(ligado, monkeypatch):
    """Liga a GEMM enxuta nas camadas e anota as formas pedidas; na CPU, quem calcula é o caminho de reserva."""
    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
    vistas = []

    def op(x, w, fp32=False):
        vistas.append((tuple(x.shape), tuple(w.shape), fp32))
        return ligado.sm86_skinny_linear(x, w, fp32)

    monkeypatch.setattr(ligado, "linear", op, raising=False)
    monkeypatch.setattr(ligado, "available", lambda: True, raising=False)
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig("cpu"))):
        yield vistas


def test_roteador_guarda_pesos_em_bf16_e_devolve_fp32(chamadas, monkeypatch):
    from vllm.model_executor.layers.fused_moe.router import gate_linear as g
    monkeypatch.setattr(g.ReplicatedLinear, "__init__", _init_simples)
    gate = g.GateLinear(64, 20, out_dtype=torch.float32, force_fp32_compute=True)
    assert gate.weight.dtype == torch.bfloat16
    x = torch.randn(3, 64).bfloat16()
    y, _ = gate(x)
    assert chamadas == [((3, 64), (20, 64), True)] and y.dtype == torch.float32
    assert (y - x.float() @ gate.weight.float().t()).abs().max() < 1e-4


def _init_simples(self, i, o, bias=False, skip_bias_add=False, params_dtype=None, quant_config=None, prefix="", return_bias=True):
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    torch.nn.Module.__init__(self)
    self.weight = torch.nn.Parameter(torch.randn(o, i).to(params_dtype or torch.bfloat16), requires_grad=False)
    self.quant_method, self.return_bias, self.bias = UnquantizedLinearMethod(), return_bias, None


def test_metodo_das_projecoes_em_bf16(chamadas, ligado):
    from types import SimpleNamespace as N
    metodo = ligado.SkinnyLinearMethod()
    w = torch.randn(20, 64).bfloat16()
    y = metodo.apply(N(weight=w), torch.randn(3, 64).bfloat16())
    assert chamadas == [((3, 64), (20, 64), False)] and y.dtype == torch.bfloat16
    metodo.apply(N(weight=w), torch.randn(3, 64).bfloat16(), torch.zeros(20).bfloat16())
    assert len(chamadas) == 1, "com viés fica no caminho normal"


def test_projecao_decay_beta_do_gdp(chamadas, ligado):
    from types import SimpleNamespace as N
    from vllm.models.mistral.mistral_large5.nvidia.gdp import _decay_beta_linear
    w = torch.randn(48, 64).bfloat16()
    y = _decay_beta_linear(N(weight=w), torch.randn(2, 64).bfloat16())
    assert chamadas == [((2, 64), (48, 64), False)] and y.shape == (2, 48)


def test_indexador_usa_o_metodo_enxuto(chamadas, ligado):
    from vllm.models.mistral.mistral_large5.nvidia import mxfp4_routed_experts as q
    cfg = object.__new__(q.MistralW8A16Mxfp4RoutedExpertsConfig)
    camada = object.__new__(q.LinearBase)
    assert isinstance(cfg.get_quant_method(camada, "layers.1.attention.indexer.wq_b"), ligado.SkinnyLinearMethod)
    assert type(cfg.get_quant_method(camada, "layers.1.attention.conv1d")) is q.UnquantizedLinearMethod


# ---- pesos INT8 por canal ---------------------------------------------------------------------------------
def test_w8_quantiza_como_o_marlin(ligado):
    from vllm.model_executor.layers.quantization.online.int8 import quantize_int8_per_group_sym
    w = (torch.randn(128, 256) * .02).bfloat16()
    q, s = ligado.quantize_w8(w)
    codigos, escala = quantize_int8_per_group_sym(w, -1)
    assert q.dtype == torch.int8 and q.shape == w.shape and torch.equal(q.float(), codigos.float())
    assert s.shape == (128,) and torch.equal(s.float(), escala.float().view(-1))


@pytest.mark.parametrize("m", [2, 100])
def test_w8_produto(ligado, m):
    w, x = (torch.randn(128, 256) * .02).bfloat16(), torch.randn(m, 256).bfloat16()
    q, s = ligado.quantize_w8(w)
    y = ligado.sm86_skinny_w8_linear(x, q, s)
    ref = (x.float() @ q.float().t()) * s.float()
    assert y.dtype == torch.bfloat16 and (y.float() - ref).abs().max() <= ref.abs().max() / 100


def test_w8_metodo_troca_o_marlin_so_nas_formas_da_tabela(chamadas, ligado, monkeypatch):
    from vllm.models.mistral.mistral_large5.nvidia import mxfp4_routed_experts as q
    monkeypatch.setattr(ligado, "W8_SHAPES", {(128, 256)})
    m = q.OnlineInt8MarlinLinearMethod()
    assert m._skinny_shape(128, 256) and not m._skinny_shape(256, 256)
    monkeypatch.setattr(ligado, "available", lambda: False)
    assert not m._skinny_shape(128, 256)
