"""Qual rank devolve a saída do passo: o primeiro do último estágio (padrão) ou, com VLLM_OUTPUT_FROM_LAST_TP_RANK=1, o último."""
from types import SimpleNamespace as N

import pytest

from vllm.v1.executor.multiproc_executor import MultiprocExecutor


@pytest.mark.parametrize("tp, pp, ligado, quer", [(4, 1, "0", 0), (4, 1, "1", 3), (2, 2, "0", 2), (2, 2, "1", 3), (1, 1, "1", 0)])
def test_rank(monkeypatch, tp, pp, ligado, quer):
    monkeypatch.setenv("VLLM_OUTPUT_FROM_LAST_TP_RANK", ligado)
    e = N(world_size=tp * pp, parallel_config=N(tensor_parallel_size=tp, prefill_context_parallel_size=1))
    assert MultiprocExecutor._get_output_rank(e) == quer
