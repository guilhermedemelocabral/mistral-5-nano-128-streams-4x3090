"""A reserva de memória dos especialistas do Marlin: sem porta, a primeira matriz devolve N valores por par, e não 2N."""
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.marlin_moe import MarlinExperts


def formas(ativacao, n, k):
    return MarlinExperts.workspace_shapes(None, 4096, n, k, 10, 512, 512, None, ativacao)


def test_sem_porta_reserva_so_o_que_usa():
    assert formas(MoEActivation.CLAMPED_RELU2_NO_MUL, 1024, 768)[1] == (4096 * 10 * 1024,)


def test_sem_porta_ainda_cabe_a_saida_quando_ela_e_maior():
    assert formas(MoEActivation.CLAMPED_RELU2_NO_MUL, 512, 768)[1] == (4096 * 10 * 768,)


def test_com_porta_continua_com_o_dobro():
    assert formas(MoEActivation.SILU, 1024, 768)[1] == (4096 * 10 * 2048,)
