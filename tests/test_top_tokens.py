"""O rascunhador do ML5 escolhe a palavra sem juntar os logits inteiros."""
from types import SimpleNamespace as N

import torch

from vllm.models.mistral.mistral_large5.nvidia import mtp


def test_pede_o_argmax_ao_processador_de_logits():
    cls = next(c for c in vars(mtp).values() if isinstance(c, type) and "compute_logits" in vars(c))
    eu = N(lm_head="cabeca", logits_processor=N(get_top_tokens=lambda head, h: (head, h.shape)))
    assert cls.get_top_tokens(eu, torch.zeros(2, 4)) == ("cabeca", (2, 4))
