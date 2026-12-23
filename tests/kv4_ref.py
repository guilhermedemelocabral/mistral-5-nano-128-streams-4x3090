"""Referência em torch das linhas de KV em 4 bits (vllm/.../sparse_mqa_4bit_cache.py), escrita à parte do gravador em Triton.
Linha de 288 bytes: [códigos K 128 | códigos V 128 | escalas K 16 | escalas V 16]. Bloco de 16 valores com uma escala de 1 byte: sinal (bit 7), um bit da base
(bit 6), expoente de 3 bits e mantissa de 3. Cada 8 blocos (128 valores) têm uma base potência de dois; o bit b do expoente fp32 dela fica na escala do bloco b."""
import torch

E2M1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6])


def escala(idx):  # 0..63 -> (1 + M/8) * 2^(E-7)
    return ((idx.int() + (120 << 3)) << 20).view(torch.float32)


def valores(cod, alfabeto):  # nibble -> valor sem escala
    if alfabeto == "int4": return ((cod.int() ^ 8) - 8).float()
    return E2M1[(cod & 7).long()] * torch.where(cod >= 8, -1.0, 1.0)


def codigos(r, alfabeto):  # x/escala -> nibble
    if alfabeto == "int4": return (torch.floor(r + .5).clamp(-8, 7).int() & 15)
    a = r.abs(); i = sum((a > t).int() for t in (.25, .75, 1.25, 1.75, 2.5, 3.5, 5.0)); return i | ((r < 0).int() << 3)


def meia(x, alfabeto):  # [T, 256] -> códigos [T, 256], escalas u8 [T, 16]
    b = x.float().view(-1, 16, 16); pos, neg = b.amax(-1), (-b).amax(-1); topo = 8.0 if alfabeto == "int4" else 6.0
    mag = torch.maximum(pos, neg).clamp(min=0) / topo; teto = mag.view(-1, 2, 8).amax(-1).clamp(min=2.0**-60); exp = teto.view(torch.int32) >> 23; base = (exp << 23).view(torch.float32).repeat_interleave(8, 1)
    sinal = ((pos > neg) & (alfabeto == "int4")).int(); piso = ((mag / base).view(torch.int32) >> 20) - (120 << 3)
    melhor = torch.full_like(mag, float("inf")); me = torch.zeros_like(piso); mc = torch.zeros(b.shape, dtype=torch.int32)
    for j in range(1, -7, -1):
        i = (piso + j).clamp(0, 63); s = escala(i) * base * (1 - 2 * sinal); c = codigos(b / s[..., None], alfabeto)
        e = ((valores(c, alfabeto) * s[..., None] - b) ** 2).sum(-1); m = e < melhor
        melhor, me, mc = torch.where(m, e, melhor), torch.where(m, i, me), torch.where(m[..., None], c, mc)
    bit = (exp[:, :, None] >> torch.arange(8)) & 1; return mc.view(-1, 256), (me | (bit.view(-1, 16) << 6) | (sinal << 7)).to(torch.uint8)


def linhas(k, v, alfabeto):  # -> uint8 [T, 288]
    p = [meia(x.cpu(), alfabeto) for x in (k, v)]
    return torch.cat([*((c[:, 0::2] | (c[:, 1::2] << 4)).to(torch.uint8) for c, _ in p), *(e for _, e in p)], 1)


def abre(l, alfabeto):  # uint8 [T, 288] -> K, V em bf16
    l = l.cpu(); out = []
    for h in (0, 1):
        c = l[:, 128 * h:128 * h + 128].int(); c = torch.stack([c & 15, c >> 4], -1).view(-1, 16, 16); e = l[:, 256 + 16 * h:272 + 16 * h].int()
        exp = (((e.view(-1, 2, 8) >> 6) & 1) << torch.arange(8)).sum(-1).int(); b = (exp << 23).view(torch.float32).repeat_interleave(8, 1)
        out.append((valores(c, alfabeto) * (escala(e & 63) * torch.where(e > 127, -1.0, 1.0) * b)[..., None]).view(-1, 256).to(torch.bfloat16))
    return out
