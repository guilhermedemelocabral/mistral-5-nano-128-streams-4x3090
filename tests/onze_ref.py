"""Referência do formato de troca `hostpack.py`: grupos de 11 valores numa palavra de 16 bytes, cada um com sinal, 3 bits de expoente e 7 de mantissa, e um expoente comum. Em fp64, sem repetir as contas do núcleo."""
import torch


def _expoente(x):
    """floor(log2(x)) exato. Sempre na CPU: log2 e pow em fp64 na placa erram justamente nas potências de dois."""
    return torch.frexp(x.clamp_min(2.0 ** -900)).exponent - 1


def ida_volta(x):
    """Cada linha (última dimensão) começa numa palavra nova."""
    dev, n = x.device, x.shape[-1]; y = torch.nn.functional.pad(x.reshape(-1, n).cpu().double(), (0, -n % 11)).view(-1, 11); M = y.abs().amax(1, keepdim=True); dois = torch.tensor(2.0, dtype=torch.float64)
    E = _expoente(M); E = E + (torch.round(M * torch.pow(dois, 7 - E)) >= 256).int()  # o maior pode arredondar para a potência seguinte
    a = y * torch.pow(dois, -E); passo = torch.pow(dois, _expoente(a.abs()).clamp(-6, 0) - 7); r = torch.round(a / passo) * passo * torch.pow(dois, E)
    r = torch.where(E < -66, torch.zeros_like(r), r)  # grupo pequeno demais vira zero
    r = torch.where(torch.isfinite(M) & (E < 60), r, torch.full_like(r, float("nan")))
    return r.view(-1, n + -n % 11)[:, :n].reshape(x.shape).float().to(dev)


def soma(xs):
    s = ida_volta(xs[0])
    for x in xs[1:]: s = s + ida_volta(x)
    return ida_volta(s).to(torch.bfloat16)
