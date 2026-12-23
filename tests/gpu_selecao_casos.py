"""Pontuações de teste dos candidatos do DCP."""
import torch
d = torch.device("cuda"); INF = float("-inf")


def pontos(n, linhas, k, caso, g):
    s = torch.randn(n, linhas, k, generator=g, device=d) * (1e-3 if caso == "perto" else 1) + (5 if caso == "perto" else 0)
    if caso == "empate": s = (s * 4).round() / 4
    if caso == "iguais": s = torch.full_like(s, 1.5)
    if caso == "negativos": s = -s.abs() - 1
    if caso == "zeros": s = torch.where(s > 0, 0.0, -0.0)
    if caso == "metade": s[torch.rand_like(s) < 0.5] = INF
    if caso == "raros": s[torch.rand_like(s) < 0.97] = INF
    if caso == "nenhum": s.fill_(INF)
    return s
