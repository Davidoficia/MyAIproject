"""Refinador: denoiser convolucional pequeno (~40k parâmetros) em 32x32x3, valores em [-1, 1].

Recebe imagem + sigma (nível de ruído) e prevê o ruído eps. Estimativa limpa: x0 = x - sigma * eps.
Refino: injeta ruído leve na saída do Nibble e desfaz em poucos passos determinísticos.
"""
import torch
import torch.nn as nn


class Refiner(nn.Module):
    def __init__(self, ch=32):
        super().__init__()
        self.inp = nn.Conv2d(3 + 1, ch, 3, padding=1)  # +1 canal com o sigma
        self.b1 = nn.Sequential(nn.GELU(), nn.Conv2d(ch, ch, 3, padding=1),
                                nn.GELU(), nn.Conv2d(ch, ch, 3, padding=1))
        self.b2 = nn.Sequential(nn.GELU(), nn.Conv2d(ch, ch, 3, padding=2, dilation=2),
                                nn.GELU(), nn.Conv2d(ch, ch, 3, padding=4, dilation=4))
        self.out = nn.Sequential(nn.GELU(), nn.Conv2d(ch, 3, 3, padding=1))

    def forward(self, x, sigma):
        s = sigma.view(-1, 1, 1, 1).expand(-1, 1, x.shape[2], x.shape[3])
        h = self.inp(torch.cat([x, s], 1))
        h = h + self.b1(h)
        h = h + self.b2(h)
        return self.out(h)
