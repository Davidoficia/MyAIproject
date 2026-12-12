"""Nibble v0 (modo hybrid): tronco byte a byte + cabeça de bit. PyTorch, usado no treino.

Sequência: x_0 = BOS, x_t = byte_{t-1}. A saída h_t prevê o byte t (t = 0..3071).
Posição do byte t: linha = t // 96, coluna = (t // 3) % 32, canal = t % 3 (embeddings fatorados).
Atenção causal com janela deslizante de `window` posições (inclui a própria posição).
Cabeça de bit: 8 passos por byte, MSB primeiro, sem atenção.
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

BOS = 256
IMG = 32
SEQ = IMG * IMG * 3  # 3072 bytes por imagem


@dataclass
class Cfg:
    d: int = 64
    n_layers: int = 2
    n_heads: int = 4
    d_mlp: int = 256
    window: int = 256
    head_hidden: int = 128
    mode: str = "hybrid"  # "hybrid" (cabeça de bit) ou "byte" (softmax de 256)


class Attn(nn.Module):
    def __init__(self, c: Cfg):
        super().__init__()
        self.h = c.n_heads
        self.dh = c.d // c.n_heads
        self.qkv = nn.Linear(c.d, 3 * c.d)
        self.proj = nn.Linear(c.d, c.d)

    def forward(self, x, mask):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        att = (q @ k.transpose(-1, -2)) / math.sqrt(self.dh)
        att = att.masked_fill(~mask, float("-inf")).softmax(-1)
        out = (att @ v).transpose(1, 2).reshape(B, T, D)
        return self.proj(out)


class Block(nn.Module):
    def __init__(self, c: Cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(c.d, eps=1e-5)
        self.attn = Attn(c)
        self.ln2 = nn.LayerNorm(c.d, eps=1e-5)
        self.fc1 = nn.Linear(c.d, c.d_mlp)
        self.fc2 = nn.Linear(c.d_mlp, c.d)

    def forward(self, x, mask):
        x = x + self.attn(self.ln1(x), mask)
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x)), approximate="tanh"))
        return x


class Nibble(nn.Module):
    def __init__(self, c: Cfg = Cfg()):
        super().__init__()
        self.c = c
        self.tok = nn.Embedding(BOS + 1, c.d)
        self.pos_row = nn.Embedding(IMG, c.d)
        self.pos_col = nn.Embedding(IMG, c.d)
        self.pos_ch = nn.Embedding(3, c.d)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layers))
        self.ln_f = nn.LayerNorm(c.d, eps=1e-5)
        self.bitpos = nn.Parameter(torch.randn(8, c.d) * 0.02)
        self.prevbit = nn.Parameter(torch.randn(8, 2, c.d) * 0.02)
        if c.mode == "byte":
            self.byte_head = nn.Linear(c.d, 256)
        else:
            self.head = nn.Sequential(
                nn.Linear(c.d, c.head_hidden),
                nn.GELU(approximate="tanh"),
                nn.Linear(c.head_hidden, 1),
            )

    def embed_pos(self, T, device):
        t = torch.arange(T, device=device)
        return self.pos_row(t // (IMG * 3)) + self.pos_col((t // 3) % IMG) + self.pos_ch(t % 3)

    def trunk(self, tokens):
        B, T = tokens.shape
        x = self.tok(tokens) + self.embed_pos(T, tokens.device)
        i = torch.arange(T, device=tokens.device)
        diff = i[:, None] - i[None, :]
        mask = (diff >= 0) & (diff < self.c.window)
        for blk in self.blocks:
            x = blk(x, mask)
        return self.ln_f(x)

    def bit_logits(self, h, bits):
        """Teacher forcing: h (B,T,d), bits (B,T,8) em {0,1}. Retorna logits (B,T,8)."""
        outs = []
        prev = torch.zeros_like(h)
        for k in range(8):
            outs.append(self.head(h + self.bitpos[k] + prev).squeeze(-1))
            prev = prev + self.prevbit[k][bits[..., k]]
        return torch.stack(outs, -1)

    def forward(self, tokens, bits):
        return self.bit_logits(self.trunk(tokens), bits)

    def byte_forward(self, tokens):
        """Modo byte: logits (B,T,256) por posição."""
        return self.byte_head(self.trunk(tokens))


@torch.no_grad()
def generate_torch(model: Nibble, n_bytes: int, u):
    """Geração de referência (sem cache, recalcula tudo). u: array (n_bytes, 8) de uniformes [0,1)."""
    model.eval()
    tokens = torch.tensor([[BOS]])
    out = []
    for t in range(n_bytes):
        h = model.trunk(tokens)[:, -1]
        bits, prev = [], torch.zeros_like(h)
        for k in range(8):
            p = torch.sigmoid(model.head(h + model.bitpos[k] + prev)).squeeze(-1)
            b = (torch.as_tensor(float(u[t][k])) < p).long()
            bits.append(int(b.item()))
            prev = prev + model.prevbit[k][b]
        byte = int("".join(map(str, bits)), 2)
        out.append(byte)
        tokens = torch.cat([tokens, torch.tensor([[byte]])], 1)
    return bytes(out)
