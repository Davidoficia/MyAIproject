"""Modelo simbólico de melodia (rascunho da ESPECIFICACAO_MELODIA.md).

Embedding composto (soma de campos), RoPE, pre-LayerNorm,
máscara causal e máscara de infilling, cabeças de saída por campo.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

PITCH_N = 128 + 4          # 0..127 + PAD, BOS, EOS, MASK
PAD, BOS, EOS, MASK = 128, 129, 130, 131
DUR_N = 16
POS_N = 16
TEMPO_N = 8
KEY_N = 25                 # 24 tons + UNK

FIELDS = {"pitch": PITCH_N, "dur": DUR_N, "pos": POS_N, "tempo": TEMPO_N, "key": KEY_N}


def rope(x, base=10000.0):
    """Rotação RoPE sobre o último eixo (dim par). x: (B, H, T, D)."""
    _, _, t, d = x.shape
    half = d // 2
    inv = 1.0 / (base ** (torch.arange(0, half, device=x.device).float() / half))
    ang = torch.arange(t, device=x.device).float()[:, None] * inv[None, :]
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class Bloco(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, mask):
        b, t, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(d, dim=-1)
        q, k, v = (z.view(b, t, self.h, d // self.h).transpose(1, 2) for z in (q, k, v))
        q, k = rope(q), rope(k)
        att = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.proj(att.transpose(1, 2).reshape(b, t, d))
        return x + self.ff(self.ln2(x))


class MelodiaModel(nn.Module):
    def __init__(self, d=384, layers=8, heads=6):
        super().__init__()
        self.emb = nn.ModuleDict({k: nn.Embedding(n, d) for k, n in FIELDS.items()})
        self.blocos = nn.ModuleList([Bloco(d, heads) for _ in range(layers)])
        self.ln_f = nn.LayerNorm(d)
        self.saida = nn.ModuleDict({k: nn.Linear(d, n) for k, n in FIELDS.items()})

    def forward(self, campos, mask):
        """campos: dict campo -> LongTensor (B, T). mask: (T, T) bool, True = pode ver."""
        x = sum(self.emb[k](campos[k]) for k in FIELDS)
        for bl in self.blocos:
            x = bl(x, mask)
        x = self.ln_f(x)
        return {k: self.saida[k](x) for k in FIELDS}


def mascara_causal(t, device=None):
    return torch.ones(t, t, dtype=torch.bool, device=device).tril()


def mascara_infilling(t, ini, fim, device=None):
    """Causal fora do buraco; dentro do buraco (ini..fim) vê tudo ao redor."""
    m = mascara_causal(t, device)
    m[ini:fim, :] = True          # buraco enxerga a frase inteira
    m[:, ini:fim] = m[:, ini:fim] | (torch.arange(t, device=device)[:, None] >= fim)
    return m
