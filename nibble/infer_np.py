"""Nibble v0 — inferência em numpy float32 (Termux). Espelha model.py.

Tem forward completo (referência) e forward incremental com KV cache (janela circular).
"""
import math

import numpy as np

BOS = 256


def _ln(x, g, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * g + b


def _gelu(x):
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3)))


def _softmax(x):
    x = x - x.max(-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(-1, keepdims=True)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class Nibble:
    def __init__(self, weights_path_or_dict):
        if isinstance(weights_path_or_dict, dict):
            raw = weights_path_or_dict
        else:
            with np.load(weights_path_or_dict) as z:
                raw = {k: z[k] for k in z.files}
        self.P = {k: np.asarray(v, dtype=np.float32) for k, v in raw.items()}
        self.d = self.P["tok.weight"].shape[1]
        self.n_layers = sum(1 for k in self.P if k.endswith(".ln1.weight"))
        self.H = 4
        self.dh = self.d // self.H
        self.W = 256
        self.mode = "byte" if "byte_head.weight" in self.P else "hybrid"

    # ---------- blocos ----------
    def _mlp_head(self, s):
        P = self.P
        z = _gelu(s @ P["head.0.weight"].T + P["head.0.bias"])
        return (z @ P["head.2.weight"].T + P["head.2.bias"])[..., 0]

    def _pos(self, t):
        P = self.P
        return P["pos_row.weight"][t // 96] + P["pos_col.weight"][(t // 3) % 32] + P["pos_ch.weight"][t % 3]

    def trunk(self, tokens):
        """Forward completo com máscara de janela. tokens: array (T,). Retorna h (T,d)."""
        P, T = self.P, len(tokens)
        t = np.arange(T)
        x = P["tok.weight"][tokens] + P["pos_row.weight"][t // 96] + P["pos_col.weight"][(t // 3) % 32] + P["pos_ch.weight"][t % 3]
        diff = t[:, None] - t[None, :]
        mask = (diff >= 0) & (diff < self.W)
        for L in range(self.n_layers):
            p = f"blocks.{L}."
            xn = _ln(x, P[p + "ln1.weight"], P[p + "ln1.bias"])
            qkv = (xn @ P[p + "attn.qkv.weight"].T + P[p + "attn.qkv.bias"]).reshape(T, 3, self.H, self.dh)
            q, k, v = qkv.transpose(1, 2, 0, 3)  # cada um (H,T,dh)
            att = (q @ k.transpose(0, 2, 1)) / math.sqrt(self.dh)
            att = np.where(mask[None], att, -np.inf)
            out = (_softmax(att) @ v).transpose(1, 0, 2).reshape(T, self.d)
            x = x + out @ P[p + "attn.proj.weight"].T + P[p + "attn.proj.bias"]
            xn = _ln(x, P[p + "ln2.weight"], P[p + "ln2.bias"])
            hdn = _gelu(xn @ P[p + "fc1.weight"].T + P[p + "fc1.bias"])
            x = x + hdn @ P[p + "fc2.weight"].T + P[p + "fc2.bias"]
        return _ln(x, P["ln_f.weight"], P["ln_f.bias"])

    def bit_logits(self, h, bits):
        """Teacher forcing. h (T,d), bits (T,8). Retorna logits (T,8)."""
        P = self.P
        prev = np.zeros_like(h)
        outs = []
        for k in range(8):
            outs.append(self._mlp_head(h + P["bitpos"][k] + prev))
            prev = prev + P["prevbit"][k][bits[:, k]]
        return np.stack(outs, -1)

    # ---------- KV cache ----------
    def new_cache(self):
        L, W = self.n_layers, self.W
        return {
            "K": np.zeros((L, W, self.H, self.dh), np.float32),
            "V": np.zeros((L, W, self.H, self.dh), np.float32),
            "pos": np.full((W,), -1, np.int64),
        }

    def step(self, token, t, cache):
        """Um passo incremental. Retorna h_t (d,). Atualiza o cache circular."""
        P, W, H, dh = self.P, self.W, self.H, self.dh
        x = P["tok.weight"][token] + self._pos(t)
        slot = t % W
        cache["pos"][slot] = t
        valid = (cache["pos"] >= 0) & (cache["pos"] > t - W) & (cache["pos"] <= t)
        for L in range(self.n_layers):
            p = f"blocks.{L}."
            xn = _ln(x, P[p + "ln1.weight"], P[p + "ln1.bias"])
            q, k, v = (xn @ P[p + "attn.qkv.weight"].T + P[p + "attn.qkv.bias"]).reshape(3, H, dh)
            cache["K"][L, slot] = k
            cache["V"][L, slot] = v
            sc = np.einsum("hd,whd->hw", q, cache["K"][L]) / math.sqrt(dh)
            sc = np.where(valid[None], sc, -np.inf)
            out = np.einsum("hw,whd->hd", _softmax(sc), cache["V"][L]).reshape(self.d)
            x = x + out @ P[p + "attn.proj.weight"].T + P[p + "attn.proj.bias"]
            xn = _ln(x, P[p + "ln2.weight"], P[p + "ln2.bias"])
            x = x + _gelu(xn @ P[p + "fc1.weight"].T + P[p + "fc1.bias"]) @ P[p + "fc2.weight"].T + P[p + "fc2.bias"]
        return _ln(x, P["ln_f.weight"], P["ln_f.bias"])

    def generate(self, n_bytes, u):
        """Geração com KV cache. u: (n_bytes, 8) uniformes [0,1). Retorna bytes."""
        P = self.P
        cache = self.new_cache()
        prev_tok, out = BOS, []
        for t in range(n_bytes):
            h = self.step(prev_tok, t, cache)
            if self.mode == "byte":
                logits = h @ P["byte_head.weight"].T + P["byte_head.bias"]
                cdf = np.cumsum(_softmax(logits.astype(np.float64)))
                byte = int(min(np.searchsorted(cdf, float(u[t][0]) * cdf[-1], side="right"), 255))
                out.append(byte)
                prev_tok = byte
                continue
            bits, prev = [], np.zeros(self.d, np.float32)
            for k in range(8):
                p = float(_sigmoid(self._mlp_head(h + P["bitpos"][k] + prev)))
                b = int(float(u[t][k]) < p)
                bits.append(b)
                prev = prev + P["prevbit"][k][b]
            byte = int("".join(map(str, bits)), 2)
            out.append(byte)
            prev_tok = byte
        return bytes(out)
