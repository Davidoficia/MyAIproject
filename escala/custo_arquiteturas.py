"""Custo por sequência (numpy, CPU da sandbox): atenção causal vs caixa recorrente vs janela fixa.
Mede tempo e memória de pico de uma passada forward, em comprimentos crescentes. D=64."""
import time
import numpy as np
rng = np.random.default_rng(0)
D = 64
K = 12

def atencao(X):
    n = X.shape[0]
    Wq, Wk, Wv = (rng.standard_normal((D, D)).astype(np.float32) * 0.1 for _ in range(3))
    Q, Kk, V = X @ Wq, X @ Wk, X @ Wv
    S = (Q @ Kk.T) / np.sqrt(D)
    mask = np.triu(np.ones((n, n), bool), 1)
    S[mask] = -1e9
    S = np.exp(S - S.max(1, keepdims=True))
    S /= S.sum(1, keepdims=True)
    return S @ V, S.nbytes

def caixa(X):
    n = X.shape[0]
    Wg = rng.standard_normal((2 * D, D)).astype(np.float32) * 0.1
    Wf = rng.standard_normal((2 * D, D)).astype(np.float32) * 0.1
    c = np.zeros(D, np.float32)
    out = np.empty((n, D), np.float32)
    for t in range(n):
        xt = X[t]
        h = np.concatenate([xt, c])
        g = 1 / (1 + np.exp(-(h @ Wg)))
        f = np.tanh(h @ Wf)
        c = g * c + (1 - g) * f
        out[t] = c
    return out, c.nbytes * 2

def janela(X):
    n = X.shape[0]
    W = rng.standard_normal((K * D, D)).astype(np.float32) * 0.1
    out = np.empty((n, D), np.float32)
    pad = np.vstack([np.zeros((K, D), np.float32), X])
    for t in range(n):
        w = pad[t:t + K].reshape(-1)
        out[t] = np.tanh(w @ W)
    return out, K * D * 4

print(f"{'n':>6} | {'atenção ms':>10} {'mem MB':>8} | {'caixa ms':>9} {'mem KB':>7} | {'janela ms':>9}")
for n in (128, 512, 1024, 2048, 4096):
    X = rng.standard_normal((n, D)).astype(np.float32)
    t0 = time.time(); _, m_att = atencao(X); t_att = (time.time() - t0) * 1000
    t0 = time.time(); _, m_cx = caixa(X); t_cx = (time.time() - t0) * 1000
    t0 = time.time(); _, m_jn = janela(X); t_jn = (time.time() - t0) * 1000
    print(f"{n:>6} | {t_att:>10.1f} {m_att/1e6:>8.1f} | {t_cx:>9.1f} {m_cx/1e3:>7.1f} | {t_jn:>9.1f}")
