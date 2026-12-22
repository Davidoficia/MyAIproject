#!/usr/bin/env python3
"""Base autorregressiva do ARATG: prevê o próximo token (esquerda -> direita).

Uso:
  python3 base_auto.py treino --tokens tokens.npz --ckpt ckpt_auto.npz --passos 20000
  python3 base_auto.py avalia --tokens tokens.npz --ckpt ckpt_auto.npz

Formato de tokens.npz:
  ids: int32, todos os tokens concatenados
  art: int32, id do artigo/documento de cada token (mesmo tamanho de ids)

Split por artigo: uma fração dos artigos vai pro teste inteiro (sem vazar assunto).
Retomável: se o ckpt existir, continua do passo salvo (inclui estado do Adam).
"""
import argparse
import os
import time

import numpy as np


class Net:
    def __init__(self, V, K, D=64, H=512, seed=0):
        r = np.random.default_rng(seed)
        self.K, self.D = K, D
        self.p = {
            "E": r.normal(0, 0.02, (V, D)),
            "W1": r.normal(0, 1 / np.sqrt(K * D), (K * D, H)),
            "b1": np.zeros(H),
            "W2": r.normal(0, 1 / np.sqrt(H), (H, V)),
            "b2": np.zeros(V),
        }

    def forward(self, ctx):
        X = self.p["E"][ctx].reshape(len(ctx), -1)
        h = np.tanh(X @ self.p["W1"] + self.p["b1"])
        logits = h @ self.p["W2"] + self.p["b2"]
        return X, h, logits

    def loss_grad(self, ctx, tgt):
        X, h, logits = self.forward(ctx)
        logits = logits - logits.max(1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(1, keepdims=True)
        n = len(tgt)
        loss = -np.log(P[np.arange(n), tgt] + 1e-12).mean()

        dl = P
        dl[np.arange(n), tgt] -= 1
        dl /= n
        g = {}
        g["W2"] = h.T @ dl
        g["b2"] = dl.sum(0)
        dh = (dl @ self.p["W2"].T) * (1 - h ** 2)
        g["W1"] = X.T @ dh
        g["b1"] = dh.sum(0)
        dX = (dh @ self.p["W1"].T).reshape(n, self.K, self.D)
        dE = np.zeros_like(self.p["E"])
        np.add.at(dE, ctx, dX)
        g["E"] = dE
        return loss, g


class Adam:
    def __init__(self, p, lr):
        self.lr = lr
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in p.items()}
        self.v = {k: np.zeros_like(v) for k, v in p.items()}

    def step(self, p, g):
        self.t += 1
        for k in p:
            self.m[k] = 0.9 * self.m[k] + 0.1 * g[k]
            self.v[k] = 0.999 * self.v[k] + 0.001 * g[k] ** 2
            mh = self.m[k] / (1 - 0.9 ** self.t)
            vh = self.v[k] / (1 - 0.999 ** self.t)
            p[k] -= self.lr * mh / (np.sqrt(vh) + 1e-8)


def nll(net, ctx, tgt, bs=4096):
    total = 0.0
    for i in range(0, len(tgt), bs):
        _, _, lg = net.forward(ctx[i:i + bs])
        lg = lg - lg.max(1, keepdims=True)
        lse = np.log(np.exp(lg).sum(1))
        total += (lse - lg[np.arange(len(lg)), tgt[i:i + bs]]).sum()
    return total / len(tgt)


def salvar(path, net, opt, passo, K):
    dados = {f"p_{k}": v.astype(np.float32) for k, v in net.p.items()}
    dados.update({f"m_{k}": v.astype(np.float32) for k, v in opt.m.items()})
    dados.update({f"v_{k}": v.astype(np.float32) for k, v in opt.v.items()})
    dados.update(passo=passo, t=opt.t, K=K, D=net.D)
    tmp = path + ".tmp.npz"
    np.savez(tmp, **dados)
    os.replace(tmp, path)


def carregar(path, V, K, lr):
    z = np.load(path)
    net = Net(V, int(z["K"]), D=int(z["D"]))
    for k in net.p:
        net.p[k] = z[f"p_{k}"].astype(np.float64)
    opt = Adam(net.p, lr)
    for k in net.p:
        opt.m[k] = z[f"m_{k}"].astype(np.float64)
        opt.v[k] = z[f"v_{k}"].astype(np.float64)
    opt.t = int(z["t"])
    return net, opt, int(z["passo"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("modo", choices=["treino", "avalia"])
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--ckpt", default="ckpt_auto.npz")
    ap.add_argument("--K", type=int, default=64, help="contexto em tokens (alvo: 256)")
    ap.add_argument("--passos", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--minutos", type=float, default=0, help="0 = sem limite (use no CI com rodadas)")
    ap.add_argument("--frac_teste", type=float, default=0.05)
    a = ap.parse_args()

    z = np.load(a.tokens)
    ids = z["ids"].astype(np.int32)
    art = z["art"].astype(np.int32)
    V = int(ids.max()) + 1

    # prep_auto.py já grava o split do CI: art == 1 é teste (sem sorteio, sem vazamento)
    e_teste = art == 1

    pos = np.arange(a.K, len(ids))
    pos_tr = pos[~e_teste[pos]]
    pos_te = pos[e_teste[pos]]
    print(f"V={V} tokens={len(ids)} treino={len(pos_tr)} teste={len(pos_te)} K={a.K}")

    def janelas(p):
        idx = p[:, None] - a.K + np.arange(a.K)[None, :]
        return ids[idx], ids[p]

    if os.path.exists(a.ckpt):
        net, opt, passo = carregar(a.ckpt, V, a.K, a.lr)
        print(f"retomando do passo {passo}")
    else:
        net = Net(V, a.K)
        opt = Adam(net.p, a.lr)
        passo = 0

    ctx_te, tgt_te = janelas(pos_te[:: max(1, len(pos_te) // 50000)])

    if a.modo == "treino":
        rng = np.random.default_rng(passo)
        t0 = time.time()
        while passo < a.passos:
            b = rng.choice(pos_tr, a.bs)
            ctx, tgt = janelas(b)
            loss, g = net.loss_grad(ctx, tgt)
            opt.step(net.p, g)
            passo += 1
            if passo % 500 == 0:
                print(f"passo {passo} perda {loss:.3f}", flush=True)
            if passo % 2000 == 0:
                salvar(a.ckpt, net, opt, passo, a.K)
            if a.minutos and time.time() - t0 > a.minutos * 60:
                print("limite de tempo da rodada, salvando e parando")
                break
        salvar(a.ckpt, net, opt, passo, a.K)

    h = nll(net, ctx_te, tgt_te)
    print(f"teste: nll {h:.4f}  perplexidade {np.exp(h):.2f}  (passo {passo})")


if __name__ == "__main__":
    main()
