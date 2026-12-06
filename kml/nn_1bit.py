"""
Rede 1-bit pequena (MLP de 3 camadas, pesos {-1,+1} com ativador float) como modelo de
próxima palavra, com tabela de embeddings na entrada. Saída: softmax sobre o vocabulário
inteiro (sem piso de probabilidade, então cobertura é 100% por construção).

Avalia no mesmo split de kml/avalia_wiki.py (últimas 10% de cada arquivo = teste) e com os
mesmos alvos (palavras que estão no vocabulário da rede) pros baselines de contagem.

Uso: python3 kml/nn_1bit.py --entrada pasta_com_wiki_txt --saida resultados_nn
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from avalia_wiki import separa, tokens, Ngram, avalia_ngram  # noqa: E402

PAD, UNK = 0, 1


class Camada1Bit:
    """Camada linear com pesos {-1,+1}, ativador float (alpha) por saída e bias float."""

    def __init__(self, entrada_dim, saida_dim, seed=42):
        rng = np.random.default_rng(seed)
        limite = np.sqrt(2.0 / entrada_dim)
        self.W_latente = rng.uniform(-limite, limite, size=(entrada_dim, saida_dim)).astype(np.float32)
        self.alpha = np.full((1, saida_dim), np.mean(np.abs(self.W_latente)), dtype=np.float32)
        self.bias = np.zeros((1, saida_dim), dtype=np.float32)
        self.W_1bit = self._binarizar(self.W_latente)
        self._m = {k: np.zeros_like(v) for k, v in self._params().items()}
        self._v = {k: np.zeros_like(v) for k, v in self._params().items()}
        self._t = 0
        self._x_cache = None
        self._w_soft_cache = None
        self._temp_cache = 1.0

    def _params(self):
        return {"W": self.W_latente, "alpha": self.alpha, "bias": self.bias}

    @staticmethod
    def _binarizar(W):
        return np.where(W >= 0.0, 1.0, -1.0).astype(np.float32)

    def forward(self, x, temp_treino=1.0, modo_treino=True):
        self._x_cache = x
        self._temp_cache = max(temp_treino, 0.1)
        self.W_1bit = self._binarizar(self.W_latente)
        if modo_treino:
            self._w_soft_cache = np.tanh(self.W_latente / self._temp_cache)
        return x @ (self.W_1bit * self.alpha) + self.bias

    def backward(self, grad_saida, lr=0.01):
        grad_W_efetivo = self._x_cache.T @ grad_saida
        grad_alpha = np.sum(grad_W_efetivo * self.W_1bit, axis=0, keepdims=True)
        grad_bias = np.sum(grad_saida, axis=0, keepdims=True)
        grad_entrada = grad_saida @ (self.W_1bit * self.alpha).T
        derivada_ste = (1.0 - self._w_soft_cache ** 2) / self._temp_cache
        grad_W_latente = grad_W_efetivo * self.alpha * np.clip(derivada_ste, 0.0, 4.0)
        self._t += 1
        grads = {"W": grad_W_latente, "alpha": grad_alpha, "bias": grad_bias}
        b1, b2, eps = 0.9, 0.999, 1e-8
        for nome, p in self._params().items():
            g = np.clip(grads[nome], -1.0, 1.0)
            self._m[nome] = b1 * self._m[nome] + (1.0 - b1) * g
            self._v[nome] = b2 * self._v[nome] + (1.0 - b2) * (g ** 2)
            m_hat = self._m[nome] / (1.0 - b1 ** self._t)
            v_hat = self._v[nome] / (1.0 - b2 ** self._t)
            p -= lr * m_hat / (np.sqrt(v_hat) + eps)  # atualização in-place
        self.W_latente[:] = np.clip(self.W_latente, -1.5, 1.5)
        self.alpha[:] = np.maximum(self.alpha, 1e-4)
        return grad_entrada


def relu(x):
    return np.maximum(0.0, x)


def softmax(z):
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


class RedeLM:
    def __init__(self, vocab_size, ctx=3, dim=32, oculta=128, seed=0):
        rng = np.random.default_rng(seed)
        self.V, self.ctx, self.dim = vocab_size, ctx, dim
        self.E = (rng.normal(0, 0.1, size=(vocab_size, dim))).astype(np.float32)
        self.E[PAD] = 0.0
        self.c1 = Camada1Bit(ctx * dim, oculta, seed=seed + 1)
        self.c2 = Camada1Bit(oculta, oculta, seed=seed + 2)
        self.c3 = Camada1Bit(oculta, vocab_size, seed=seed + 3)

    def logits(self, ids, temp=1.0, treino=False):
        x = self.E[ids].reshape(ids.shape[0], -1)
        self._h1pre = self.c1.forward(x, temp, treino)
        self._h1 = relu(self._h1pre)
        self._h2pre = self.c2.forward(self._h1, temp, treino)
        self._h2 = relu(self._h2pre)
        return self.c3.forward(self._h2, temp, treino)

    def passo(self, ids, alvo, lr, lr_e, temp):
        B = ids.shape[0]
        z = self.logits(ids, temp, treino=True)
        p = softmax(z)
        loss = -np.mean(np.log(p[np.arange(B), alvo] + 1e-9))
        gz = p.copy()
        gz[np.arange(B), alvo] -= 1.0
        gz /= B
        g2 = self.c3.backward(gz, lr=lr)
        g2 = g2 * (self._h2pre > 0)
        g1 = self.c2.backward(g2, lr=lr)
        g1 = g1 * (self._h1pre > 0)
        gx = self.c1.backward(g1, lr=lr).reshape(B, self.ctx, self.dim)
        np.add.at(self.E, ids, -lr_e * gx)
        self.E[PAD] = 0.0
        return float(loss)

    def prob_alvos(self, ids, alvo, bloco=2048):
        """Retorna (log p do alvo, top-10 contém alvo) em lotes."""
        lps, tops = [], []
        for i in range(0, len(alvo), bloco):
            z = self.logits(ids[i:i + bloco], 1.0, treino=False)
            p = softmax(z)
            a = alvo[i:i + bloco]
            pa = p[np.arange(len(a)), a]
            lps.append(np.log(pa + 1e-12))
            top10 = np.argpartition(-p, 10, axis=1)[:, :10]
            tops.append(np.any(top10 == a[:, None], axis=1))
        return np.concatenate(lps), np.concatenate(tops)


def construir_vocab(treino_tokens, V):
    contagem = {}
    for w in treino_tokens:
        contagem[w] = contagem.get(w, 0) + 1
    mais = sorted(contagem.items(), key=lambda kv: -kv[1])[: V - 2]
    itos = ["<pad>", "<unk>"] + [w for w, _ in mais]
    return itos, {w: i for i, w in enumerate(itos)}


def montar_contexto(seq, ctx):
    """seq: ids de uma sequência. Retorna (N, ctx) com os ctx anteriores de cada posição."""
    pad = np.concatenate([np.full(ctx, PAD, dtype=np.int64), seq])
    return np.stack([pad[i:i + ctx] for i in range(len(seq))]), seq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entrada", default="wiki_dados")
    ap.add_argument("--saida", default="resultados_nn")
    ap.add_argument("--vocab", type=int, default=8000)
    ap.add_argument("--ctx", type=int, default=3)
    ap.add_argument("--dim", type=int, default=32)
    ap.add_argument("--oculta", type=int, default=128)
    ap.add_argument("--epocas", type=int, default=8)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=0.015)
    ap.add_argument("--lr_emb", type=float, default=0.5)
    args = ap.parse_args()

    treino_f, teste_f = separa(args.entrada)
    treino_tok = []
    for f in treino_f:
        treino_tok += tokens(f)
    itos, stoi = construir_vocab(treino_tok, args.vocab)
    V = len(itos)

    def ids_de(lista):
        out = []
        for f in lista:
            out.append([stoi.get(w, UNK) for w in tokens(f)])
        return out

    seqs_tr = ids_de(treino_f)
    X, Y = [], []
    for s in seqs_tr:
        if len(s) < 2:
            continue
        c, a = montar_contexto(np.array(s, dtype=np.int64), args.ctx)
        X.append(c); Y.append(a)
    X = np.concatenate(X); Y = np.concatenate(Y)

    # Teste: mesmos alvos pros baselines (palavras presentes no vocabulário da rede)
    alvo_txt = []
    for f in teste_f:
        alvo_txt += tokens(f)
    alvo_txt = alvo_txt[:20000]
    vocab_set = set(stoi)
    idx_in = [i for i, w in enumerate(alvo_txt) if w in vocab_set and i >= 2]
    tok_ids = np.array([stoi.get(w, UNK) for w in alvo_txt], dtype=np.int64)
    Xt, _ = montar_contexto(tok_ids, args.ctx)
    Xt = Xt[idx_in]; Yt = tok_ids[idx_in]

    print(f"treino: {len(X)} exemplos | vocab {V} | teste: {len(Yt)} alvos", flush=True)
    rede = RedeLM(V, ctx=args.ctx, dim=args.dim, oculta=args.oculta)
    rng = np.random.default_rng(0)
    t0 = time.time()
    passos_total = args.epocas * max(1, len(X) // args.batch)
    passo_g = 0
    for ep in range(1, args.epocas + 1):
        temp = 1.0 - 0.75 * ((ep - 1) / max(args.epocas - 1, 1))
        perm = rng.permutation(len(X))
        perdas = []
        for i in range(0, len(X) - args.batch + 1, args.batch):
            b = perm[i:i + args.batch]
            frac = passo_g / passos_total
            lr = args.lr * (1.0 - 0.5 * frac)
            perdas.append(rede.passo(X[b], Y[b], lr, args.lr_emb, temp))
            passo_g += 1
        lp, top = rede.prob_alvos(Xt, Yt)
        print(f"epoca {ep} | temp {temp:.2f} | loss treino {np.mean(perdas):.3f} | "
              f"ppl teste {math.exp(-lp.mean()):.1f} | top10 {top.mean():.3f} | {time.time()-t0:.0f}s",
              flush=True)

    lp, top = rede.prob_alvos(Xt, Yt)
    res = {"rede_1bit": {"ppl": round(float(math.exp(-lp.mean())), 2), "cobertura": 1.0,
                         "top10": round(float(top.mean()), 4), "n": int(len(Yt))},
           "config": vars(args), "vocab": V, "tempo_s": round(time.time() - t0, 1)}

    # Baselines de contagem nos MESMOS alvos (vocabulário da rede)
    ng = Ngram(treino_f)
    alvo_completo = tokens(" ".join(alvo_txt))
    for nome in ("uni", "big", "tri"):
        res[nome] = avalia_ngram(nome, ng, alvo_completo[:len(alvo_txt)], vocab_set)
    os.makedirs(args.saida, exist_ok=True)
    with open(os.path.join(args.saida, "resultados_nn.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
