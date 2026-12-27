"""Best-of-N com a Albertina como juiz, sobre o Nx de palavras (nx_grande).
Gera N candidatos por amostra (preenchimento com K passos), pontua cada um com PLL médio da Albertina
e compara o melhor com um candidato aleatório. Sem treino: só seleção.
"""
import json, random, sys
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForMaskedLM

L, K, D, V, MASK, PAD = 12, 8, 64, 8003, 2, 0
NCAND = int(sys.argv[1]) if len(sys.argv) > 1 else 64
NAMOSTRAS = int(sys.argv[2]) if len(sys.argv) > 2 else 6
z = np.load("nx_grande.npz")
E, uni = z["E"], z["uni"]
W = {k: z[k] for k in ["W1", "b1", "W2", "b2"]}
itos = json.load(open("nx_grande.json"))["itos"]
R = 2


def monta(Tok, mask, P):
    Lc = Tok.shape[1]
    X = E[Tok].copy()
    X[mask] = P[mask] @ E
    Xp = np.zeros((Tok.shape[0], Lc + 4, D), np.float32); Xp[:, 2:Lc + 2] = X
    F = np.concatenate([Xp[:, 0:Lc], Xp[:, 1:Lc + 1], X, Xp[:, 3:Lc + 3], Xp[:, 4:Lc + 4]], axis=2)
    return F[mask]


def passe(F):
    H = np.tanh(F @ W["W1"] + W["b1"])
    zz = H @ W["W2"] + W["b2"]; zz -= zz.max(1, keepdims=True)
    p = np.exp(zz); p /= p.sum(1, keepdims=True)
    return p


def gera(rng, rep=1.5, temp=0.9, topk=30):
    Tok = np.full((1, L), MASK, np.int64); mask = Tok == MASK
    P = np.zeros((1, L, V), np.float32); P[mask] = uni
    P[:, :, :3] = 0; P /= P.sum(-1, keepdims=True)
    for k in range(K):
        F = monta(Tok, mask, P); p = passe(F); p[:, :3] = 0
        pos = np.where(mask[0])[0]
        P[0, pos] = p
        if len(pos) == 0: break
        n_fixa = max(1, int(np.ceil(len(pos) / (K - k))))
        conf = p.max(1); ordem = pos[np.argsort(-conf)]
        for i in ordem[:n_fixa]:
            q = P[0, i].astype(np.float64).copy()
            for t in set(Tok[0][Tok[0] != MASK]): q[t] /= rep
            idx = np.argsort(-q)[:topk]; r = q[idx] ** (1 / temp); r /= r.sum()
            Tok[0, i] = int(rng.choice(idx, p=r)); mask[0, i] = False
            P[0, i] = 0; P[0, i, Tok[0, i]] = 1
    if mask.any():
        F = monta(Tok, mask, P); p = passe(F); p[:, :3] = 0
        for j, i in enumerate(np.where(mask[0])[0]): Tok[0, i] = int(p[j].argmax())
    t = " ".join(itos[i] for i in Tok[0])
    for s in [" ,", " .", " !", " ?", " ;", " :"]: t = t.replace(s, s.strip())
    return t


tok = AutoTokenizer.from_pretrained("PORTULAN/albertina-100m-portuguese-ptbr-encoder")
mod = AutoModelForMaskedLM.from_pretrained("PORTULAN/albertina-100m-portuguese-ptbr-encoder").eval()


@torch.no_grad()
def pll_medio(frase):
    ids = tok(frase, return_tensors="pt")["input_ids"][0]
    n = len(ids) - 2
    if n < 1: return -99.0
    lote = ids.repeat(n, 1); pos = torch.arange(n)
    lote[pos, pos + 1] = tok.mask_token_id
    lp = torch.log_softmax(mod(input_ids=lote).logits, -1)
    return lp[pos, pos + 1, ids[1:-1]].mean().item()


rng = np.random.default_rng(0); random.seed(0)
print(f"candidatos por amostra: {NCAND} | amostras: {NAMOSTRAS}", flush=True)
for a in range(NAMOSTRAS):
    cands = list({gera(rng) for _ in range(NCAND)})
    notas = [(pll_medio(c), c) for c in cands]
    notas.sort(reverse=True)
    rnd = random.choice(notas)
    print(f"\n== amostra {a+1} ({len(cands)} distintos)", flush=True)
    print(f"  MELHOR  PLL {notas[0][0]:+.3f}: {notas[0][1]}", flush=True)
    print(f"  ALEAT.  PLL {rnd[0]:+.3f}: {rnd[1]}", flush=True)
    print(f"  média dos candidatos: {np.mean([n for n,_ in notas]):+.3f}", flush=True)
