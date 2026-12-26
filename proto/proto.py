"""Protótipo: Nx com subpalavras (BPE) e janela crescente por anéis.
Compara 3 esquemas, mesmo orçamento e mesma semente:
  fixa   : só 2+2 tokens exatos (controle)
  cresce : passada k abre anéis até raio [4, 8, 16][k]
  todas  : todos os anéis abertos em todas as passadas (controle de "contexto sem ordem")
Treino: temas animais, cidades, ciência. Teste: história (tokenizador não vê o teste).
Numpy puro, gradiente manual. Uso: GC=1 python3 proto.py (checagem de gradiente)
"""
import json, os, time
import numpy as np
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, trainers


GC = os.environ.get("GC") == "1"
DT = np.float64 if GC else np.float32
V, D, HD, L, R, NB, K = 4000, 32, 128, 48, 16, 11, 3
PAD, UNK, MASK = 0, 1, 2
MAXD = [4, 8, 16]                  # raio máximo de cada anel
BANDAS = [(3, 4), (5, 8), (9, 16)]  # distâncias de cada anel
CORP = os.environ.get("CORP", "/home/claude/nx_proto/corpus")
SEED = int(os.environ.get("SEED", "0"))
ESQ = os.environ.get("ESQ")  # se vazio, roda os 3 esquemas
S = int(os.environ.get("PASSOS", "3000"))
LOTE = 32
LN2 = np.log(2)


def le(tema):
    return [l.strip() for l in open(f"{CORP}/wiki_{tema}.txt", encoding="utf-8") if len(l.strip()) >= 10]


def treina_tok(linhas):
    tok = Tokenizer(models.BPE(unk_token="[UNK]"))
    tok.normalizer = normalizers.Lowercase()
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.train_from_iterator(linhas, trainer=trainers.BpeTrainer(vocab_size=V, special_tokens=["[PAD]", "[UNK]", "[MASK]"]))
    return tok


def codifica(tok, linhas):
    out = []
    for l in linhas:
        e = tok.encode(l)
        ids = e.ids[:L]
        if len(ids) >= 3:
            out.append((np.array(ids), np.array([b - a for a, b in e.offsets[:L]])))
    return out


def lote(sents, idx):
    Tok = np.zeros((len(idx), L), np.int64); CL = np.zeros((len(idx), L))
    for r, i in enumerate(idx):
        ids, cl = sents[i]
        Tok[r, :len(ids)] = ids; CL[r, :len(ids)] = cl
    return Tok, CL


def mascara(Tok, rng, lo, hi):
    mask = np.zeros(Tok.shape, bool)
    for r in range(Tok.shape[0]):
        n = int((Tok[r] != PAD).sum())
        m = rng.random(n) < rng.uniform(lo, hi)
        if not m.any():
            m[rng.integers(n)] = True
        mask[r, :n] = m
    return mask


def abertas(esq, k):
    """Quais anéis (3) estão abertos na passada k."""
    if esq == "fixa":
        return [False, False, False]
    if esq == "todas":
        return [True, True, True]
    r = [4, 8, 16][min(k, 2)]
    return [r >= MAXD[b] for b in range(3)]


def termos(ab, Vp, bi, ii):
    """Lista de (bloco, deslocamento, peso) das entradas do MLP. Peso = validade / tamanho do anel."""
    items = [(0, 0, np.ones(len(bi), DT))]                     # centro (X[mask])
    for blk, s, d in [(1, -1, 1), (2, -1, 2), (3, 1, 1), (4, 1, 2)]:
        items.append((blk, s * d, Vp[bi, R + ii + s * d]))     # vizinhos exatos
    for si, s in enumerate([-1, 1]):
        for b, (lo, hi) in enumerate(BANDAS):
            if not ab[b]:
                continue
            vs = [Vp[bi, R + ii + s * d] for d in range(lo, hi + 1)]
            cnt = np.maximum(sum(vs), 1)
            for d, v in zip(range(lo, hi + 1), vs):
                items.append((5 + si * 3 + b, s * d, v / cnt))
    return items


def monta(Tok, mask, Pm, E):
    X = E[Tok].astype(DT)
    bi, ii = np.where(mask)
    X[bi, ii] = Pm @ E
    Xp = np.zeros((Tok.shape[0], L + 2 * R, D), DT); Xp[:, R:R + L] = X
    Vp = np.zeros((Tok.shape[0], L + 2 * R), DT); Vp[:, R:R + L] = (Tok != PAD)
    return Xp, Vp, bi, ii


def passa(P, Tok, mask, Pm, ab, grad=False):
    E, W1, b1, W2, b2 = P["E"], P["W1"], P["b1"], P["W2"], P["b2"]
    Xp, Vp, bi, ii = monta(Tok, mask, Pm, E)
    items = termos(ab, Vp, bi, ii)
    F = np.zeros((len(bi), NB, D), DT)
    for blk, off, w in items:
        F[:, blk] += Xp[bi, R + ii + off] * w[:, None]
    Fl = F.reshape(len(bi), NB * D)
    H = np.tanh(Fl @ W1 + b1)
    z = H @ W2 + b2; z -= z.max(1, keepdims=True)
    p = np.exp(z); p /= p.sum(1, keepdims=True)
    if not grad:
        return p
    y = Tok[mask]; M = len(y); ar = np.arange(M)
    loss = -np.log(p[ar, y] + 1e-12).mean()
    dz = p.copy(); dz[ar, y] -= 1; dz /= M
    g = {"W2": H.T @ dz, "b2": dz.sum(0)}
    dpre = (dz @ W2.T) * (1 - H * H)
    g["W1"] = Fl.T @ dpre; g["b1"] = dpre.sum(0)
    dF = (dpre @ W1.T).reshape(M, NB, D)
    dXp = np.zeros_like(Xp)
    for blk, off, w in items:
        np.add.at(dXp, (bi, R + ii + off), dF[:, blk] * w[:, None])
    dX = dXp[:, R:R + L]
    gE = np.zeros_like(E)
    um = ~mask
    np.add.at(gE, Tok[um], dX[um])
    gE += Pm.T @ dX[mask]
    gE[PAD] = 0
    g["E"] = gE
    return loss, g


def inicia(rng, uni):
    P = {"E": rng.normal(0, 0.1, (V, D)).astype(DT), "W1": rng.normal(0, 1 / np.sqrt(NB * D), (NB * D, HD)).astype(DT),
         "b1": np.zeros(HD, DT), "W2": rng.normal(0, 1 / np.sqrt(HD), (HD, V)).astype(DT), "b2": np.zeros(V, DT)}
    P["E"][PAD] = 0
    return P


def treino(sents, uni, esq, seed=0):
    rng = np.random.default_rng(seed)
    P = inicia(rng, uni)
    m = {k: np.zeros_like(v) for k, v in P.items()}; v2 = {k: np.zeros_like(v) for k, v in P.items()}
    t0 = time.time(); perda = 0.0
    for step in range(1, S + 1):
        Tok, _ = lote(sents, rng.integers(0, len(sents), LOTE))
        mask = mascara(Tok, rng, 0.3, 0.6)
        t = int(rng.integers(0, K))
        Pm = np.tile(uni, (mask.sum(), 1)).astype(DT)
        for k in range(t):
            Pm = passa(P, Tok, mask, Pm, abertas(esq, k))
        loss, g = passo_grad(P, Tok, mask, Pm, abertas(esq, t))
        perda += loss
        for k in P:
            m[k] = 0.9 * m[k] + 0.1 * g[k]; v2[k] = 0.999 * v2[k] + 0.001 * g[k] ** 2
            P[k] -= 2e-3 * (m[k] / (1 - 0.9 ** step)) / (np.sqrt(v2[k] / (1 - 0.999 ** step)) + 1e-8)
        P["E"][PAD] = 0
        if step % 500 == 0:
            print(f"  [{esq}] passo {step}/{S}: perda {perda/500:.3f} ({time.time()-t0:.0f}s)", flush=True); perda = 0.0
    return P


def passo_grad(P, Tok, mask, Pm, ab):
    return passa(P, Tok, mask, Pm, ab, grad=True)


def avalia(P, sents, uni, esq):
    rng = np.random.default_rng(123)
    nll = 0.0; chars = 0.0; acc = 0; n = 0
    for ini in range(0, len(sents), 64):
        Tok, CL = lote(sents, range(ini, min(ini + 64, len(sents))))
        mask = mascara(Tok, rng, 0.3, 0.3)
        Pm = np.tile(uni, (mask.sum(), 1)).astype(DT)
        for k in range(K):
            p = passa(P, Tok, mask, Pm, abertas(esq, k)); Pm = p
        y = Tok[mask]; ar = np.arange(len(y))
        nll += -np.log(p[ar, y] + 1e-12).sum(); chars += CL[mask].sum()
        acc += int((p.argmax(1) == y).sum()); n += len(y)
    return {"acerto": acc / n, "bits_por_caractere": (nll / LN2) / chars, "tokens_mascarados": n}


def gradcheck():
    rng = np.random.default_rng(1)
    sents = [(rng.integers(3, V, 12), np.ones(12)) for _ in range(3)]
    Tok, _ = lote(sents, range(3))
    mask = mascara(Tok, rng, 0.3, 0.5)
    uni = np.full(V, 1 / V, DT)
    P = inicia(rng, uni)
    Pm = np.tile(uni, (mask.sum(), 1)).astype(DT)
    ab = [True, True, True]
    _, g = passo_grad(P, Tok, mask, Pm, ab)
    worst = 0.0
    for name, idx in [("E", (Tok[0, 0], 3)), ("E", (Tok[1, 4], 7)), ("W1", (5, 9)), ("W2", (7, 11)), ("b1", (4,))]:
        eps = 1e-6
        Q = {k: v.copy() for k, v in P.items()}
        Q[name][idx] += eps; lp = passo_grad(Q, Tok, mask, Pm, ab)[0]
        Q[name][idx] -= 2 * eps; lm = passo_grad(Q, Tok, mask, Pm, ab)[0]
        num = (lp - lm) / (2 * eps); an = g[name][idx]
        worst = max(worst, abs(num - an) / max(1e-8, abs(num) + abs(an)))
        print(f"  {name}{idx}: analítico {an:+.6e} numérico {num:+.6e}")
    print("erro relativo máximo:", worst)


if __name__ == "__main__":
    if GC:
        gradcheck(); raise SystemExit
    treino_l = le("animais") + le("cidades") + le("ciencia")
    teste_l = le("historia")
    tok = treina_tok(treino_l)
    tr = codifica(tok, treino_l); te = codifica(tok, teste_l)
    tok_te = [t for s, _ in te for t in s]
    palavras_te = sum(len(l.split()) for l in teste_l)
    print(f"treino: {len(tr)} frases | teste: {len(te)} frases")
    print(f"teste: UNK {np.mean(np.array(tok_te) == UNK):.2%} | tokens/palavra {len(tok_te)/palavras_te:.2f}")
    cnt = np.bincount(np.concatenate([s for s, _ in tr]), minlength=V).astype(DT) + 1
    uni = cnt / cnt.sum()
    res = {}
    for esq in ([ESQ] if ESQ else ["fixa", "cresce", "todas"]):
        t0 = time.time()
        P = treino(tr, uni, esq, seed=SEED)
        r = avalia(P, te, uni, esq); r["tempo_s"] = round(time.time() - t0)
        res[esq] = r
        print(f"RESULTADO {esq}: acerto {r['acerto']:.2%} | bits/caractere {r['bits_por_caractere']:.3f} | {r['tokens_mascarados']} tokens", flush=True)
    json.dump({"seed": SEED, "resultados": res}, open(f"resultados_{ESQ or 'todos'}_{SEED}.json", "w"), indent=1)
