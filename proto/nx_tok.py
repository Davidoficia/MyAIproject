"""Treino do Nx com subpalavras (BPE 8000) e janela crescente por anéis, nos dados web.

Reaproveita as funções de proto.py (gradiente manual, passadas, avaliação), com V=8000.
- Janela de treino: trechos aleatórios de L=48 tokens do fluxo de treino (atravessam frases).
- Retoma do checkpoint se existir (CKPT/ckpt.npz). Salva ao fim do tempo (TEMPO_S) e a cada 15 min.
- Ao fim, avalia na reserva (1% das linhas) com bits por caractere.

Variáveis: TREINO (txt), TOK (tokenizer.json), CKPT (pasta), TEMPO_S (segundos), SEMENTE (padrão 0).
Uso: python3 -I proto/nx_tok.py
"""
import json, os, random, sys, time
import numpy as np
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import proto as P  # noqa: E402

# Configuração do modelo: sobrescreve as constantes do proto (funções leem essas globais)
P.V, P.D, P.HD = 8000, 64, 192
L, LOTE, ESQ = P.L, 32, "cresce"
TREINO = os.environ["TREINO"]; TOK = os.environ["TOK"]; CKPT = os.environ["CKPT"]
TEMPO_S = float(os.environ.get("TEMPO_S", "3600")); SEMENTE = int(os.environ.get("SEMENTE", "0"))
CHECK_S = 900
PARAMS = ["E", "W1", "b1", "W2", "b2"]


def carrega_linhas():
    linhas = [l.rstrip("\n") for l in open(TREINO, encoding="utf-8") if l.strip()]
    random.Random(0).shuffle(linhas)  # mesma divisão do tokenizer_bpe.py
    reserva = linhas[: max(1, len(linhas) // 100)]
    return linhas[len(reserva):], reserva


def salva(params, m, v, step, caminho):
    os.makedirs(os.path.dirname(caminho) or ".", exist_ok=True)
    d = {k: params[k] for k in PARAMS}
    d.update({f"m_{k}": m[k] for k in PARAMS}); d.update({f"v_{k}": v[k] for k in PARAMS})
    d["step"] = np.array(step)
    np.savez(caminho, **d)


def main():
    tok = Tokenizer.from_file(TOK)
    treino_l, reserva_l = carrega_linhas()
    t0 = time.time()
    enc = tok.encode_batch(treino_l)
    stream = np.concatenate([np.array(e.ids, dtype=np.int32) for e in enc])
    cnt = np.bincount(stream, minlength=P.V).astype(P.DT) + 1
    uni = (cnt / cnt.sum()).astype(P.DT)
    print(f"fluxo de treino: {len(stream):,} tokens | preparo {time.time()-t0:.0f}s", flush=True)

    ckpt = os.path.join(CKPT, "ckpt.npz")
    rng = np.random.default_rng(SEMENTE)
    if os.path.exists(ckpt):
        z = np.load(ckpt)
        params = {k: z[k].astype(P.DT) for k in PARAMS}
        m = {k: z[f"m_{k}"].astype(P.DT) for k in PARAMS}; v = {k: z[f"v_{k}"].astype(P.DT) for k in PARAMS}
        step = int(z["step"]); print(f"retomando do passo {step}", flush=True)
    else:
        params = P.inicia(rng, uni)
        m = {k: np.zeros_like(x) for k, x in params.items()}; v = {k: np.zeros_like(x) for k, x in params.items()}
        step = 0; print("modelo novo", flush=True)
    npar = sum(x.size for x in params.values())
    print(f"parâmetros: {npar:,}", flush=True)

    t_inicio = time.time(); t_ck = t_inicio; perda = 0.0; n = 0
    while time.time() - t_inicio < TEMPO_S:
        step += 1
        idx = rng.integers(0, len(stream) - L, LOTE)
        Tok = stream[idx[:, None] + np.arange(L)].astype(np.int64)
        mask = P.mascara(Tok, rng, 0.3, 0.6)
        t = int(rng.integers(0, P.K))
        Pm = np.tile(uni, (mask.sum(), 1)).astype(P.DT)
        for k in range(t):
            Pm = P.passa(params, Tok, mask, Pm, P.abertas(ESQ, k))
        loss, g = P.passo_grad(params, Tok, mask, Pm, P.abertas(ESQ, t))
        perda += loss; n += 1
        for k in PARAMS:
            m[k] = 0.9 * m[k] + 0.1 * g[k]; v[k] = 0.999 * v[k] + 0.001 * g[k] ** 2
            params[k] -= 2e-3 * (m[k] / (1 - 0.9 ** step)) / (np.sqrt(v[k] / (1 - 0.999 ** step)) + 1e-8)
        params["E"][P.PAD] = 0
        if step % 500 == 0:
            print(f"passo {step}: perda {perda/n:.3f} ({time.time()-t_inicio:.0f}s)", flush=True); perda = 0.0; n = 0
        if time.time() - t_ck > CHECK_S:
            salva(params, m, v, step, ckpt); t_ck = time.time(); print(f"checkpoint no passo {step}", flush=True)
    salva(params, m, v, step, ckpt)
    print(f"checkpoint final no passo {step}", flush=True)

    # avaliação na reserva, com a mesma métrica do protótipo (bits por caractere dos tokens mascarados)
    te = []
    for e in tok.encode_batch(reserva_l):
        ids = e.ids[:L]; cl = [b - a for a, b in e.offsets[:L]]
        if len(ids) >= 3:
            te.append((np.array(ids), np.array(cl)))
    res = P.avalia(params, te, uni, ESQ)
    res.update({"passo": step, "parametros": npar, "sentencas_reserva": len(te)})
    json.dump(res, open(os.path.join(CKPT, "avaliacao.json"), "w"), indent=1)
    print("AVALIAÇÃO", json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
