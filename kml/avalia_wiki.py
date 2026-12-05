"""
Avalia KML x baselines em texto da Wikipédia pt (pasta wiki_dados/, uma frase por linha).

Split: por arquivo (tema), as últimas 10% das frases viram teste (bloco contíguo, sem
embaralhar, pra não vazar frase vizinha do mesmo artigo pro treino).
Métricas no teste (mesmos alvos pra todos os modelos):
  - perplexidade in-vocab (alvos fora do vocabulário de treino são ignorados)
  - cobertura: fração dos alvos com probabilidade > 0
  - top-10: alvo entre as 10 previsões mais prováveis
Modelos: unigrama, bigrama+unigrama (Laplace), trigrama interpolado (0.6/0.3/0.1), KML (grafo + backoff).
O KML é treinado só com o treino e roda por token, então o teste é limitado (--max_teste).

Uso: python3 kml/avalia_wiki.py --entrada wiki_dados --saida resultados
"""
import argparse
import glob
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kml_v21 as K  # noqa: E402

TOKEN = re.compile(r"\w+|[^\w\s]")
FLOOR = 1e-12


def tokens(s):
    return TOKEN.findall(s.lower())


def separa(entrada, frac_teste=0.1):
    treino, teste = [], []
    for caminho in sorted(glob.glob(os.path.join(entrada, "wiki_*.txt"))):
        linhas = [l.strip() for l in open(caminho, encoding="utf-8") if l.strip()]
        corte = int(len(linhas) * (1 - frac_teste))
        treino += linhas[:corte]
        teste += linhas[corte:]
    return treino, teste


class Ngram:
    def __init__(self, frases):
        self.uni, self.bi, self.tri = Counter(), defaultdict(Counter), defaultdict(Counter)
        for f in frases:
            t = ["<s>", "<s>"] + tokens(f) + ["</s>"]
            for i in range(2, len(t)):
                self.uni[t[i]] += 1
                self.bi[t[i - 1]][t[i]] += 1
                self.tri[(t[i - 2], t[i - 1])][t[i]] += 1
        self.total = sum(self.uni.values())
        self.V = len(self.uni) + 1

    def p_uni(self, w):  # Laplace
        return (self.uni.get(w, 0) + 1) / (self.total + self.V)

    def dist(self, p2, p1, modelo):
        """Distribuição sobre o vocabulário (top-K) pro modelo indicado."""
        if modelo == "uni":
            return dict(self.uni.most_common(50))
        if modelo == "big":
            c = self.bi.get(p1)
            return dict(c.most_common(50)) if c else dict(self.uni.most_common(50))
        # tri interpolado
        d = defaultdict(float)
        for w, n in self.uni.most_common(50):
            d[w] += 0.1 * n / self.total
        c = self.bi.get(p1)
        if c:
            tot = sum(c.values())
            for w, n in c.most_common(50):
                d[w] += 0.3 * n / tot
        c3 = self.tri.get((p2, p1))
        if c3:
            tot = sum(c3.values())
            for w, n in c3.most_common(50):
                d[w] += 0.6 * n / tot
        return d

    def prob(self, p2, p1, w, modelo):
        if modelo == "uni":
            return self.p_uni(w)
        if modelo == "big":
            c = self.bi.get(p1)
            if c and sum(c.values()):
                return (c.get(w, 0) + 0.1) / (sum(c.values()) + 0.1 * self.V)
            return self.p_uni(w)
        pu = self.uni.get(w, 0) / self.total
        c = self.bi.get(p1)
        pb = (c.get(w, 0) / sum(c.values())) if c and sum(c.values()) else 0.0
        c3 = self.tri.get((p2, p1))
        pt = (c3.get(w, 0) / sum(c3.values())) if c3 and sum(c3.values()) else 0.0
        return 0.6 * pt + 0.3 * pb + 0.1 * pu


def avalia_ngram(modelo_nome, m, alvo, vocab):
    lp, n, cob, top10, dentro = 0.0, 0, 0, 0, 0
    for i in range(2, len(alvo)):
        w = alvo[i]
        if w not in vocab:
            continue
        dentro += 1
        p2, p1 = alvo[i - 2], alvo[i - 1]
        pr = m.prob(p2, p1, w, modelo_nome)
        lp += math.log(max(pr, FLOOR)); n += 1
        d = m.dist(p2, p1, modelo_nome)
        if pr > 0: cob += 1
        if w in [x for x, _ in sorted(d.items(), key=lambda kv: -kv[1])[:10]]: top10 += 1
    return metricas(lp, n, cob, top10, dentro)


def metricas(lp, n, cob, top10, dentro):
    n = max(n, 1)
    return {"ppl": round(math.exp(-lp / n), 2), "cobertura": round(cob / n, 4),
            "top10": round(top10 / n, 4), "n": n}


def avalia_kml(treino, alvo, vocab, pasta_db):
    os.makedirs(pasta_db, exist_ok=True)
    caminho = os.path.join(pasta_db, "kml_wiki.db")
    if os.path.exists(caminho):
        os.remove(caminho)
    t0 = time.time()
    m = K.KMLv21(caminho_db=caminho, ordem=3)
    m.treinar("\n".join(treino))
    t_treino = time.time() - t0
    g = m.gerador.grafo
    lp, n, cob, top10, dentro = 0.0, 0, 0, 0, 0
    for i, w in enumerate(alvo):
        if w not in vocab:
            continue
        dentro += 1
        prefixo = alvo[:i]
        ctx = prefixo[-g.ordem:]
        dist, _ = g.distribuicao(ctx)
        if not dist and ctx:
            dist, _ = g.distribuicao(ctx[-1:])
        if not dist and prefixo:
            dist = m.transicao.fallback_tipo(prefixo[-1])
        if not dist:
            dist = m.transicao.fallback_unigrama()
        pr = dist.get(w, 0.0) if dist else 0.0
        if pr > 0: cob += 1
        if dist and w in [x for x, _ in sorted(dist.items(), key=lambda kv: -kv[1])[:10]]:
            top10 += 1
        lp += math.log(pr if pr > 0 else FLOOR); n += 1
    m.fechar()
    r = metricas(lp, n, cob, top10, dentro)
    r["tempo_treino_s"] = round(t_treino, 1)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entrada", default="wiki_dados")
    ap.add_argument("--saida", default="resultados")
    ap.add_argument("--max_teste", type=int, default=20000, help="tokens-alvo máximos no teste")
    ap.add_argument("--max_treino", type=int, default=0, help="frases de treino máximas (0 = tudo)")
    args = ap.parse_args()

    treino, teste = separa(args.entrada)
    if args.max_treino:
        treino = treino[: args.max_treino]
    alvo = []
    for f in teste:
        alvo += tokens(f)
        if len(alvo) >= args.max_teste:
            break
    alvo = alvo[: args.max_teste]
    vocab = set(tokens(" ".join(treino)))

    ng = Ngram(treino)
    res = {"frases_treino": len(treino), "frases_teste": len(teste),
           "tokens_teste": len(alvo), "vocab_treino": len(vocab)}
    for nome in ("uni", "big", "tri"):
        res[nome] = avalia_ngram(nome, ng, alvo, vocab)
        print(nome, res[nome], flush=True)
    res["kml"] = avalia_kml(treino, alvo, vocab, os.path.join(args.saida, "db"))
    print("kml", res["kml"], flush=True)

    os.makedirs(args.saida, exist_ok=True)
    with open(os.path.join(args.saida, "resultados.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
