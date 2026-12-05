"""Classificador estático de contexto (sem gradiente, só contagem + dedução).
- Categorias: fecho transitivo de é_um, propagado 1 passo por sinônimos.
- Escore de contexto incremental: 1 atualização por token (custo O(categorias), não O(L)).
- Filtro com fallback: candidatos da categoria ativa vêm do banco (vocab + categorias),
  com anti-repetição pelo uso no texto gerado."""
from collections import Counter, defaultdict


def _fecho(w, direto):
    vistos, fila = set(), list(direto.get(w, ()))
    while fila:
        x = fila.pop()
        if x in vistos: continue
        vistos.add(x)
        fila.extend(direto.get(x, ()))
    return vistos


def construir_categorias(fatos):
    """fatos: iterável de (s, r, o). Retorna dict palavra -> set(categorias)."""
    direto, sinonimos = defaultdict(set), defaultdict(set)
    for s, r, o in fatos:
        if r == "é_um":
            direto[s].add(o)
        elif r in ("similar_a", "sinonimo_de"):
            sinonimos[s].add(o); sinonimos[o].add(s)
    cat = {w: _fecho(w, direto) for w in set(direto) | set(sinonimos)}
    for w, sims in sinonimos.items():
        if not cat.get(w):
            for s2 in sims:
                if cat.get(s2):
                    cat.setdefault(w, set()).update(cat[s2])
    return {w: c for w, c in cat.items() if c}


class Classificador:
    def __init__(self, fatos, decay=0.9, limiar=0.3, beta=1.0, freq=None):
        self.decay, self.limiar, self.beta = decay, limiar, beta
        self.cat = construir_categorias(fatos)
        self.freq = freq or {}

    def categorias(self, tok):
        return self.cat.get(tok, set())

    # --- versão lenta (referência para testes) ---
    def ativa(self, tokens):
        score, w, total = Counter(), 1.0, 0.0
        for tok in reversed(tokens):
            cs = self.categorias(tok)
            if cs:
                for c in cs: score[c] += w
                total += w
            w *= self.decay
        if not score or total == 0:
            return None
        cat, val = score.most_common(1)[0]
        return cat if val / total >= self.limiar else None

    # --- versão incremental ---
    def estado(self):
        return {"score": Counter(), "total": 0.0, "uso": Counter()}

    def add(self, est, tok):
        d = self.decay
        for c in est["score"]:
            est["score"][c] *= d
        est["total"] *= d
        cs = self.categorias(tok)
        if cs:
            for c in cs: est["score"][c] += 1.0
            est["total"] += 1.0

    def ativa_estado(self, est):
        if not est["score"] or est["total"] <= 0:
            return None
        cat, val = est["score"].most_common(1)[0]
        return cat if val / est["total"] >= self.limiar else None

    def ajustar_estado(self, dist, est):
        cat = self.ativa_estado(est)
        if cat is None: return dist
        pesos = {c: p * (1 + self.beta) if cat in self.categorias(c) else p
                 for c, p in dist.items()}
        s = sum(pesos.values())
        return {c: v / s for c, v in pesos.items()} if s > 0 else dist

    def membros(self, cat, K=30):
        lista = sorted(((self.freq.get(w, 1), w) for w, cs in self.cat.items() if cat in cs),
                       reverse=True)
        return [(f, w) for f, w in lista[:K]]

    def ajustar_filtro(self, dist, est, eps=0.2, K=30):
        """Mistura a distribuição do n-grama com os candidatos da categoria ativa.
        Anti-repetição: quanto mais uma palavra já saiu, menor o peso dela."""
        cat = self.ativa_estado(est)
        if cat is None: return dist
        mem = self.membros(cat, K)
        if not mem: return dist
        tot = sum(f for f, _ in mem)
        out = {c: p * (1 - eps) for c, p in dist.items()}
        for f, w in mem:
            peso = (f / tot) / (1 + est["uso"][w])
            out[w] = out.get(w, 0.0) + eps * peso
        s = sum(out.values())
        return {c: v / s for c, v in out.items()} if s > 0 else dist

    def registrar_uso(self, est, tok):
        est["uso"][tok] += 1


class ClassificadorBanco(Classificador):
    """Mesma lógica, mas categorias e membros vêm do banco (tabelas categorias + vocab)."""
    def __init__(self, banco, decay=0.9, limiar=0.3, beta=1.0):
        self.banco = banco
        self.decay, self.limiar, self.beta = decay, limiar, beta
        self.cat = defaultdict(set)
        for tok, c in banco.conn.execute("SELECT token, categoria FROM categorias"):
            self.cat[tok].add(c)
        self.freq = dict(banco.conn.execute("SELECT token, freq FROM vocab").fetchall())
        self._cache = {}

    def membros(self, cat, K=30):
        if cat not in self._cache:
            self._cache[cat] = self.banco.conn.execute(
                "SELECT c.token, v.freq FROM categorias c JOIN vocab v ON v.token = c.token "
                "WHERE c.categoria = ? ORDER BY v.freq DESC LIMIT 200", (cat,)).fetchall()
        return [(f, w) for w, f in self._cache[cat][:K]]


def persistir_categorias(clf, banco):
    banco.conn.execute("CREATE TABLE IF NOT EXISTS categorias "
                       "(token TEXT, categoria TEXT, PRIMARY KEY (token, categoria))")
    banco.conn.execute("DELETE FROM categorias")
    banco.conn.executemany("INSERT INTO categorias VALUES (?,?)",
                           [(w, c) for w, cs in clf.cat.items() for c in cs])
    banco.conn.commit()
