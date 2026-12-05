"""
KML v2.1 - Geração token-a-token com selectional restrictions
Unifica: grafo n-grama + similaridade declarativa + tipos emergentes
         + restrições por tipo + unidades compostas + validador + SQLite

Sem rede neural. Sem template. Sem backprop. Python 3.8+ puro.
"""
import sqlite3
import math
import os
import random
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass


# ============================================================
# 1. BANCO (SQLite)
# ============================================================

class Banco:
    def __init__(self, caminho="estado/kml_v21.db"):
        os.makedirs(os.path.dirname(caminho), exist_ok=True)
        self.conn = sqlite3.connect(caminho)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self._criar_tabelas()
        self._criar_tabelas_modelo()

    def _criar_tabelas_modelo(self):
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS vocab (token TEXT PRIMARY KEY, freq INTEGER);
            CREATE TABLE IF NOT EXISTS tipos_tok (token TEXT PRIMARY KEY, tipo TEXT);
            CREATE TABLE IF NOT EXISTS transicao (
                tipo_a TEXT, tipo_b TEXT, contagem INTEGER, PRIMARY KEY (tipo_a, tipo_b));
            CREATE TABLE IF NOT EXISTS restricoes (
                token TEXT, tipo TEXT, contagem INTEGER, PRIMARY KEY (token, tipo));
            CREATE TABLE IF NOT EXISTS seletividade (token TEXT PRIMARY KEY, sel REAL);
        """)
        self.conn.commit()

    def _criar_tabelas(self):
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS ngramas (
                contexto TEXT NOT NULL, token TEXT NOT NULL,
                contagem INTEGER NOT NULL DEFAULT 1,
                PRIMARY KEY (contexto, token)
            );
            CREATE INDEX IF NOT EXISTS idx_ng_topk ON ngramas(contexto, contagem DESC);

            CREATE TABLE IF NOT EXISTS totais (
                contexto TEXT PRIMARY KEY, total INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS fatos (
                sujeito TEXT, relacao TEXT, objeto TEXT,
                PRIMARY KEY (sujeito, relacao, objeto)
            );

            CREATE TABLE IF NOT EXISTS similares (
                token TEXT, similar TEXT, estado INTEGER DEFAULT 1,
                PRIMARY KEY (token, similar)
            );
            CREATE INDEX IF NOT EXISTS idx_sim_token ON similares(token);

            CREATE TABLE IF NOT EXISTS taxas (
                nome TEXT PRIMARY KEY, valor REAL,
                acertos INTEGER DEFAULT 0, testes INTEGER DEFAULT 0,
                culpa REAL DEFAULT 0.0
            );

            CREATE TABLE IF NOT EXISTS memoria (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                token TEXT, importancia REAL, estado_sim INTEGER DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_mem_imp ON memoria(importancia DESC);
        """)
        self.conn.commit()

    # --- n-gramas ---
    def inserir_ngrama(self, ctx, tok):
        self.conn.execute(
            """INSERT INTO ngramas (contexto, token, contagem) VALUES (?, ?, 1)
               ON CONFLICT(contexto, token) DO UPDATE SET contagem=contagem+1""",
            (ctx, tok))

    def distribuicao(self, ctx):
        cur = self.conn.execute(
            "SELECT token, contagem FROM ngramas WHERE contexto=?", (ctx,))
        return dict(cur.fetchall())

    def topk(self, ctx, K=16):
        """Lê só os K tokens mais prováveis (índice composto) + total do contexto."""
        cur = self.conn.execute(
            "SELECT token, contagem FROM ngramas WHERE contexto=? "
            "ORDER BY contagem DESC LIMIT ?", (ctx, K))
        rows = cur.fetchall()
        if not rows:
            return {}, 0
        tot = self.conn.execute(
            "SELECT total FROM totais WHERE contexto=?", (ctx,)).fetchone()
        return rows, (tot[0] if tot else 0)

    def recalcular_totais(self):
        self.conn.execute("DELETE FROM totais")
        self.conn.execute(
            "INSERT INTO totais SELECT contexto, SUM(contagem) FROM ngramas GROUP BY contexto")
        self.conn.commit()

    # --- fatos ---
    def inserir_fato(self, s, r, o):
        self.conn.execute("INSERT OR IGNORE INTO fatos VALUES (?,?,?)", (s, r, o))
        self.conn.execute("INSERT OR IGNORE INTO fatos VALUES (?,?,?)", (o, r+"_inv", s))

    def inserir_similar(self, a, b, estado=1):
        self.conn.execute("INSERT OR IGNORE INTO similares VALUES (?,?,?)", (a, b, estado))
        self.conn.execute("INSERT OR IGNORE INTO similares VALUES (?,?,?)", (b, a, estado))

    def similares_de(self, tok, M=8):
        cur = self.conn.execute(
            "SELECT similar, estado FROM similares WHERE token=? AND estado > 0 "
            "ORDER BY estado DESC LIMIT ?", (tok, M))
        return cur.fetchall()

    # --- taxas ---
    def salvar_taxa(self, t):
        self.conn.execute(
            """INSERT INTO taxas VALUES (?,?,?,?,?)
               ON CONFLICT(nome) DO UPDATE SET
                 valor=excluded.valor, acertos=excluded.acertos,
                 testes=excluded.testes, culpa=excluded.culpa""",
            (t.nome, t.valor, t.acertos, t.testes, t.culpa))

    def carregar_taxa(self, nome):
        cur = self.conn.execute(
            "SELECT valor, acertos, testes, culpa FROM taxas WHERE nome=?", (nome,))
        return cur.fetchone()

    def stats(self):
        cur = self.conn.cursor()
        return {t: cur.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                for t in ("ngramas", "fatos", "similares", "memoria")}

    def commit(self):
        self.conn.commit()

    def fechar(self):
        self.conn.close()


# ============================================================
# 2. TAXA ADAPTATIVA
# ============================================================

@dataclass
class Taxa:
    nome: str
    valor: float = 0.5
    min_val: float = 0.05
    max_val: float = 0.95
    lr: float = 0.05
    decaimento: float = 0.99
    acertos: int = 0
    testes: int = 0
    culpa: float = 0.0

    def score_ucb(self, n_total):
        if self.testes == 0:
            return float("inf")
        return (self.acertos/self.testes) + math.sqrt(
            2*math.log(max(n_total,1))/self.testes)

    def registrar(self, acertou, culpa=1.0):
        self.testes += 1
        if acertou:
            self.acertos += 1
            self.valor = min(self.max_val, self.valor + self.lr*0.5)
        else:
            self.culpa += culpa
            ajuste = self.lr*culpa*(self.decaimento**min(self.culpa,50))
            self.valor = max(self.min_val, self.valor - ajuste)
        self.culpa *= self.decaimento

    def __repr__(self):
        acc = self.acertos/self.testes if self.testes else 0.0
        return f"Taxa({self.nome}={self.valor:.3f}, acc={acc:.2f}, n={self.testes})"


# ============================================================
# 3. GRAFO N-GRAMA
# ============================================================

class Grafo:
    def __init__(self, banco: Banco, ordem=3):
        self.banco = banco
        self.ordem = ordem

    def treinar(self, tokens):
        for i in range(len(tokens)):
            for k in range(1, self.ordem+1):
                if i-k < 0: break
                ctx = " ".join(tokens[i-k:i])
                self.banco.inserir_ngrama(ctx, tokens[i])
        self.banco.commit()

    def distribuicao(self, ctx_tokens, K=16, ordem_max=None):
        top = self.ordem if ordem_max is None else min(ordem_max, self.ordem)
        for k in range(top, 0, -1):
            if len(ctx_tokens) < k: continue
            ctx = " ".join(ctx_tokens[-k:])
            rows, total = self.banco.topk(ctx, K)
            if rows and total >= 2:
                return {t: c/total for t, c in rows}, k
        return {}, 0


# ============================================================
# 4. EXPANSOR DE SIMILARIDADE
# ============================================================

class ExpansorSimilaridade:
    def __init__(self, banco: Banco, fator=0.5):
        self.banco = banco
        self.fator = fator

    def expandir(self, dist):
        if not dist:
            return dist
        exp = dict(dist)
        for tok, prob in dist.items():
            for sim, estado in self.banco.similares_de(tok):
                heranca = prob * self.fator * (1.0 if estado == 1 else 0.5)
                exp[sim] = exp.get(sim, 0.0) + heranca
        total = sum(exp.values())
        return {t: p/total for t, p in exp.items()}


# ============================================================
# 5. UNIDADES COMPOSTAS (PMI)
# ============================================================

def _especial(tok):
    """Marcadores como <EOS> não entram em merges PMI."""
    return tok.startswith("<") and tok.endswith(">")


class UnidadesCompostas:
    def __init__(self, banco: Banco, pmi_threshold=2.0, min_freq=3, max_merges=200):
        self.banco = banco
        self.max_merges = max_merges
        self.pmi_threshold = pmi_threshold
        self.min_freq = min_freq
        self.merges = {}

    def descobrir(self, tokens):
        candidatos = []
        bigramas = Counter(zip(tokens, tokens[1:]))
        unigramas = Counter(tokens)
        total = len(tokens)
        for (a, b), freq in bigramas.items():
            if freq < self.min_freq: continue
            if _especial(a) or _especial(b): continue
            p_ab = freq/total
            p_a = unigramas[a]/total
            p_b = unigramas[b]/total
            pmi = math.log2(p_ab/(p_a*p_b)) if p_a*p_b > 0 else 0
            if pmi >= self.pmi_threshold:
                candidatos.append((pmi, a, b))
        candidatos.sort(reverse=True)
        for pmi, a, b in candidatos[:self.max_merges]:
            comp = f"{a}-{b}"
            self.merges[(a, b)] = comp
            self.banco.inserir_similar(comp, a, estado=2)
            self.banco.inserir_similar(comp, b, estado=2)
        self.banco.commit()
        return self.merges


# ============================================================
# 6. TIPOS EMERGENTES
# ============================================================

class TiposEmergentes:
    def __init__(self, banco: Banco, n_tipos=20):
        self.banco = banco
        self.n_tipos = n_tipos
        self.tipos = {}

    def descobrir(self, tokens):
        contextos = defaultdict(Counter)
        for i, tok in enumerate(tokens):
            if i > 0: contextos[tok][tokens[i-1]] += 1
            if i < len(tokens)-1: contextos[tok][tokens[i+1]] += 1

        for tok, ctx in contextos.items():
            top = tuple(t for t, _ in ctx.most_common(3))
            self.tipos[tok] = "tipo_" + str(zlib.crc32(repr(top).encode("utf-8")) % self.n_tipos)

        for tok in tokens:
            self.tipos.setdefault(tok, "desconhecido")
        return self.tipos

    def tipo_de(self, tok):
        return self.tipos.get(tok, "desconhecido")


# ============================================================
# 7. RESTRIÇÕES POR TIPO
# ============================================================

class RestricoesTipo:
    def __init__(self, tipos: TiposEmergentes, seletividade_min=0.5):
        self.tipos = tipos
        self.seletividade_min = seletividade_min
        self.objetos_por = defaultdict(Counter)
        self.seletividade = {}

    def aprender(self, tokens):
        for i, tok in enumerate(tokens):
            if i < len(tokens)-1:
                tipo = self.tipos.tipo_de(tokens[i+1])
                self.objetos_por[tok][tipo] += 1

        for tok, c in self.objetos_por.items():
            total = sum(c.values())
            if total < 3:
                self.seletividade[tok] = 1.0
                continue
            ent = 0.0
            for freq in c.values():
                p = freq/total
                ent -= p*math.log2(p)
            max_ent = math.log2(max(len(c), 2))
            self.seletividade[tok] = ent/max_ent if max_ent > 0 else 1.0
        return self.seletividade

    def filtrar(self, tok_atual, dist):
        if self.seletividade.get(tok_atual, 1.0) >= self.seletividade_min:
            return dist
        permitidos = set(self.objetos_por.get(tok_atual, {}).keys())
        if not permitidos:
            return dist
        filtrado = {c: p for c, p in dist.items()
                    if self.tipos.tipo_de(c) in permitidos}
        return filtrado if filtrado else dist


# Marcadores de formato do corpus de chat: papéis somem, fim de conversa vira <EOS>
MARCADORES = {"<|user|>": None, "<|assistant|>": None, "<|endoftext|>": "<EOS>"}

def normalizar(tokens):
    out = []
    for t in tokens:
        if t in MARCADORES:
            if MARCADORES[t]: out.append(MARCADORES[t])
        else:
            out.append(t)
    return out


# ============================================================
# 7b. COERÊNCIA GLOBAL: P(tipo_próximo | tipo_atual)
# ============================================================

class TransicaoTipos:
    """Aprende quais tipos costumam seguir cada tipo e reponderia a distribuição."""
    def __init__(self, tipos: TiposEmergentes, lam=0.5):
        self.tipos = tipos
        self.lam = lam
        self.cont = Counter()
        self.tot = Counter()
        self.n_tipos = 1
        self.por_tipo = defaultdict(Counter)
        self.uni = Counter()

    def aprender(self, tokens):
        for a, b in zip(tokens, tokens[1:]):
            ta, tb = self.tipos.tipo_de(a), self.tipos.tipo_de(b)
            self.cont[(ta, tb)] += 1
            self.tot[ta] += 1
        for t in tokens:
            self.por_tipo[self.tipos.tipo_de(t)][t] += 1
            self.uni[t] += 1
        self.n_tipos = max(1, len(set(self.tipos.tipos.values())))

    def fallback_tipo(self, tok_prev, K=20):
        """Sem contexto de palavras: sorteia um tipo por P(tipo|tipo_anterior),
        depois distribui sobre as K palavras mais frequentes desse tipo."""
        tp = self.tipos.tipo_de(tok_prev)
        pt = {tc: (self.cont[(tp, tc)] + 1) / (self.tot[tp] + self.n_tipos)
              for tc in self.por_tipo}
        s_t = sum(pt.values())
        dist = {}
        for tc, p_t in pt.items():
            cont_t = self.por_tipo[tc].most_common(K)
            tot_t = sum(c for _, c in cont_t) or 1
            for w, c in cont_t:
                dist[w] = dist.get(w, 0.0) + (p_t / s_t) * (c / tot_t)
        return dist

    def fallback_unigrama(self, K=50):
        top = self.uni.most_common(K)
        tot = sum(c for _, c in top) or 1
        return {w: c / tot for w, c in top}

    def aplicar(self, tok_prev, dist):
        tp = self.tipos.tipo_de(tok_prev)
        pesos = {}
        for c, p in dist.items():
            tc = self.tipos.tipo_de(c)
            pr = (self.cont[(tp, tc)] + 1) / (self.tot[tp] + self.n_tipos)
            pesos[c] = p * (pr ** self.lam)
        s = sum(pesos.values())
        return {c: v/s for c, v in pesos.items()} if s > 0 else dist


# ============================================================
# 8. GERADOR TOKEN-A-TOKEN
# ============================================================

class Gerador:
    def __init__(self, grafo: Grafo, expansor: ExpansorSimilaridade,
                 restricoes: RestricoesTipo, transicao=None):
        self.grafo = grafo
        self.expansor = expansor
        self.restricoes = restricoes
        self.transicao = transicao
        self.classificador = None
        self.modo_filtro = False
        self.eps_filtro = 0.2
        self.fallback = "tipo+unigrama"  # "nenhum" | "unigrama" | "tipo+unigrama"

    def amostrar(self, dist, temperatura=0.8, top_k=10, top_p=0.9,
                 penal=0.0, recentes=None):
        if not dist: return None
        dist = dict(dist)

        if penal > 0 and recentes:
            for t in set(recentes[-10:]):
                if t in dist: dist[t] /= (1.0 + penal)

        if temperatura != 1.0:
            logits = {t: math.log(max(p,1e-9))/temperatura for t, p in dist.items()}
            m = max(logits.values())
            dist = {t: math.exp(l-m) for t, l in logits.items()}
            tot = sum(dist.values())
            dist = {t: p/tot for t, p in dist.items()}

        if top_k > 0 and len(dist) > top_k:
            dist = dict(sorted(dist.items(), key=lambda x: -x[1])[:top_k])
            tot = sum(dist.values())
            dist = {t: p/tot for t, p in dist.items()}

        if top_p < 1.0:
            ordem = sorted(dist.items(), key=lambda x: -x[1])
            acum, nucleo = 0.0, {}
            for t, p in ordem:
                nucleo[t] = p
                acum += p
                if acum >= top_p: break
            tot = sum(nucleo.values())
            dist = {t: p/tot for t, p in nucleo.items()}

        r, acum = random.random(), 0.0
        for t, p in dist.items():
            acum += p
            if r <= acum: return t
        return list(dist.keys())[-1]

    def gerar(self, prompt, max_tokens=50, temperatura=0.8, top_k=10,
              top_p=0.9, penal=0.3, parada=("<EOS>",)):
        tokens = prompt.split()
        gerados = []
        clf = self.classificador
        est = clf.estado() if clf is not None else None
        if est is not None:
            for t in tokens: clf.add(est, t)
        for _ in range(max_tokens):
            ctx = tokens[-self.grafo.ordem:]
            dist, _ = self.grafo.distribuicao(ctx)
            if not dist and len(ctx) >= 1:
                dist, _ = self.grafo.distribuicao(ctx[-1:])
            if not dist and self.transicao is not None and self.fallback != "nenhum":
                if self.fallback == "tipo+unigrama" and tokens:
                    dist = self.transicao.fallback_tipo(tokens[-1])
                if not dist:
                    dist = self.transicao.fallback_unigrama()
                if not dist: break
                prox = self.amostrar(dist, temperatura, top_k, top_p, penal, tokens)
                if prox is None or prox in parada or prox.startswith("<|"): break
                tokens.append(prox); gerados.append(prox)
                if est is not None: clf.add(est, prox); clf.registrar_uso(est, prox)
                continue
            if not dist: break

            dist = self.expansor.expandir(dist)
            if tokens:
                dist = self.restricoes.filtrar(tokens[-1], dist)
            if self.transicao is not None and tokens and dist:
                dist = self.transicao.aplicar(tokens[-1], dist)

            if est is not None and tokens:
                dist = clf.ajustar_filtro(dist, est, eps=self.eps_filtro) if self.modo_filtro \
                    else clf.ajustar_estado(dist, est)
            prox = self.amostrar(dist, temperatura, top_k, top_p, penal, tokens)
            if prox is None or prox in parada or prox.startswith("<|"): break
            tokens.append(prox)
            gerados.append(prox)
            if est is not None: clf.add(est, prox); clf.registrar_uso(est, prox)
        return " ".join(tokens), gerados


# ============================================================
# 9. VALIDADOR
# ============================================================

class Validador:
    def __init__(self, banco: Banco, grafo: Grafo):
        self.banco = banco
        self.grafo = grafo

    def validar(self, s, r, o):
        # 1. Existe?
        cur = self.banco.conn.execute(
            "SELECT 1 FROM fatos WHERE sujeito=? AND relacao=? AND objeto=?",
            (s, r, o))
        if cur.fetchone():
            return True, "fato_existente", 1.0

        # 2. Dedução transitiva (é_um)
        if r == "é_um":
            cur = self.banco.conn.execute(
                "SELECT objeto FROM fatos WHERE sujeito=? AND relacao='é_um'", (s,))
            for (inter,) in cur.fetchall():
                cur2 = self.banco.conn.execute(
                    "SELECT 1 FROM fatos WHERE sujeito=? AND relacao='é_um' AND objeto=?",
                    (inter, o))
                if cur2.fetchone():
                    return True, f"deducao_via_{inter}", 0.95

        # 3. Dedução via similaridade
        for sim, _ in self.banco.similares_de(s):
            cur = self.banco.conn.execute(
                "SELECT 1 FROM fatos WHERE sujeito=? AND relacao=? AND objeto=?",
                (sim, r, o))
            if cur.fetchone():
                return True, f"deducao_via_similar_{sim}", 0.8

        # 4. Evidência no corpus
        ctx = f"{s} {r}".replace("_", " ")
        dist = self.banco.distribuicao(ctx)
        if o in dist and sum(dist.values()) >= 3:
            conf = dist[o]/sum(dist.values())
            if conf > 0.1:
                return True, "corpus", conf

        return False, "sem_evidencia", 0.0


# ============================================================
# 10. MOTOR KML v2.1
# ============================================================

class KMLv21:
    def __init__(self, caminho_db="estado/kml_v21.db", ordem=3):
        self.banco = Banco(caminho_db)
        self.grafo = Grafo(self.banco, ordem=ordem)
        self.expansor = ExpansorSimilaridade(self.banco)
        self.tipos = TiposEmergentes(self.banco)
        self.restricoes = RestricoesTipo(self.tipos)
        self.transicao = TransicaoTipos(self.tipos)
        self.gerador = Gerador(self.grafo, self.expansor, self.restricoes, self.transicao)
        if self.banco.conn.execute("SELECT COUNT(*) FROM tipos_tok").fetchone()[0]:
            self.carregar_modelo()
        self.validador = Validador(self.banco, self.grafo)

    def carregar_fatos(self, caminho="dados/fatos.txt"):
        if not os.path.exists(caminho): return 0
        n = 0
        with open(caminho, encoding="utf-8") as f:
            for linha in f:
                linha = linha.strip()
                if not linha or linha.startswith("#"): continue
                p = [x.strip() for x in linha.split("|")]
                if len(p) != 3: continue
                s, r, o = p
                self.banco.inserir_fato(s, r, o)
                if r in ("similar_a", "sinonimo_de"):  # é_um é hiperonímia, não similaridade
                    self.banco.inserir_similar(s, o, estado=1)
                n += 1
        self.banco.commit()
        return n

    def treinar(self, corpus_texto):
        tokens = normalizar(corpus_texto.split())
        # Unidades compostas primeiro
        uc = UnidadesCompostas(self.banco)
        merges = uc.descobrir(tokens)
        # Tipos e restrições
        self.tipos.descobrir(tokens)
        self.restricoes.aprender(tokens)
        self.transicao.aprender(tokens)
        # Grafo
        self.grafo.treinar(tokens)
        self.banco.recalcular_totais()
        self.salvar_modelo()
        return len(tokens), merges

    def gerar(self, prompt, **kw):
        return self.gerador.gerar(prompt, **kw)

    def validar(self, s, r, o):
        return self.validador.validar(s, r, o)

    # --- filtro de saída: triplas extraídas do texto, checadas contra os fatos ---
    DETERM = {"o","a","os","as","um","uma","uns","umas","do","da","dos","das","no","na","de",
              "não","tipo","tipos","espécie","forma","jeito","coisa","sorte","bem","muito"}

    def extrair_triplas(self, texto):
        rels = {r for (r,) in self.banco.conn.execute(
            "SELECT DISTINCT relacao FROM fatos WHERE relacao NOT LIKE '%_inv'")}
        toks = [t.strip(".,;:!?*\"'()—-").lower() for t in texto.split()]
        out = []
        for i, t in enumerate(toks):
            if t == "é" and i+1 < len(toks) and toks[i+1] in ("um", "uma"):
                rel, i_obj = "é_um", i+2
                if i > 0 and toks[i-1] == "não":
                    rel = "não_é_um"
            elif t in rels:
                rel, i_obj = t, i+1
            else:
                continue
            s = next((toks[j] for j in range(i-1, max(-1, i-4), -1)
                      if toks[j] and toks[j] not in self.DETERM), None)
            o = next((toks[j] for j in range(i_obj, min(len(toks), i_obj+3))
                      if toks[j] and toks[j] not in self.DETERM), None)
            if s and o and s != o:
                out.append((s, rel, o))
        return out

    def checar_triplas(self, texto):
        """Retorna (validadas, contradicoes). Contradição = fato inverso conhecido."""
        val = contra = 0
        for s, r, o in self.extrair_triplas(texto):
            if r == "não_é_um":
                continue  # negativa não conta como validada
            ok, _, _ = self.validar(s, r, o)
            if ok:
                val += 1
                continue
            inverso = self.banco.conn.execute(
                "SELECT 1 FROM fatos WHERE sujeito=? AND relacao=? AND objeto=?",
                (o, r, s)).fetchone()
            negado = self.banco.conn.execute(
                "SELECT 1 FROM fatos WHERE sujeito=? AND relacao='não_é_um' AND objeto=?",
                (s, o)).fetchone() if r == "é_um" else None
            if inverso or negado:
                contra += 1
        return val, contra

    def gerar_filtrado(self, prompt, n=6, **kw):
        """Gera n amostras e escolhe a com menos contradições e mais triplas validadas."""
        cands = [self.gerar(prompt, **kw)[0] for _ in range(n)]
        melhor = min(range(n), key=lambda i: (self.checar_triplas(cands[i])[1],
                                               -self.checar_triplas(cands[i])[0], i))
        return cands[melhor]

    def salvar_modelo(self):
        """Persiste a camada de tipos, transição, restrições e vocabulário."""
        c = self.banco.conn
        c.execute("DELETE FROM vocab"); c.execute("DELETE FROM tipos_tok")
        c.execute("DELETE FROM transicao"); c.execute("DELETE FROM restricoes")
        c.execute("DELETE FROM seletividade")
        c.executemany("INSERT INTO vocab VALUES (?,?)", self.transicao.uni.items())
        c.executemany("INSERT INTO tipos_tok VALUES (?,?)", self.tipos.tipos.items())
        c.executemany("INSERT INTO transicao VALUES (?,?,?)",
                      [(a, b, n) for (a, b), n in self.transicao.cont.items()])
        c.executemany("INSERT INTO restricoes VALUES (?,?,?)",
                      [(t, ti, n) for t, cnt in self.restricoes.objetos_por.items()
                       for ti, n in cnt.items()])
        c.executemany("INSERT INTO seletividade VALUES (?,?)",
                      self.restricoes.seletividade.items())
        c.commit()

    def carregar_modelo(self):
        c = self.banco.conn
        self.tipos.tipos = dict(c.execute("SELECT token, tipo FROM tipos_tok").fetchall())
        uni = dict(c.execute("SELECT token, freq FROM vocab").fetchall())
        self.transicao.uni.update(uni)
        for a, b, n in c.execute("SELECT tipo_a, tipo_b, contagem FROM transicao"):
            self.transicao.cont[(a, b)] = n
            self.transicao.tot[a] += n
        for t, f in uni.items():
            self.transicao.por_tipo[self.tipos.tipo_de(t)][t] = f
        self.transicao.n_tipos = max(1, len(set(self.tipos.tipos.values())))
        for t, ti, n in c.execute("SELECT token, tipo, contagem FROM restricoes"):
            self.restricoes.objetos_por[t][ti] = n
        self.restricoes.seletividade = dict(
            c.execute("SELECT token, sel FROM seletividade").fetchall())
        return len(self.tipos.tipos)

    def fechar(self):
        self.banco.commit()
        self.banco.fechar()


# ============================================================
# 11. DEMO
# ============================================================

if __name__ == "__main__":
    os.makedirs("dados", exist_ok=True)
    os.makedirs("estado", exist_ok=True)

    with open("dados/fatos.txt", "w", encoding="utf-8") as f:
        f.write("""gato | é_um | felino
felino | é_um | mamífero
gato | similar_a | gatinho
gato | come | rato
cachorro | é_um | canino
cachorro | come | ração
cachorro | similar_a | cão
""")

    frases = [
        "o gato come o rato no quintal",
        "o gato dorme no sofá da sala",
        "o gato bebe leite da tigela",
        "o gato bebe água fresca",
        "um gato preto cruzou o caminho",
        "o cachorro come a ração no prato",
        "o cachorro bebe água do pote",
        "o cachorro late para o carteiro",
        "o cachorro corre no parque",
        "um cachorro pequeno brinca no jardim",
        "o felino caça o rato à noite",
        "o felino bebe leite",
        "o felino dorme durante o dia",
        "o canino late alto na rua",
        "o gato e o cachorro são animais",
        "o rato corre do gato",
        "a ração está no prato do cachorro",
        "o leite está na tigela do gato",
        "o homem bebe café",
        "o homem come pão",
        "o pássaro bebe água",
        "o pássaro come semente",
    ]
    corpus = " ".join(f + " <EOS>" for f in frases)

    print("=== KML v2.1 ===")
    kml = KMLv21(ordem=3)
    n_f = kml.carregar_fatos()
    n_t, merges = kml.treinar(corpus)
    print(f"Fatos: {n_f} | Tokens: {n_t} | Merges: {len(merges)}")
    print(f"Stats: {kml.banco.stats()}")

    print("\n=== Seletividade ===")
    for v in ["come", "bebe", "late", "dorme", "corre"]:
        if v in kml.restricoes.seletividade:
            s = kml.restricoes.seletividade[v]
            tag = "SELETIVO" if s < 0.5 else "permissivo"
            print(f"  {v:8s} sel={s:.2f} ({tag})")

    print("\n=== Geração ===")
    for p in ["o gato", "o cachorro", "o felino", "o pássaro"]:
        print(f"\n  Prompt: '{p}'")
        for i in range(3):
            txt, _ = kml.gerar(p, max_tokens=12, temperatura=0.8, top_k=8)
            print(f"    [{i+1}] {txt}")

    print("\n=== Teste crítico: 'o gato come' ===")
    dist, _ = kml.grafo.distribuicao(["o", "gato", "come"])
    if dist:
        dist = kml.expansor.expandir(dist)
        filt = kml.restricoes.filtrar("come", dist)
        print(f"  Sem restrição: {[t for t,_ in sorted(dist.items(), key=lambda x:-x[1])[:8]]}")
        print(f"  Com restrição: {[t for t,_ in sorted(filt.items(), key=lambda x:-x[1])[:8]]}")
        print(f"  'cachorro' sem: {'cachorro' in dist} | com: {'cachorro' in filt}")

    print("\n=== Validador ===")
    for s, r, o in [("gato","é_um","felino"), ("gato","é_um","mamífero"),
                    ("felino","come","rato"), ("gato","é_um","canino")]:
        v, m, c = kml.validar(s, r, o)
        print(f"  {'✓' if v else '✗'} {s} {r} {o} → {m} ({c:.2f})")

    print("\n=== Diversidade ===")
    outs = set()
    for _ in range(10):
        t, _ = kml.gerar("o gato", max_tokens=8, temperatura=1.0, top_k=10)
        outs.add(t)
    print(f"  {len(outs)}/10 únicos")

    kml.fechar()
    print("\n✓ Salvo em estado/kml_v21.db")