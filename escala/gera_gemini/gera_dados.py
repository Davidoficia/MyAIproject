"""Gera textos conversacionais em português com o Gemini (professor), para dados limpos.
Cada tema sai em duas versões: uma formal e uma informal (K deve ser par).
Regras: nada de conselho de medicamento ou dosagem; metade dos textos com diálogo de verdade;
informais podem ter gíria e pequeno deslize de digitação.
Depois: remove duplicatas exatas, frases repetidas entre os textos e qualquer texto com conteúdo de medicamento.
Saídas: treino_gemini.txt, metadados.json, itens_gemini.jsonl (para o juiz).
Uso: python3 gera_dados.py <pasta_saida> <chamadas> <textos_por_chamada>
Chave: GEMINI_API_KEY (segredo). Pausa entre chamadas (limite do plano gratuito)."""
import collections, json, os, random, re, sys, time, urllib.error, urllib.request

PASTA, CHAMADAS, K = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
if K % 2:
    sys.exit("K precisa ser par (uma versão formal e uma informal por tema)")
CHAVE = os.environ.get("GEMINI_API_KEY", "")
MODELO = os.environ.get("MODELO", "gemini-3.5-flash-lite")
PAUSA = float(os.environ.get("PAUSA", "4"))
SEMENTE = int(os.environ.get("SEMENTE", "0"))
if not CHAVE:
    sys.exit("GEMINI_API_KEY não definida")
URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODELO}:generateContent"

TEMAS = ["compras no mercado", "um dia chuvoso", "pedir conselho sobre trabalho", "receita de bolo", "viagem de ônibus",
         "uma dúvida de matemática", "um pet que se perdeu", "marcar um encontro", "reclamar de um serviço",
         "história de um avô", "trânsito da cidade", "uma prova difícil", "futebol no domingo", "primeiro emprego",
         "mudança de cidade", "uma festa de aniversário", "explicar uma palavra", "um sonho estranho", "sono e cansaço",
         "conversa sobre filmes", "planejar um estudo", "uma goteira em casa", "um recado no grupo da família",
         "receber uma notícia boa", "conto de terror curto", "ajuda com um trabalho escolar", "fila do banco",
         "aula de inglês", "pneu furado no caminho", "treino na academia", "compra online que atrasou", "pedido de desculpas",
         "combinar uma carona", "conta de luz muito alta", "cachorro latindo no vizinho", "ida ao cabeleireiro",
         "um jogo de videogame", "música antiga no rádio", "obra no apartamento de cima", "reunião de condomínio",
         "briga de irmãos", "esquecer a senha", "começar a fazer uma dieta de verdade", "chuva que alagou a rua",
         "encontro com um ex", "vaga de estacionamento", "churrasco de sábado", "notícia de um vizinho novo"]
DIALOGO = "diálogo com pelo menos duas falas trocadas (travessão), às vezes com interrupção ou resposta curta"

PROIBIDOS = re.compile(r"dipirona|rem[eé]dio|medicamento|antit[eé]rmico|anti-?inflamat|comprimido|xarope|dosagem|"
                       r"\bmg\b|\bml\b|miligrama|"
                       r"dieta|plano alimentar|balan[çc]a|emagrec|calorias|cardápio restrito|jejum", re.I)


def pede(temas, estilos):
    linhas = "\n".join(f"texto {i + 1}: tema = {t}; registro = {e}" for i, (t, e) in enumerate(zip(temas, estilos)))
    instrucao = (
        f"Escreva {K} textos em português do Brasil, na ordem abaixo.\n{linhas}\n\n"
        "Regras:\n"
        "- 40 a 120 palavras por texto, com conteúdo específico e concreto do tema.\n"
        "- Textos com registro formal: escrita cuidada, sem gíria, sem erro.\n"
        "- Textos com registro informal: tom de conversa, gíria leve, frases curtas e, às vezes, um pequeno erro de digitação.\n"
        f"- Pelo menos metade dos textos deve ser {DIALOGO}.\n"
        "- Nada de conselho sobre remédio, dosagem ou tratamento médico.\n"
        "- Nada de frases genéricas como 'é importante' ou 'vale a pena lembrar'.\n"
        "- Cada texto com conteúdo próprio, sem repetir frases entre os textos.\n"
        f"Responda somente JSON no formato {{\"textos\": [\"...\", ...]}} com exatamente {K} textos, na mesma ordem."
    )
    corpo = json.dumps({"contents": [{"parts": [{"text": instrucao}]}],
                        "generationConfig": {"temperature": 1.0, "responseMimeType": "application/json"}}).encode()
    for tent in range(6):
        req = urllib.request.Request(URL, data=corpo, headers={"x-goog-api-key": CHAVE, "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                resp = json.loads(r.read().decode())
            return json.loads(resp["candidates"][0]["content"]["parts"][0]["text"])["textos"]
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 503):
                time.sleep(2 ** tent * 5); continue
            raise SystemExit(f"erro HTTP {e.code}: {e.read()[:200]!r}")
        except (KeyError, ValueError):
            time.sleep(3); continue
    return []


rnd = random.Random(SEMENTE)
brutos = []
for c in range(CHAMADAS):
    base = rnd.sample(TEMAS, K // 2)
    temas, estilos = [], []
    for t in base:
        temas += [t, t]
        estilos += ["formal, escrita cuidada", "informal, tom de conversa com gíria leve"]
    textos = pede(temas, estilos)
    for i, t in enumerate(textos[:K]):
        brutos.append({"texto": " ".join(str(t).split()), "tema": temas[i], "estilo": estilos[i].split(",")[0]})
    print(f"chamada {c + 1}/{CHAMADAS}: {len(textos)} textos", flush=True)
    time.sleep(PAUSA)

vistos, unicos = set(), []
for b in brutos:
    if b["texto"] and b["texto"] not in vistos:
        vistos.add(b["texto"]); unicos.append(b)
sem_remedio = [b for b in unicos if not PROIBIDOS.search(b["texto"])]
removidos_remedio = len(unicos) - len(sem_remedio)


def frases(t):
    return {s.strip() for s in re.split(r"(?<=[.!?])\s+", t) if len(s.strip()) > 25}


cont = collections.Counter(f for b in sem_remedio for f in frases(b["texto"]))
repetidas = {f for f, k in cont.items() if k >= 3}
final = [b for b in sem_remedio if not (frases(b["texto"]) & repetidas)]
dialogo = sum(1 for b in final if b["texto"].count("—") + b["texto"].count("–") + b["texto"].count(" - ") >= 2)

os.makedirs(PASTA, exist_ok=True)
with open(os.path.join(PASTA, "treino_gemini.txt"), "w", encoding="utf-8") as f:
    for b in final:
        f.write(b["texto"] + "\n")
with open(os.path.join(PASTA, "itens_gemini.jsonl"), "w", encoding="utf-8") as f:
    for i, b in enumerate(final):
        f.write(json.dumps({"id": f"g{i}", "modo": b["estilo"], "texto": b["texto"]}, ensure_ascii=False) + "\n")
meta = {"gerados": len(brutos), "sem_duplicatas_exatas": len(unicos), "removidos_por_remedio": removidos_remedio,
        "sem_frases_repetidas": len(final), "com_dialogo": dialogo, "modelo": MODELO,
        "por_registro": dict(collections.Counter(b["estilo"] for b in final))}
json.dump(meta, open(os.path.join(PASTA, "metadados.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(meta, ensure_ascii=False, indent=1), flush=True)
