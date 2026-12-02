"""Gera textos conversacionais em português com o Gemini (professor), para dados limpos.
Cada chamada pede K textos de estilos e temas sorteados. Depois: remove duplicatas exatas e
frases que se repetem entre os textos gerados (o padrão que a gente viu nos dados antigos).
Saídas: <pasta>/treino_gemini.txt (um texto por linha) e <pasta>/metadados.json (tema, estilo, contagens).
Uso: python3 gera_dados.py <pasta_saida> <chamadas> <textos_por_chamada>
Chave: GEMINI_API_KEY (segredo). Pausa entre chamadas (limite do plano gratuito)."""
import collections, json, os, random, re, sys, time, urllib.error, urllib.request

PASTA, CHAMADAS, K = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
CHAVE = os.environ.get("GEMINI_API_KEY", "")
MODELO = os.environ.get("MODELO", "gemini-3.5-flash-lite")
PAUSA = float(os.environ.get("PAUSA", "4"))
SEMENTE = int(os.environ.get("SEMENTE", "0"))
if not CHAVE:
    sys.exit("GEMINI_API_KEY não definida")
URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODELO}:generateContent"

TEMAS = ["compras no mercado", "um dia chuvoso", "pedir conselho sobre trabalho", "receita de bolo", "viagem de ônibus",
         "uma dúvida de matemática", "um pet que se perdeu", "marcar um encontro", "reclamar de um serviço",
         "história de um avô", "trânsito de São Paulo", "uma prova difícil", "futebol no domingo", "primeiro emprego",
         "mudança de cidade", "uma festa de aniversário", "explicar uma palavra", "um sonho estranho", "sono e cansaço",
         "conversa sobre filmes", "planejar uma horinha de estudo", "uma goteira em casa", "dúvida sobre um remédio comum",
         "um recado no grupo da família", "receber uma notícia boa", "conto de terror curto", "ajuda com um trabalho escolar"]
ESTILOS = ["diálogo entre duas pessoas, com travessão", "mensagens curtas de WhatsApp", "relato pessoal em primeira pessoa",
           "pergunta e resposta objetivas", "história curta em terceira pessoa", "explicação simples de um professor",
           "conversa informal entre amigos com gírias leves", "bilhete ou recado escrito"]


def pede(temas, estilos):
    instrucao = (
        f"Escreva {K} textos em português do Brasil. Para cada texto, use um tema e um estilo da lista abaixo "
        f"(texto i usa temas[i] e estilos[i]).\n"
        f"temas: {json.dumps(temas, ensure_ascii=False)}\nestilos: {json.dumps(estilos, ensure_ascii=False)}\n"
        "Regras: 40 a 120 palavras por texto; linguagem natural e específica do tema; nada de frases genéricas "
        "como 'é importante' ou 'vale a pena lembrar'; cada texto com conteúdo próprio, sem repetir frases entre os textos. "
        "Responda somente JSON no formato {\"textos\": [\"...\", ...]} com exatamente " + str(K) + " textos."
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
    temas = rnd.sample(TEMAS, K)
    estilos = [rnd.choice(ESTILOS) for _ in range(K)]
    textos = pede(temas, estilos)
    for i, t in enumerate(textos[:K]):
        brutos.append({"texto": " ".join(str(t).split()), "tema": temas[i] if i < len(temas) else "", "estilo": estilos[i] if i < len(estilos) else ""})
    print(f"chamada {c + 1}/{CHAMADAS}: {len(textos)} textos", flush=True)
    time.sleep(PAUSA)

vistos, unicos = set(), []
for b in brutos:
    if b["texto"] and b["texto"] not in vistos:
        vistos.add(b["texto"]); unicos.append(b)
def frases(t):
    return {s.strip() for s in re.split(r"(?<=[.!?])\s+", t) if len(s.strip()) > 25}
cont = collections.Counter(f for b in unicos for f in frases(b["texto"]))
repetidas = {f for f, k in cont.items() if k >= 3}
final = [b for b in unicos if not (frases(b["texto"]) & repetidas)]

os.makedirs(PASTA, exist_ok=True)
with open(os.path.join(PASTA, "treino_gemini.txt"), "w", encoding="utf-8") as f:
    for b in final:
        f.write(b["texto"] + "\n")
meta = {"gerados": len(brutos), "sem_duplicatas_exatas": len(unicos), "sem_frases_repetidas": len(final),
        "frases_repetidas_removidas_do_conjunto": len(repetidas), "modelo": MODELO}
json.dump(meta, open(os.path.join(PASTA, "metadados.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
with open(os.path.join(PASTA, "itens_gemini.jsonl"), "w", encoding="utf-8") as f:
    for i, b in enumerate(final):
        f.write(json.dumps({"id": f"g{i}", "modo": b["estilo"][:40] or "sem-estilo", "texto": b["texto"]}, ensure_ascii=False) + "\n")
print(json.dumps(meta, ensure_ascii=False, indent=1), flush=True)
