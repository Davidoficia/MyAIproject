"""Juiz: avalia continuações de texto com um modelo da Mistral (plano gratuito).
Manda vários itens por chamada (lote), para economizar requisições. Limite: 1 req/s.
A chave vem da variável de ambiente MISTRAL_API_KEY (segredo do GitHub, nunca no código).
Uso: python3 juiz_mistral.py <itens.jsonl> <saida_pasta>
Variáveis: MODELO (padrão mistral-small-latest), LOTE (padrão 7), PAUSA (padrão 1.2 s)."""
import collections
import json
import os
import sys
import time
import urllib.error
import urllib.request

ARQ, SAIDA = sys.argv[1], sys.argv[2]
CHAVE = os.environ.get("MISTRAL_API_KEY", "")
if not CHAVE:
    sys.exit("MISTRAL_API_KEY não definida (configure o segredo no GitHub)")
MODELO = os.environ.get("MODELO", "mistral-small-latest")
LOTE = int(os.environ.get("LOTE", "7"))
PAUSA = float(os.environ.get("PAUSA", "1.2"))
URL = "https://api.mistral.ai/v1/chat/completions"
PREFIXO = "a escola; em uma cidade chamada \"new york\", havia um garoto chamado \"pedro\", um garoto de 14 anos que estudava em uma escola de quimica."

itens = [json.loads(l) for l in open(ARQ, encoding="utf-8") if l.strip()]
os.makedirs(SAIDA, exist_ok=True)


def pede(lote):
    trechos = "\n".join(f"[{it['id']}] {it['texto']}" for it in lote)
    instrucao = (
        "Você é um avaliador de textos em português. Todos os trechos abaixo são continuações "
        "da mesma história, que começa assim: \"" + PREFIXO + "\"\n\n"
        "Para cada trecho, dê uma nota de 1 a 5 em três critérios: coerência (faz sentido e segue a história), "
        "gramática (frases bem formadas) e naturalidade (parece texto escrito por uma pessoa). "
        "Responda somente um JSON no formato {\"avaliacoes\": [{\"id\": \"...\", \"coerencia\": n, "
        "\"gramatica\": n, \"naturalidade\": n, \"motivo\": \"frase curta\"}]}, com um objeto por id.\n\n"
        + trechos
    )
    corpo = json.dumps({
        "model": MODELO,
        "messages": [{"role": "user", "content": instrucao}],
        "response_format": {"type": "json_object"},
        "temperature": 0.0,
    }).encode("utf-8")
    for tentativa in range(6):
        req = urllib.request.Request(URL, data=corpo, headers={
            "Authorization": f"Bearer {CHAVE}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                resp = json.loads(r.read().decode("utf-8"))
            texto = resp["choices"][0]["message"]["content"]
            return json.loads(texto)["avaliacoes"]
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503):
                espera = 2 ** tentativa + 2
                print(f"HTTP {e.code}, espera {espera}s", flush=True)
                time.sleep(espera)
                continue
            raise SystemExit(f"erro HTTP {e.code}: {e.read()[:200]!r}")
    raise SystemExit("muitas falhas seguidas, parando")


resultados = []
for i in range(0, len(itens), LOTE):
    lote = itens[i:i + LOTE]
    avals = pede(lote)
    resultados.extend(avals)
    print(f"lote {i // LOTE + 1}: {len(avals)} avaliações", flush=True)
    time.sleep(PAUSA)

with open(os.path.join(SAIDA, "juiz_resultados.jsonl"), "w", encoding="utf-8") as f:
    for r in resultados:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

modo_de = {it["id"]: it["modo"] for it in itens}
grupos = collections.defaultdict(list)
for r in resultados:
    m = modo_de.get(r.get("id"), "?")
    media = (float(r.get("coerencia", 0)) + float(r.get("gramatica", 0)) + float(r.get("naturalidade", 0))) / 3
    grupos[m].append(media)
linhas = ["Média (1 a 5) por tipo de texto:"]
for m, v in sorted(grupos.items()):
    linhas.append(f"  {m:>10}: {sum(v)/len(v):.2f} (n={len(v)})")
resumo = "\n".join(linhas)
open(os.path.join(SAIDA, "juiz_resumo.txt"), "w", encoding="utf-8").write(resumo + "\n")
print(resumo)
