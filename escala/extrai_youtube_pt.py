"""Extrai transcrições em português com licença CC-BY do PleIAs/YouTube-Commons (streaming).
Saídas:
  <pasta>/stats.json        contagens (idiomas, licenças) e quantos documentos PT CC-BY entraram
  <pasta>/texto_pt.txt      uma transcrição por linha (quebras de linha viram espaço)
  <pasta>/creditos.csv      video_id, canal, título, link, licença (para o crédito CC-BY)
Uso: N=250000 MAX_PALAVRAS=5000000 python3 extrai_youtube_pt.py <pasta_saida>
Descobre o esquema e imprime antes de filtrar (os campos não são chutados)."""
import collections
import csv
import json
import os
import sys

from datasets import load_dataset

pasta = sys.argv[1]
os.makedirs(pasta, exist_ok=True)
N = int(os.environ.get("N", "250000"))
MAX_PAL = int(os.environ.get("MAX_PALAVRAS", "5000000"))

from huggingface_hub import list_repo_files

arquivos = list_repo_files("PleIAs/YouTube-Commons", repo_type="dataset")
print("ARQUIVOS (%d):" % len(arquivos), flush=True)
for f in arquivos[:80]:
    print("  ", f, flush=True)
dados = [f for f in arquivos if f.endswith((".parquet", ".jsonl", ".jsonl.gz", ".json"))]
if not dados:
    sys.exit("nenhum arquivo de dados suportado encontrado; veja a lista acima")
print("USANDO:", dados[:5], "...", flush=True)
ds = load_dataset("PleIAs/YouTube-Commons", data_files={"train": dados}, split="train", streaming=True)
print("filtro: pt + CC-BY (atribuição, sem NC/ND)", flush=True)

idioma_c, lic_c = collections.Counter(), collections.Counter()
entrou = 0
palavras = 0
primeiro = None

arq_txt = open(os.path.join(pasta, "texto_pt.txt"), "w", encoding="utf-8")
arq_cred = open(os.path.join(pasta, "creditos.csv"), "w", encoding="utf-8", newline="")
cred = csv.writer(arq_cred)
cred.writerow(["video_id", "canal", "titulo", "link", "licenca"])

lidos = 0
for i, row in enumerate(ds):
    if i >= N or palavras >= MAX_PAL:
        break
    lidos = i + 1
    if primeiro is None:
        primeiro = {k: (str(v)[:80] if not isinstance(v, (int, float)) else v) for k, v in row.items()}
        print("ESQUEMA:", json.dumps(primeiro, ensure_ascii=False, indent=1), flush=True)
    idioma = str(row.get("transcription_language") or row.get("original_language") or "").lower().strip()
    lic = str(row.get("license") or "").lower()
    idioma_c[idioma] += 1
    lic_c[lic] += 1
    # CC-BY (4.0 ou outra versão), sem NC nem ND: é o que permite reuso com crédito
    atribuicao = ("cc-by" in lic or "creative commons attribution" in lic)
    sem_restricao = not any(x in lic for x in ("-nc", "non-commercial", "noncommercial", "-nd", "no derivatives", "no-derivatives"))
    if not (idioma.startswith("pt") and atribuicao and sem_restricao):
        continue
    texto = " ".join(str(row.get("text") or "").split())
    if not texto:
        continue
    arq_txt.write(texto + "\n")
    cred.writerow([row.get("video_id", ""), row.get("channel", ""), row.get("title", ""),
                   row.get("video_link", ""), lic])
    entrou += 1
    palavras += len(texto.split())

arq_txt.close()
arq_cred.close()
res = {
    "lidos": lidos,
    "pt_cc_by_entrou": entrou,
    "palavras": palavras,
    "top_idiomas": idioma_c.most_common(15),
    "top_licencas": lic_c.most_common(15),
}
json.dump(res, open(os.path.join(pasta, "stats.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False, indent=1), flush=True)
