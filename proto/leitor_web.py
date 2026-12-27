"""Leitor de web em fluxo, com orçamento fixo de caracteres.

- Lê o mC4 pt (allenai/c4, config "pt", derivado do Common Crawl) em streaming, um documento por vez.
  Nada é carregado inteiro na memória: a RAM usada é o buffer de embaralhamento + o conjunto de hashes.
- Orçamento fixo por execução (ORCAMENTO_CHARS, padrão 130 milhões). O leitor para ao atingi-lo.
- Filtros: tamanho mínimo, proporção de letras, deduplicação exata por hash.
- Grava texto (um documento por linha, quebras de linha trocadas por espaço) e proveniência
  (URL, data, número de caracteres, hash) em arquivos separados.

Uso no CI:
  ORCAMENTO_CHARS=130000000 SAIDA=dados_web python3 -I proto/leitor_web.py
"""
import hashlib, itertools, json, os, sys, time

ORCAMENTO_CHARS = int(os.environ.get("ORCAMENTO_CHARS", "130000000"))
SAIDA = os.environ.get("SAIDA", "dados_web")
SEMENTE = int(os.environ.get("SEMENTE", "0"))
BUFFER = int(os.environ.get("BUFFER", "2000"))       # documentos no buffer de embaralhamento
MIN_CHARS = 200
MIN_FRACAO_LETRAS = 0.7


def hash_doc(texto):
    return hashlib.blake2b(texto.encode("utf-8"), digest_size=16).digest()


def aceita(texto):
    if len(texto) < MIN_CHARS:
        return False, "curto"
    letras = sum(c.isalpha() or c.isspace() for c in texto)
    if letras / len(texto) < MIN_FRACAO_LETRAS:
        return False, "pouca_letra"
    return True, ""


def le_fluxo(docs, orcamento, saida_dir, limite_docs=None):
    """docs: iterável de dicts com 'text', 'url', 'timestamp'. Para ao atingir o orçamento de caracteres."""
    os.makedirs(saida_dir, exist_ok=True)
    vistos = set()
    stats = {"lidos": 0, "aceitos": 0, "rejeitados": {}, "duplicados": 0, "chars": 0}
    with open(os.path.join(saida_dir, "treino_web.txt"), "w", encoding="utf-8") as f_txt, \
         open(os.path.join(saida_dir, "proveniencia.jsonl"), "w", encoding="utf-8") as f_prov:
        for doc in docs:
            if stats["chars"] >= orcamento:
                break
            if limite_docs is not None and stats["lidos"] >= limite_docs:
                break
            stats["lidos"] += 1
            texto = (doc.get("text") or "").strip()
            ok, motivo = aceita(texto)
            if not ok:
                stats["rejeitados"][motivo] = stats["rejeitados"].get(motivo, 0) + 1
                continue
            h = hash_doc(texto)
            if h in vistos:
                stats["duplicados"] += 1
                continue
            vistos.add(h)
            limpo = " ".join(texto.split())
            n = len(limpo)
            if stats["chars"] + n > orcamento:
                # último documento: corta no limite exato do orçamento
                limpo = limpo[: orcamento - stats["chars"]]
                n = len(limpo)
            f_txt.write(limpo + "\n")
            f_prov.write(json.dumps({"url": doc.get("url"), "timestamp": str(doc.get("timestamp")),
                                     "chars": n, "hash": h.hex()}, ensure_ascii=False) + "\n")
            stats["aceitos"] += 1
            stats["chars"] += n
    stats["rejeitados"] = dict(stats["rejeitados"])
    with open(os.path.join(saida_dir, "resumo.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=1)
    return stats


def fluxo_mc4_pt():
    from datasets import load_dataset  # importado aqui: os testes locais não precisam dele
    ds = load_dataset("allenai/c4", "pt", split="train", streaming=True, trust_remote_code=True)
    return ds.shuffle(seed=SEMENTE, buffer_size=BUFFER)


if __name__ == "__main__":
    t0 = time.time()
    stats = le_fluxo(fluxo_mc4_pt(), ORCAMENTO_CHARS, SAIDA)
    print(json.dumps(stats, ensure_ascii=False, indent=1), flush=True)
    print(f"tempo: {time.time() - t0:.0f}s", flush=True)
