#!/usr/bin/env python3
"""Converte treino.txt / teste.txt (formato do CI) em um .npz para base_auto.py.

Usa o mesmo tokenizador e vocabulário do treino_escala.py (palavras ou BPE),
então a base e o Nx ficam comparáveis.

Uso:
  DADOS=<pasta com treino.txt e teste.txt> PESOS_DIR=<pasta do itos.json> \
  python3 prep_auto.py tokens_auto.npz

Saída: ids (int32) e art (0 = treino, 1 = teste).
"""
import array
import json
import os
import re
import sys
from collections import Counter

import numpy as np

DIR = os.environ.get("DADOS", "dados_escala")
PESOS = os.environ.get("PESOS_DIR", "pesos")
VOC = int(os.environ.get("VOCAB", "8000"))
TOKENIZADOR = os.environ.get("TOKENIZADOR", "palavras")
ARQ_ITOS = os.path.join(PESOS, "itos.json")
TOK = re.compile(r"\w+|[^\w\s]")

if TOKENIZADOR == "bpe":
    from tokenizers import Tokenizer
    BPE = Tokenizer.from_file(os.environ["BPE_JSON"])

    def tokens(linha):
        return BPE.encode(linha.lower()).tokens
else:
    def tokens(linha):
        return TOK.findall(linha.lower())

os.makedirs(PESOS, exist_ok=True)
if os.path.exists(ARQ_ITOS):
    itos = json.load(open(ARQ_ITOS, encoding="utf-8"))
elif TOKENIZADOR == "bpe":
    por_id = sorted((i, t) for t, i in BPE.get_vocab().items() if t != "[UNK]")
    itos = ["<PAD>", "<UNK>", "<MASK>"] + [t for _, t in por_id]
    json.dump(itos, open(ARQ_ITOS, "w", encoding="utf-8"), ensure_ascii=False)
else:
    cont = Counter()
    with open(os.path.join(DIR, "treino.txt"), encoding="utf-8") as f:
        for i, linha in enumerate(f):
            if i >= 1_000_000:
                break
            cont.update(tokens(linha))
    itos = ["<PAD>", "<UNK>", "<MASK>"] + [w for w, _ in cont.most_common(VOC - 3)]
    json.dump(itos, open(ARQ_ITOS, "w", encoding="utf-8"), ensure_ascii=False)

stoi = {w: i for i, w in enumerate(itos)}
if TOKENIZADOR == "bpe":
    stoi["[UNK]"] = 1
print(f"vocabulário {len(itos)}")


def carrega(caminho):
    flat = array.array("i")
    with open(caminho, encoding="utf-8") as f:
        for linha in f:
            ids = [stoi.get(w, 1) for w in tokens(linha)]
            if len(ids) < 3:
                continue
            flat.extend(ids)
    return np.frombuffer(flat, dtype=np.int32).copy()


tr = carrega(os.path.join(DIR, "treino.txt"))
te = carrega(os.path.join(DIR, "teste.txt"))
ids = np.concatenate([tr, te]).astype(np.int32)
art = np.concatenate([np.zeros(len(tr), np.int32), np.ones(len(te), np.int32)])
np.savez(sys.argv[1], ids=ids, art=art)
print(f"treino {len(tr)} tokens | teste {len(te)} tokens -> {sys.argv[1]}")
