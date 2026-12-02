"""Teste de cobertura do BPE (sem treinar modelo).
Mede, na história de teste, a porcentagem de tokens fora do vocabulário:
  - vocabulário atual do Nx (palavras, top 8000 do treino, como treino_escala.py)
  - BPE com 8000 e 16000 pedaços, treinado só no corpus de treino (nunca na história)
Também confere a regra dos dígitos: dígitos sempre viram caracteres únicos.
Uso: python3 cobertura_bpe.py <dados_escala> <saida.json>"""
import collections, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import nx_variantes as n
from tokenizers import Tokenizer, models, trainers, pre_tokenizers

DIR, SAIDA = sys.argv[1], sys.argv[2]
LINHAS_TREINO = int(os.environ.get("LINHAS", "300000"))
historia = open(os.path.join(HERE, "historia_teste.txt"), encoding="utf-8").read().lower()
toks_hist = n.TOK.findall(historia)
linhas = []
with open(os.path.join(DIR, "treino.txt"), encoding="utf-8") as f:
    for i, l in enumerate(f):
        if i >= LINHAS_TREINO:
            break
        linhas.append(l.strip())
print(f"corpus de treino: {len(linhas)} linhas", flush=True)

# 1) vocabulário atual (palavras, top 8000 com 3 especiais), como o Nx
cont = collections.Counter()
for l in linhas:
    cont.update(n.TOK.findall(l.lower()))
vocab_palavras = set(w for w, _ in cont.most_common(8000 - 3))
unk_palavras = sum(1 for t in toks_hist if t not in vocab_palavras)
res = {"tokens_historia": len(toks_hist),
       "palavras": {"unk_pct": round(100 * unk_palavras / len(toks_hist), 2)}}
print(f"palavras (8000): UNK {res['palavras']['unk_pct']}%", flush=True)

# 2) BPE: dígitos isolados, sem juntar números
def novo_tokenizer(tamanho):
    tok = Tokenizer(models.BPE(unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(pre_tokenizers.Regex(r"\d"), behavior="isolated"),
        pre_tokenizers.Whitespace(),
    ])
    tr = trainers.BpeTrainer(vocab_size=tamanho, special_tokens=["[UNK]"],
                             initial_alphabet=[str(d) for d in range(10)])
    tok.train_from_iterator(linhas, trainer=tr)
    return tok

for tamanho in (8000, 16000):
    tok = novo_tokenizer(tamanho)
    enc = tok.encode(historia)
    unk = sum(1 for t in enc.tokens if t == "[UNK]")
    digitos_ok = all(len(t) == 1 for t in tok.encode("0 c 3 d 4 u + 1 c 2 d 0 u = 1 c 4 d 4 u").tokens if t.isdigit())
    res[f"bpe_{tamanho}"] = {
        "unk_pct": round(100 * unk / len(enc.tokens), 2),
        "tokens_por_palavra": round(len(enc.tokens) / len(toks_hist), 2),
        "digitos_isolados": digitos_ok,
    }
    print(f"BPE {tamanho}: UNK {res[f'bpe_{tamanho}']['unk_pct']}% | tokens/palavra {res[f'bpe_{tamanho}']['tokens_por_palavra']} | dígitos isolados: {digitos_ok}", flush=True)

json.dump(res, open(SAIDA, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False, indent=1), flush=True)
