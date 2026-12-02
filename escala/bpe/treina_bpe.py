"""Treina o tokenizador BPE (subpalavras) só no corpus de treino (nunca na história de teste).
Dígitos sempre viram caracteres únicos. Texto em minúsculas, como o tokens() do Nx.
Uso: VOCAB=16000 LINHAS=1000000 python3 treina_bpe.py <dados_escala> <saida_bpe.json>"""
import os, sys
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, Regex

DIR, SAIDA = sys.argv[1], sys.argv[2]
V = int(os.environ.get("VOCAB", "16000"))
L = int(os.environ.get("LINHAS", "1000000"))


def linhas():
    with open(os.path.join(DIR, "treino.txt"), encoding="utf-8") as f:
        for i, l in enumerate(f):
            if i >= L:
                break
            if l.strip():
                yield l.strip().lower()


tok = Tokenizer(models.BPE(unk_token="[UNK]"))
tok.pre_tokenizer = pre_tokenizers.Sequence([
    pre_tokenizers.Split(Regex(r"\d"), behavior="isolated"),
    pre_tokenizers.Whitespace(),
])
tr = trainers.BpeTrainer(vocab_size=V, special_tokens=["[UNK]"],
                         initial_alphabet=[str(d) for d in range(10)])
tok.train_from_iterator(linhas(), trainer=tr)
os.makedirs(os.path.dirname(os.path.abspath(SAIDA)), exist_ok=True)
tok.save(SAIDA)
digitos = all(len(t) == 1 for t in tok.encode("0 c 3 d 4 u + 1 c 2 d 0 u = 1 c 4 d 4 u").tokens if t.isdigit())
print(f"BPE salvo: {tok.get_vocab_size()} entradas | dígitos isolados: {digitos}", flush=True)
