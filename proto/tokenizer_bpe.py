"""Treina BPE (vocab padrão 4000) no corpus web e reporta cobertura num pedaço reservado (1%).
Uso: python3 -I proto/tokenizer_bpe.py dados_web/treino_web.txt saida_tok
"""
import json, os, sys, random
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, trainers

VOCAB = int(os.environ.get("VOCAB", "4000"))
entrada, saida = sys.argv[1], sys.argv[2]
linhas = [l.rstrip("\n") for l in open(entrada, encoding="utf-8") if l.strip()]
random.Random(0).shuffle(linhas)
reserva = linhas[: max(1, len(linhas) // 100)]
treino = linhas[len(reserva):]

tok = Tokenizer(models.BPE(unk_token="[UNK]"))
tok.normalizer = normalizers.Lowercase()
tok.pre_tokenizer = pre_tokenizers.Whitespace()
tok.train_from_iterator(treino, trainer=trainers.BpeTrainer(vocab_size=VOCAB, special_tokens=["[PAD]", "[UNK]", "[MASK]"]))
os.makedirs(saida, exist_ok=True)
tok.save(os.path.join(saida, "tokenizer.json"))

ids = [i for l in reserva for i in tok.encode(l).ids]
unk = sum(i == 1 for i in ids) / max(1, len(ids))
palavras = sum(len(l.split()) for l in reserva)
stats = {"linhas_treino": len(treino), "linhas_reserva": len(reserva), "vocab": tok.get_vocab_size(),
         "unk_reserva": round(unk, 6), "tokens_por_palavra": round(len(ids) / palavras, 3)}
json.dump(stats, open(os.path.join(saida, "stats.json"), "w"), indent=1)
print(json.dumps(stats), flush=True)
