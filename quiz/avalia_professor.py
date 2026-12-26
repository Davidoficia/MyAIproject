"""PLL da Albertina 100M PTBR nos dois lados de cada par do quiz (A e B).
Não usa gabarito: devolve pll_A e pll_B. Quem tem o gabarito calcula a acurácia localmente.
Pseudo-log-verossimilhança: mascara um token por vez e soma log p(token | resto); média por token.
Uso: python3 -I quiz/avalia_professor.py quiz/pares_sem_gabarito.json saida.json
"""
import json, sys
import torch
from transformers import AutoTokenizer, AutoModelForMaskedLM

MODELO = "PORTULAN/albertina-100m-portuguese-ptbr-encoder"
tok = AutoTokenizer.from_pretrained(MODELO)
mod = AutoModelForMaskedLM.from_pretrained(MODELO).eval()


@torch.no_grad()
def pll_medio(frase):
    ids = tok(frase, return_tensors="pt")["input_ids"][0]
    n = len(ids) - 2
    lote = ids.repeat(n, 1)
    pos = torch.arange(n)
    lote[pos, pos + 1] = tok.mask_token_id
    lp = torch.log_softmax(mod(input_ids=lote).logits, -1)
    return lp[pos, pos + 1, ids[1:-1]].sum().item() / n


pares = json.load(open(sys.argv[1], encoding="utf-8"))
saida = [{"n": p["n"], "pll_A": pll_medio(p["A"]), "pll_B": pll_medio(p["B"])} for p in pares]
json.dump(saida, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"itens: {len(saida)}", flush=True)
