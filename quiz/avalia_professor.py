"""PLL da Albertina 100M PTBR nos pares do quiz, sem gabarito.
Para cada frase, dois escores:
  - full: PLL média sobre todos os tokens (mascara um por vez);
  - span: PLL sobre só os tokens que diferem entre A e B (prefixo e sufixo comuns são ignorados).
Pseudo-log-verossimilhança: log p(token | resto visível). Quem tem o gabarito calcula a acurácia localmente.
Uso: python3 -I quiz/avalia_professor.py quiz/pares200.json saida.json
"""
import json, sys
import torch
from transformers import AutoTokenizer, AutoModelForMaskedLM

MODELO = "PORTULAN/albertina-100m-portuguese-ptbr-encoder"
tok = AutoTokenizer.from_pretrained(MODELO)
mod = AutoModelForMaskedLM.from_pretrained(MODELO).eval()


@torch.no_grad()
def pll_posicoes(ids, posicoes):
    """soma e lista de log p dos tokens nas posições dadas (índices em ids, incluindo [CLS])."""
    if not posicoes:
        return 0.0, []
    lote = ids.repeat(len(posicoes), 1)
    idx = torch.tensor(posicoes)
    lote[torch.arange(len(posicoes)), idx] = tok.mask_token_id
    lp = torch.log_softmax(mod(input_ids=lote).logits, -1)
    vals = lp[torch.arange(len(posicoes)), idx, ids[idx]].tolist()
    return sum(vals), vals


def escores(frase_a, frase_b):
    ia = tok(frase_a, return_tensors="pt")["input_ids"][0]
    ib = tok(frase_b, return_tensors="pt")["input_ids"][0]
    p = 0
    while p < min(len(ia), len(ib)) and ia[p] == ib[p]:
        p += 1
    s = 0
    while s < min(len(ia), len(ib)) - p and ia[-1 - s] == ib[-1 - s]:
        s += 1
    span_a = list(range(p, len(ia) - s)); span_b = list(range(p, len(ib) - s))
    full_a = list(range(1, len(ia) - 1)); full_b = list(range(1, len(ib) - 1))
    fa, _ = pll_posicoes(ia, full_a); fb, _ = pll_posicoes(ib, full_b)
    sa, _ = pll_posicoes(ia, span_a); sb, _ = pll_posicoes(ib, span_b)
    return {
        "full_A": fa / len(full_a), "full_B": fb / len(full_b),
        "span_A": sa / max(1, len(span_a)), "span_B": sb / max(1, len(span_b)),
        "span_sum_A": sa, "span_sum_B": sb,
    }


pares = json.load(open(sys.argv[1], encoding="utf-8"))
saida = []
for i, p in enumerate(pares, 1):
    e = escores(p["A"], p["B"]); e["n"] = p["n"]; saida.append(e)
    if i % 50 == 0:
        print(f"{i}/{len(pares)}", flush=True)
json.dump(saida, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"itens: {len(saida)}", flush=True)
print(json.dumps(saida, ensure_ascii=False), flush=True)
