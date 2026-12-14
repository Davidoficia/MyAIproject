"""Fine-tune rápido do modelo de melodia com melodias extras (teste de CI).

Receita: 1/3 dos passos nas melodias extras (causal), 1/3 no POP909 (causal, para não
esquecer), 1/3 no POP909 (infilling). Holdout: 1 em cada 5 melodias extras, e a validação
do POP909. Compara o modelo base e o fine-tunado no mesmo conjunto.

Uso: python3 melodia/finetune.py <tokens_pop909> <dados_extra> <ckpt_base> <saida> [minutos] [passos]
"""
import glob
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modelo import MelodiaModel  # noqa: E402
from prepara_pop909 import tokeniza  # noqa: E402
from treino import (avalia, carrega, lote_causal, lote_infilling,  # noqa: E402
                    perda_causal, perda_infilling)

LR_FT = 1e-4


def junta(lst):
    return {k: torch.from_numpy(np.concatenate([d[k] for d in lst])).long() for k in lst[0]}


def extras(pasta):
    tr, ho = [], []
    for i, f in enumerate(sorted(glob.glob(os.path.join(pasta, "*.mid")))):
        c = tokeniza(f, os.path.dirname(f))
        if c is None:
            continue
        (ho if i % 5 == 0 else tr).append(c)
    return junta(tr), junta(ho)


def main(tokens, extra_dir, ckpt_base, saida, minutos, passos_max):
    os.makedirs(saida, exist_ok=True)
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)
    pop_tr, pop_val = carrega(tokens, 0), carrega(tokens, 1)
    ex_tr, ex_ho = extras(extra_dir)
    print("extras treino:", ex_tr["pitch"].numel(), "holdout:", ex_ho["pitch"].numel(), flush=True)

    base = MelodiaModel()
    base.load_state_dict(torch.load(ckpt_base, map_location="cpu")["modelo"])
    resultado = {"base": {"pop_val": avalia(base, pop_val, gen),
                          "extra_holdout": avalia(base, ex_ho, gen)}}

    m = MelodiaModel()
    m.load_state_dict(base.state_dict())
    opt = torch.optim.AdamW(m.parameters(), lr=LR_FT, weight_decay=0.01)
    m.train()
    inicio = time.time()
    passo = 0
    while passo < passos_max and (time.time() - inicio) < minutos * 60:
        k = passo % 3
        if k == 0:
            e, a, mask = lote_causal(ex_tr, gen)
            loss = perda_causal(m, e, a, mask)
        elif k == 1:
            e, a, mask = lote_causal(pop_tr, gen)
            loss = perda_causal(m, e, a, mask)
        else:
            e, info, mask = lote_infilling(pop_tr, gen)
            loss = perda_infilling(m, e, info, mask)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        passo += 1
        if passo % 50 == 0:
            print(f"ft passo {passo} loss {loss.item():.3f}", flush=True)

    resultado["ft"] = {"pop_val": avalia(m, pop_val, gen),
                       "extra_holdout": avalia(m, ex_ho, gen)}
    resultado["passos_ft"] = passo
    torch.save({"modelo": m.state_dict(), "passo": passo}, os.path.join(saida, "ckpt_ft.pt"))
    with open(os.path.join(saida, "avaliacao_ft.json"), "w") as f:
        json.dump(resultado, f, indent=2)
    print(json.dumps(resultado, indent=2))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4],
         float(sys.argv[5]) if len(sys.argv) > 5 else 20,
         int(sys.argv[6]) if len(sys.argv) > 6 else 600)
