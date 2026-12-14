"""Gera as mesmas amostras com o modelo base e com o fine-tunado (mesma semente).

Uso: python3 melodia/compara_amostras.py <tokens_pop909> <ckpt_base> <ckpt_ft> <saida>
Saída: base_continuacao.mid, base_infilling_original.mid, base_infilling_preenchido.mid
e os mesmos com prefixo ft_.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modelo import MelodiaModel  # noqa: E402
from gera import continua, preenche, para_midi  # noqa: E402
from treino import carrega  # noqa: E402


def carrega_modelo(ckpt):
    m = MelodiaModel()
    m.load_state_dict(torch.load(ckpt, map_location="cpu")["modelo"])
    return m.eval()


def gera(m, val, prefixo, saida):
    torch.manual_seed(1)
    notas, tempo = continua(m, val)
    para_midi(notas, tempo, os.path.join(saida, prefixo + "continuacao.mid"))
    torch.manual_seed(1)
    orig, preench, tempo = preenche(m, val)
    para_midi(orig, tempo, os.path.join(saida, prefixo + "infilling_original.mid"))
    para_midi(preench, tempo, os.path.join(saida, prefixo + "infilling_preenchido.mid"))
    return len(notas)


def main(tokens, ckpt_base, ckpt_ft, saida):
    os.makedirs(saida, exist_ok=True)
    val = carrega(tokens, 1)
    n_base = gera(carrega_modelo(ckpt_base), val, "base_", saida)
    n_ft = gera(carrega_modelo(ckpt_ft), val, "ft_", saida)
    print("notas base:", n_base, "| notas ft:", n_ft)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4])
