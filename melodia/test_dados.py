import numpy as np
from prepara_pop909 import chave_idx, tempo_idx, KEY_UNK, DUR_MAX


def test_chave_maior_menor():
    assert chave_idx("C:maj") == 0
    assert chave_idx("A:min") == 12 + 9
    assert chave_idx("Gb:maj") == 6
    assert chave_idx("lixo") == KEY_UNK


def test_tempo_faixas():
    assert tempo_idx(50) == 0
    assert tempo_idx(90) == 3
    assert tempo_idx(400) == 7


def test_duracao_cabe_no_vocabulario():
    d = np.array([1, 16, 40]).clip(1, DUR_MAX) - 1
    assert d.min() >= 0 and d.max() <= 15
