"""Leitura do dataset (formato cru: amostras de 3072 bytes RGB uint8, concatenadas) e conversão bit <-> byte."""
import json
import os

import numpy as np

SEQ = 3072


def load_bin(path):
    raw = np.fromfile(path, dtype=np.uint8)
    assert raw.size % SEQ == 0, f"{path}: tamanho {raw.size} não é múltiplo de {SEQ}"
    return raw.reshape(-1, SEQ)


def load_split(data_dir):
    """Retorna (train, val). Train = 32 originais + Fruits-360 'Training'. Val = Fruits-360 'Test'."""
    originals = load_bin(os.path.join(data_dir, "dataset.bin"))
    fruit = load_bin(os.path.join(data_dir, "dataset_fruits360_apples.bin"))
    with open(os.path.join(data_dir, "manifest_fruits360_apples.json")) as f:
        splits = np.array([it["split"] for it in json.load(f)["items"]])
    assert len(splits) == len(fruit), "manifest e bin não batem"
    parts = [originals, fruit[splits == "Training"]]
    oi_path = os.path.join(data_dir, "dataset_openimages_apples.bin")
    if os.path.exists(oi_path):  # opcional: gerado por tools/fetch_openimages.py (só treino)
        parts.append(load_bin(oi_path))
    train = np.concatenate(parts)
    val = fruit[splits == "Test"]
    return train, val


def bytes_to_bits(b):
    """(..., 3072) uint8 -> (..., 3072, 8) MSB primeiro."""
    shifts = np.arange(7, -1, -1, dtype=np.uint8)
    return ((b[..., None] >> shifts) & 1).astype(np.uint8)


def bits_to_bytes(bits):
    """(..., 3072, 8) {0,1} -> (..., 3072) uint8."""
    weights = (1 << np.arange(7, -1, -1)).astype(np.uint8)
    return (bits.astype(np.uint8) * weights).sum(-1).astype(np.uint8)
