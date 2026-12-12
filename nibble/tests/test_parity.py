"""Testes de paridade (spec §7). Rodar: python -m pytest tests -q  (ou python tests/test_parity.py)

T1 forward numpy x torch (sequência > janela, teacher forcing)
T2 numpy com KV cache x numpy sem cache, passo a passo
T3 geração com uniformes fixos: bytes idênticos torch x numpy (com KV cache)
T5 round-trip bits <-> bytes
"""
import os
import sys
import tempfile

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from dataset_io import bits_to_bytes, bytes_to_bits  # noqa: E402
from export import export_npz  # noqa: E402
from infer_np import BOS, Nibble as NibbleNP  # noqa: E402
from model import Cfg, Nibble, generate_torch  # noqa: E402

TOL = 1e-5
T_LEN = 300  # > janela (256), para exercitar a máscara deslizante


def build():
    torch.manual_seed(0)
    model = Nibble(Cfg()).eval()
    # pesos não-triviais nos embeddings de bit, pra testar o caminho de teacher forcing
    with torch.no_grad():
        model.bitpos.normal_(0, 0.5)
        model.prevbit.normal_(0, 0.5)
    tmp = tempfile.mkdtemp()
    path = os.path.join(tmp, "w.npz")
    export_npz(model, path)
    return model, NibbleNP(path)


def make_seq(seed=1):
    rng = np.random.default_rng(seed)
    byts = rng.integers(0, 256, T_LEN, dtype=np.uint8)
    bits = bytes_to_bits(byts)  # (T,8)
    tokens = np.concatenate([[BOS], byts[:-1]]).astype(np.int64)
    return byts, bits, tokens


def test_t1_forward_matches_torch():
    model, np_model = build()
    byts, bits, tokens = make_seq()
    with torch.no_grad():
        ref = model(torch.from_numpy(tokens)[None], torch.from_numpy(bits.astype(np.int64))[None])[0].numpy()
    h = np_model.trunk(tokens)
    got = np_model.bit_logits(h, bits)
    diff = np.abs(ref - got).max()
    print(f"T1 max|diff| = {diff:.3e}")
    assert diff <= TOL, diff


def test_t2_cache_matches_full_forward():
    _, np_model = build()
    byts, bits, tokens = make_seq()
    full = np_model.bit_logits(np_model.trunk(tokens), bits)

    cache = np_model.new_cache()
    rows = []
    for t in range(T_LEN):
        h = np_model.step(int(tokens[t]), t, cache)
        rows.append(np_model.bit_logits(h[None], bits[t:t + 1])[0])
    cached = np.stack(rows)
    diff = np.abs(full - cached).max()
    print(f"T2 max|diff| = {diff:.3e}")
    assert diff <= TOL, diff


def test_t3_generation_same_bytes():
    model, np_model = build()
    u = np.random.default_rng(7).random((T_LEN, 8)).astype(np.float32)
    ref = generate_torch(model, T_LEN, u)
    got = np_model.generate(T_LEN, u)
    print(f"T3 bytes iguais: {ref == got}")
    assert ref == got


def test_t5_bits_roundtrip():
    rng = np.random.default_rng(3)
    byts = rng.integers(0, 256, (4, 3072), dtype=np.uint8)
    assert np.array_equal(bits_to_bytes(bytes_to_bits(byts)), byts)


if __name__ == "__main__":
    test_t1_forward_matches_torch()
    test_t2_cache_matches_full_forward()
    test_t3_generation_same_bytes()
    test_t5_bits_roundtrip()
    print("OK: T1, T2, T3, T5")
