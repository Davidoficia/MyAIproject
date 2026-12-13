import torch
from modelo import MelodiaModel, FIELDS, mascara_causal, mascara_infilling, MASK

torch.manual_seed(0)


def entrada(b=2, t=32):
    return {k: torch.randint(0, n, (b, t)) for k, n in FIELDS.items()}


def test_shape():
    m = MelodiaModel(d=64, layers=2, heads=4).eval()
    out = m(entrada(), mascara_causal(32))
    for k, n in FIELDS.items():
        assert out[k].shape == (2, 32, n)


def test_causal_nao_vaza_futuro():
    m = MelodiaModel(d=64, layers=2, heads=4).eval()
    e = entrada()
    e2 = {k: v.clone() for k, v in e.items()}
    for k in e2:
        e2[k][:, 20:] = torch.randint(0, FIELDS[k], (2, 12))
    mask = mascara_causal(32)
    with torch.no_grad():
        a, b = m(e, mask), m(e2, mask)
    for k in FIELDS:
        assert torch.allclose(a[k][:, :20], b[k][:, :20], atol=1e-5), k


def test_infilling_ve_os_dois_lados():
    t = 16
    m = mascara_infilling(t, 6, 10)
    # dentro do buraco: enxerga o começo e o fim da frase
    assert m[7, 0] and m[7, 15]
    # fora do buraco e antes dele: nunca vê o futuro
    assert not m[2, 12]


def test_mask_token_existe():
    e = entrada()
    e["pitch"][:, 5] = MASK
    m = MelodiaModel(d=64, layers=1, heads=4).eval()
    with torch.no_grad():
        out = m(e, mascara_infilling(32, 4, 8))
    assert out["pitch"].shape[-1] >= MASK + 1


def test_tamanho_baseline():
    n = sum(p.numel() for p in MelodiaModel().parameters())
    print(f"parametros baseline: {n/1e6:.2f}M")
    assert 8e6 <= n <= 20e6, n
