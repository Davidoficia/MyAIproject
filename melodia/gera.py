"""Gera amostras em MIDI a partir do checkpoint (para escuta a olho).

Uso: python3 melodia/gera.py <tokens_dir> <ckpt.pt> <saida_dir>
Saídas: continuacao.mid (geração autoregressiva a partir de um trecho real),
infilling_original.mid e infilling_preenchido.mid (trecho mascarado e preenchido).
"""
import os
import sys

import numpy as np
import pretty_midi
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modelo import MelodiaModel, FIELDS, MASK, EOS, mascara_causal, mascara_infilling  # noqa: E402
from treino import carrega  # noqa: E402

PASSO_BATIDA = 4
TOP_K = 8
MAX_NOTAS = 120
SEMENTE = 12   # notas reais usadas como começo


def bpm_de(t):
    return 60 + 10 * t + 5


def para_midi(notas, tempo_idx, arq):
    """notas: lista de (pitch, dur_steps, pos). Onsets acumulados em passos."""
    bpm = bpm_de(tempo_idx)
    passo = 60.0 / bpm / PASSO_BATIDA
    pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    inst = pretty_midi.Instrument(program=0, name="melodia")
    t_steps = 0
    for pitch, dur, _ in notas:
        ini, fim = t_steps * passo, (t_steps + dur) * passo
        inst.notes.append(pretty_midi.Note(velocity=90, pitch=int(pitch), start=ini, end=fim))
        t_steps += dur
    pm.instruments.append(inst)
    pm.write(arq)


def proxima(m, campos, temperatura=1.0):
    t = campos["pitch"].shape[1]
    out = m(campos, mascara_causal(t))
    res = {}
    for c in ("pitch", "dur", "pos"):
        logits = out[c][0, -1] / temperatura
        if c == "pitch":
            logits[128:] = -1e9          # só notas reais nesta amostra
        v, i = torch.topk(logits, TOP_K)
        p = torch.softmax(v, -1)
        res[c] = int(i[torch.multinomial(p, 1)])
    return res


@torch.no_grad()
def continua(m, val, n_seed=SEMENTE):
    seq = {c: val[c][:n_seed + 1].clone() for c in FIELDS}   # BOS + notas reais
    tempo, key = int(seq["tempo"][0]), int(seq["key"][0])
    notas = [(int(seq["pitch"][i]), int(seq["dur"][i]) + 1, int(seq["pos"][i]))
             for i in range(1, n_seed + 1)]
    for _ in range(MAX_NOTAS):
        campos = {c: seq[c].unsqueeze(0) for c in FIELDS}
        r = proxima(m, campos)
        if r["pitch"] == EOS:
            break
        notas.append((r["pitch"], r["dur"] + 1, r["pos"]))
        novo = {"pitch": r["pitch"], "dur": r["dur"], "pos": r["pos"], "tempo": tempo, "key": key}
        for c in FIELDS:
            seq[c] = torch.cat([seq[c], torch.tensor([novo[c]])])
    return notas, tempo


@torch.no_grad()
def preenche(m, val, n=64, ini=20, fim=28):
    w = {c: val[c][:n].clone() for c in FIELDS}
    original = [(int(w["pitch"][i]), int(w["dur"][i]) + 1, 0) for i in range(1, n - 1)]
    tempo = int(w["tempo"][0])
    entrada = {c: w[c].unsqueeze(0).clone() for c in FIELDS}
    entrada["pitch"][0, ini:fim] = MASK
    out = m(entrada, mascara_infilling(n, ini, fim))["pitch"][0]
    out[:, 128:] = -1e9
    preenchido = list(original)
    for k in range(ini, fim):
        preenchido[k - 1] = (int(out[k].argmax()), preenchido[k - 1][1], 0)
    return original, preenchido, tempo


def main(pasta, ckpt, saida):
    os.makedirs(saida, exist_ok=True)
    torch.manual_seed(1)
    m = MelodiaModel()
    m.load_state_dict(torch.load(ckpt, map_location="cpu")["modelo"])
    m.eval()
    val = carrega(pasta, 1)
    notas, tempo = continua(m, val)
    para_midi(notas, tempo, os.path.join(saida, "continuacao.mid"))
    orig, preench, tempo = preenche(m, val)
    para_midi(orig, tempo, os.path.join(saida, "infilling_original.mid"))
    para_midi(preench, tempo, os.path.join(saida, "infilling_preenchido.mid"))
    print("amostras geradas em", saida, "| notas na continuação:", len(notas))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
