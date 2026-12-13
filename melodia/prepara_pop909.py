"""POP909 -> tokens de melodia monofônica (ver docs/ESPECIFICACAO_MELODIA.md).

Uso: python3 -I prepara_pop909.py <pasta_POP909> <saida>
Saída em <saida>/: pitch.npy, dur.npy, pos.npy, tempo.npy, key.npy (concatenados),
offsets.npy (início de cada música), split.npy (0=treino, 1=validação), ids.json.
"""
import json
import os
import sys

import numpy as np
import pretty_midi

PASSO_POR_BATIDA = 4          # semicolcheia
COMPASSO = 16                 # passos por compasso 4/4
DUR_MAX = 16
MIN_NOTAS = 8
PAD, BOS, EOS = 0, 129, 130   # mesmos ids de modelo.py
KEY_UNK = 24
TEMPO_N = 8


def chave_idx(rotulo):
    """'Gb:maj' -> 0..11 (maior) ou 12..23 (menor); desconhecido -> 24."""
    try:
        tonica, modo = rotulo.strip().split(":")
        pc = pretty_midi.note_name_to_number(tonica + "-1") % 12
    except (ValueError, IndexError):
        return KEY_UNK
    return pc + (0 if modo == "maj" else 12)


def le_chave(pasta_musica):
    caminho = os.path.join(pasta_musica, "key_audio.txt")
    if not os.path.exists(caminho):
        return KEY_UNK
    linhas = [l.split("\t") for l in open(caminho) if l.strip()]
    if not linhas:
        return KEY_UNK
    # tonalidade que cobre mais tempo na música
    dur = {}
    for ini, fim, rot in ((float(a), float(b), c.strip()) for a, b, c in linhas):
        dur[rot] = dur.get(rot, 0.0) + (fim - ini)
    return chave_idx(max(dur, key=dur.get))


def melodia_quantizada(midi):
    """Retorna (onsets, pitches, durs) em passos de semicolcheia, monofônico."""
    bpm = midi.estimate_tempo() if midi.get_tempo_changes()[1].size == 0 else midi.get_tempo_changes()[1][0]
    passo = 60.0 / bpm / PASSO_POR_BATIDA
    faixa = [i for i in midi.instruments if i.name.strip().upper() == "MELODY"]
    if not faixa:
        return None, bpm
    notas = {}
    for n in faixa[0].notes:
        on = int(round(n.start / passo))
        notas[on] = max(notas.get(on, -1), n.pitch)   # no mesmo passo, fica a mais aguda
    ons = sorted(notas)
    if len(ons) < MIN_NOTAS:
        return None, bpm
    pit = [notas[o] for o in ons]
    dur = []
    for i, o in enumerate(ons):
        prox = ons[i + 1] if i + 1 < len(ons) else o + DUR_MAX
        dur.append(min(max(prox - o, 1), DUR_MAX))
    return (np.array(ons), np.array(pit), np.array(dur)), bpm


def tempo_idx(bpm):
    return int(np.clip((bpm - 60) // 10, 0, TEMPO_N - 1))


def tokeniza(caminho_mid, caminho_pasta):
    midi = pretty_midi.PrettyMIDI(caminho_mid)
    res, bpm = melodia_quantizada(midi)
    if res is None:
        return None
    ons, pit, dur = res
    t = tempo_idx(bpm)
    k = le_chave(caminho_pasta)
    n = len(ons) + 2
    cols = {c: np.zeros(n, dtype=np.int64) for c in ("pitch", "dur", "pos", "tempo", "key")}
    cols["pitch"][0], cols["pitch"][-1] = BOS, EOS
    cols["tempo"][:] = t          # condição repetida em todas as linhas (ver spec)
    cols["key"][:] = k
    cols["dur"][1:-1] = dur - 1   # dur 1..16 -> índice 0..15
    cols["pos"][1:-1] = ons % COMPASSO
    cols["pitch"][1:-1] = pit
    return cols


def main(pasta, saida):
    os.makedirs(saida, exist_ok=True)
    ids = sorted(d for d in os.listdir(pasta) if d.isdigit())
    campos = {c: [] for c in ("pitch", "dur", "pos", "tempo", "key")}
    offsets, split, usados = [0], [], []
    for i in ids:
        pasta_m = os.path.join(pasta, i)
        mid = os.path.join(pasta_m, i + ".mid")
        if not os.path.exists(mid):
            continue
        try:
            cols = tokeniza(mid, pasta_m)
        except Exception as e:  # arquivo quebrado: descarta e segue
            print("descartado", i, e, file=sys.stderr)
            continue
        if cols is None:
            continue
        for c in campos:
            campos[c].append(cols[c])
        offsets.append(offsets[-1] + len(cols["pitch"]))
        split.append(1 if int(i) % 10 == 0 else 0)   # split determinístico por música
        usados.append(i)
    for c, lista in campos.items():
        np.save(os.path.join(saida, c + ".npy"), np.concatenate(lista).astype(np.int16))
    np.save(os.path.join(saida, "offsets.npy"), np.array(offsets, dtype=np.int64))
    np.save(os.path.join(saida, "split.npy"), np.array(split, dtype=np.int8))
    with open(os.path.join(saida, "ids.json"), "w") as f:
        json.dump(usados, f)
    print(f"músicas usadas: {len(usados)} de {len(ids)}; tokens: {offsets[-1]}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
