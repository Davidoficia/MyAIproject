"""Exporta melodias de domínio público (music21 corpus) para MIDI com faixa MELODY.

Fontes (corpus do music21, BSD; as obras são de domínio público ou de pesquisa):
- oneills1850: melodias folk irlandesas (O'Neill, 1850), só melodia
- bach: coral de Bach, voz do soprano
- essenFolksong: canções folk do Essen Folksong Collection

Usa andamento fixo de 120 BPM (o modelo pede tempo; o original não tem tempo confiável).
Uso: python3 melodia/prepara_extra.py <saida> [n_oneills] [n_bach] [n_essen]
"""
import os
import random
import sys

import pretty_midi
from music21 import chord, converter, corpus, note

BPM = 120.0


def notas_mono(s):
    """Lista (pitch, inicio_em_quartos, duracao_em_quartos), uma voz só (a mais aguda)."""
    saida = {}
    for n in s.flatten().notesAndRests:
        if n.isRest:
            continue
        ini = float(n.offset)
        ql = float(n.quarterLength)
        if ql <= 0:
            continue
        if isinstance(n, chord.Chord):
            p = max(x.midi for x in n.pitches)
        elif isinstance(n, note.Note):
            p = n.pitch.midi
        else:
            continue
        if ini not in saida or p > saida[ini][0]:
            saida[ini] = (p, ql)
    return [(p, ini, ql) for ini, (p, ql) in sorted(saida.items())]


def salva_midi(notas, arq):
    pm = pretty_midi.PrettyMIDI(initial_tempo=BPM)
    ins = pretty_midi.Instrument(program=0, name="MELODY")
    seg = 60.0 / BPM
    for p, ini, ql in notas:
        ins.notes.append(pretty_midi.Note(velocity=90, pitch=int(p),
                                          start=ini * seg, end=(ini + ql) * seg))
    pm.instruments.append(ins)
    pm.write(arq)


def main(saida, n_on=20, n_bach=10, n_ess=10):
    os.makedirs(saida, exist_ok=True)
    rnd = random.Random(0)
    fontes = []
    on = []
    arqs = [str(p) for p in corpus.getPaths() if "/oneills1850/" in str(p)]
    rnd.shuffle(arqs)
    for p in arqs:
        obra = corpus.parse(p)
        for s in getattr(obra, "scores", []):
            on.append((os.path.basename(p), s))
        if len(on) >= n_on * 3:
            break
    rnd.shuffle(on)
    fontes += [("oneills1850", nome, s) for nome, s in on[:n_on]]
    bach = [str(p) for p in corpus.getPaths() if "/bach/" in str(p)]
    rnd.shuffle(bach)
    fontes += [("bach", os.path.basename(p), converter.parse(p)) for p in bach[:n_bach]]
    ess = [str(p) for p in corpus.getPaths() if "/essenFolksong/" in str(p)]
    rnd.shuffle(ess)
    fontes += [("essen", os.path.basename(p), converter.parse(p)) for p in ess[:n_ess]]
    ok = []
    for i, (origem, nome, s) in enumerate(fontes):
        try:
            if origem == "bach" and hasattr(s, "parts") and len(s.parts) > 0:
                s = s.parts[0]          # soprano
            notas = notas_mono(s)
            if len(notas) < 8:
                continue
            arq = os.path.join(saida, f"{origem}_{i:03d}.mid")
            salva_midi(notas, arq)
            ok.append((origem, nome, arq))
        except Exception as e:
            print("pulado", origem, nome, e, file=sys.stderr)
    with open(os.path.join(saida, "ORIGENS.txt"), "w") as f:
        for origem, nome, arq in ok:
            f.write(f"{os.path.basename(arq)}\t{origem}\t{nome}\n")
    print("exportadas:", len(ok))


if __name__ == "__main__":
    a = [int(x) for x in sys.argv[2:5]]
    main(sys.argv[1], *(a or [20, 10, 10]))
