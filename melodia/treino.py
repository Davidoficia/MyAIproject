"""Treino pequeno do modelo de melodia (CPU, CI). Ver docs/ESPECIFICACAO_MELODIA.md.

Dois objetivos alternados por lote:
- causal: prever pitch/duração/posição da próxima nota;
- infilling: prever o pitch de um trecho mascarado (máscara bidirecional nas bordas).

Uso: python3 -I treino.py <tokens_dir> <saida_dir> [minutos] [passos]
Salva ckpt.pt a cada CKPT_A passos e retoma se ele existir.
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from modelo import MelodiaModel, MASK, mascara_causal, mascara_infilling

T = 256           # tamanho da janela
LOTE = 32
CKPT_A = 200
LR = 3e-4
IGNORA = -100


def carrega(pasta, split_alvo):
    off = np.load(os.path.join(pasta, "offsets.npy"))
    spl = np.load(os.path.join(pasta, "split.npy"))
    campos = {c: np.load(os.path.join(pasta, c + ".npy")).astype(np.int64)
              for c in ("pitch", "dur", "pos", "tempo", "key")}
    partes = {c: [] for c in campos}
    for i in range(len(spl)):
        if spl[i] != split_alvo:
            continue
        for c in campos:
            partes[c].append(campos[c][off[i]:off[i + 1]])
    return {c: torch.from_numpy(np.concatenate(v)) for c, v in partes.items()}


def janela(fluxo, s, n):
    return {c: v[s:s + n] for c, v in fluxo.items()}


def lote_causal(fluxo, gen):
    total = fluxo["pitch"].numel()
    starts = torch.randint(0, total - T - 1, (LOTE,), generator=gen)
    xs = [janela(fluxo, int(s), T + 1) for s in starts]
    x = {c: torch.stack([w[c] for w in xs]) for c in fluxo}
    entrada = {c: x[c][:, :-1] for c in fluxo}
    alvo = {c: x[c][:, 1:] for c in ("pitch", "dur", "pos")}
    for c in ("dur", "pos"):   # sem loss onde a nota alvo é BOS/EOS
        alvo[c] = torch.where(alvo["pitch"] >= 128, torch.full_like(alvo[c], IGNORA), alvo[c])
    return entrada, alvo, mascara_causal(T)


def lote_infilling(fluxo, gen):
    total = fluxo["pitch"].numel()
    s = int(torch.randint(0, total - T, (1,), generator=gen))
    w = janela(fluxo, s, T)
    ini = int(torch.randint(4, T // 3, (1,), generator=gen))
    fim = ini + int(torch.randint(2, 16, (1,), generator=gen))
    entrada = {c: w[c].unsqueeze(0).repeat(LOTE, 1) for c in fluxo}
    alvo_p = w["pitch"][ini:fim].unsqueeze(0).repeat(LOTE, 1)
    entrada["pitch"][:, ini:fim] = MASK
    return entrada, (ini, fim, alvo_p), mascara_infilling(T, ini, fim)


def perda_causal(m, entrada, alvo, mask):
    out = m(entrada, mask)
    return sum(F.cross_entropy(out[c].reshape(-1, out[c].shape[-1]), alvo[c].reshape(-1),
                               ignore_index=IGNORA) for c in ("pitch", "dur", "pos"))


def perda_infilling(m, entrada, info, mask):
    ini, fim, alvo_p = info
    out = m(entrada, mask)
    logits = out["pitch"][:, ini:fim].reshape(-1, out["pitch"].shape[-1])
    return F.cross_entropy(logits, alvo_p.reshape(-1))


@torch.no_grad()
def avalia(m, val, gen, n=20):
    m.eval()
    acc_m = acc_b = tot = 0
    base_tot = 0
    for _ in range(n):
        e, a, mask = lote_causal(val, gen)
        p = m(e, mask)["pitch"].argmax(-1)
        nota = a["pitch"] < 128
        prev = e["pitch"]
        acc_m += ((p == a["pitch"]) & nota).sum().item()
        acc_b += ((prev == a["pitch"]) & nota & (prev < 128)).sum().item()
        tot += nota.sum().item()
        base_tot += (nota & (prev < 128)).sum().item()
    acc_inf = tot_inf = acc_base_inf = 0
    for _ in range(n):
        e, (ini, fim, alvo_p), mask = lote_infilling(val, gen)
        p = m(e, mask)["pitch"][:, ini:fim].argmax(-1)
        acc_inf += (p == alvo_p).sum().item()
        # baseline: copiar a nota à esquerda do trecho (vem da entrada, sem o buraco)
        esquerda = e["pitch"][:, ini - 1:ini].expand_as(alvo_p)
        acc_base_inf += (esquerda == alvo_p).sum().item()
        tot_inf += alvo_p.numel()
    m.train()
    return {
        "proxima_nota_acc": acc_m / max(tot, 1),
        "baseline_repetir_anterior_acc": acc_b / max(base_tot, 1),
        "infilling_acc": acc_inf / max(tot_inf, 1),
        "baseline_infilling_copia_esquerda_acc": acc_base_inf / max(tot_inf, 1),
    }


def main(pasta, saida, minutos, passos_max):
    os.makedirs(saida, exist_ok=True)
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)
    treino = carrega(pasta, 0)
    val = carrega(pasta, 1)
    m = MelodiaModel()
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=0.01)
    caminho = os.path.join(saida, "ckpt.pt")
    passo = 0
    if os.path.exists(caminho):
        ck = torch.load(caminho, map_location="cpu")
        m.load_state_dict(ck["modelo"])
        opt.load_state_dict(ck["opt"])
        passo = ck["passo"]
        print("retomando do passo", passo)

    def salva():
        torch.save({"modelo": m.state_dict(), "opt": opt.state_dict(), "passo": passo}, caminho)

    inicio = time.time()
    log = []
    m.train()
    while passo < passos_max and (time.time() - inicio) < minutos * 60:
        if passo % 2 == 0:
            e, a, mask = lote_causal(treino, gen)
            loss = perda_causal(m, e, a, mask)
        else:
            e, info, mask = lote_infilling(treino, gen)
            loss = perda_infilling(m, e, info, mask)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        passo += 1
        if passo % 50 == 0:
            print(f"passo {passo} loss {loss.item():.3f}", flush=True)
        if passo % CKPT_A == 0:
            salva()
    salva()
    ev = avalia(m, val, gen)
    ev["passo"] = passo
    log.append(ev)
    print(json.dumps(ev, indent=2))
    with open(os.path.join(saida, "avaliacao.json"), "w") as f:
        json.dump(log, f, indent=2)


if __name__ == "__main__":
    minutos = float(sys.argv[3]) if len(sys.argv) > 3 else 40
    passos = int(sys.argv[4]) if len(sys.argv) > 4 else 4000
    main(sys.argv[1], sys.argv[2], minutos, passos)
