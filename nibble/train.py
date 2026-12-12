"""Treino do Nibble v0 (PyTorch CPU). Uso: python train.py --data-dir data --steps 2000 --out out"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from dataset_io import load_split
from export import export_npz
from model import BOS, Cfg, Nibble


def batch_tensors(arr_u8):
    x = torch.from_numpy(arr_u8.astype(np.int64))  # (B,3072)
    tokens = torch.cat([torch.full((x.shape[0], 1), BOS), x[:, :-1]], 1)
    shifts = torch.arange(7, -1, -1)
    bits = (x[..., None] >> shifts) & 1  # (B,3072,8)
    return tokens, bits


@torch.no_grad()
def evaluate(model, val, bs):
    model.eval()
    total, n = 0.0, 0
    for i in range(0, len(val), bs):
        tokens, bits = batch_tensors(val[i:i + bs])
        logits = model(tokens, bits)
        total += F.binary_cross_entropy_with_logits(logits, bits.float(), reduction="sum").item()
        n += bits.numel()
    model.train()
    return total / n


def lr_at(step, total, base, warmup=100):
    if step < warmup:
        return base * (step + 1) / warmup
    prog = (step - warmup) / max(1, total - warmup)
    return base * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="out")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--val-n", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(os.cpu_count() or 1)
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)

    train, val = load_split(args.data_dir)
    val = val[: args.val_n]
    print(f"train={len(train)} val={len(val)}", flush=True)

    cfg = Cfg()
    model = Nibble(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"parametros: {n_params}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    log = []
    t0 = time.time()
    model.train()
    for step in range(args.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, args.steps, args.lr)
        idx = rng.integers(0, len(train), args.batch)
        tokens, bits = batch_tensors(train[idx])
        logits = model(tokens, bits)
        loss = F.binary_cross_entropy_with_logits(logits, bits.float())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 10 == 0:
            print(f"step {step} loss {loss.item():.4f} t={time.time()-t0:.0f}s", flush=True)
        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            v = evaluate(model, val, args.batch)
            log.append({"step": step + 1, "val_bce_per_bit": v})
            print(f"== step {step+1} val_bce/bit {v:.4f}", flush=True)
            torch.save(model.state_dict(), os.path.join(args.out, "nibble.pt"))

    export_npz(model, os.path.join(args.out, "nibble_weights.npz"))
    with open(os.path.join(args.out, "train_log.json"), "w") as f:
        json.dump({"params": n_params, "config": vars(cfg), "args": vars(args), "eval": log}, f, indent=2)
    print("pronto", flush=True)


if __name__ == "__main__":
    main()
