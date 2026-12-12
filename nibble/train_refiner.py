"""Treino do refinador em imagens reais, com ruído sintético. Uso: python train_refiner.py --data-dir data --out out/refiner"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from dataset_io import load_split
from refiner import Refiner


def to_t(arr_u8):
    """(B,3072) uint8 -> (B,3,32,32) float em [-1,1]."""
    x = torch.from_numpy(arr_u8.astype(np.float32)).view(-1, 32, 32, 3).permute(0, 3, 1, 2)
    return x / 127.5 - 1.0


@torch.no_grad()
def refine(model, x, sig0=0.15, steps=6, seed=0):
    """Injeta ruído leve em x (saída do Nibble, em [-1,1]) e desfaz em `steps` passos determinísticos."""
    model.eval()
    g = torch.Generator().manual_seed(seed)
    sig = np.linspace(sig0, 0.0, steps + 1)
    x = x + sig[0] * torch.randn(x.shape, generator=g)
    for k in range(steps):
        s = torch.full((x.shape[0],), float(sig[k]))
        eps = model(x, s)
        x0 = x - sig[k] * eps
        x = x0 + sig[k + 1] * eps
    return x.clamp(-1, 1)


@torch.no_grad()
def val_report(model, val):
    """MSE de desruído em imagens de validação, com ruído fixo, vs. não fazer nada (ruído cru)."""
    model.eval()
    res = {}
    for sig in (0.1, 0.3):
        g = torch.Generator().manual_seed(123)
        x = to_t(val)
        xn = x + sig * torch.randn(x.shape, generator=g)
        s = torch.full((x.shape[0],), sig)
        x0 = xn - sig * model(xn, s)
        res[f"sigma_{sig}"] = {
            "mse_denoised": F.mse_loss(x0, x).item(),
            "mse_noisy": F.mse_loss(xn, x).item(),
        }
    model.train()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="out/refiner")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-n", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)

    train, val = load_split(args.data_dir)
    val = val[: args.val_n]
    model = Refiner()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"refinador: {n_params} parametros, train={len(train)} val={len(val)}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)

    t0 = time.time()
    model.train()
    for step in range(args.steps):
        idx = rng.integers(0, len(train), args.batch)
        x = to_t(train[idx])
        flip = torch.rand(args.batch) < 0.5
        x = torch.where(flip.view(-1, 1, 1, 1), x.flip(-1), x)
        sig = torch.empty(args.batch).uniform_(0.02, 0.6)
        xn = x + sig.view(-1, 1, 1, 1) * torch.randn_like(x)
        x0 = xn - sig.view(-1, 1, 1, 1) * model(xn, sig)
        loss = F.mse_loss(x0, x)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 100 == 0:
            print(f"step {step} loss {loss.item():.5f} t={time.time()-t0:.0f}s", flush=True)

    rep = val_report(model, val)
    print("validação:", json.dumps(rep), flush=True)
    torch.save(model.state_dict(), os.path.join(args.out, "refiner.pt"))
    np.savez(os.path.join(args.out, "refiner_weights.npz"),
             **{k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()})
    with open(os.path.join(args.out, "refiner_log.json"), "w") as f:
        json.dump({"params": n_params, "args": vars(args), "val": rep}, f, indent=2)
    print("pronto", flush=True)


if __name__ == "__main__":
    main()
