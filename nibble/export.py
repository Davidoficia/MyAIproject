"""Exporta os pesos do modelo PyTorch para .npz em float32 (nomes = state_dict)."""
import numpy as np


def export_npz(model, path):
    arrs = {
        name: p.detach().cpu().numpy().astype(np.float32)
        for name, p in model.state_dict().items()
    }
    np.savez(path, **arrs)
