"""Representation-quality checks (no labels used to build the embedding)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors

from .config import Config
from .data import DataBundle
from .model import SpectralEncoder, build_encoder


@torch.no_grad()
def embed(enc, data: DataBundle, idx, bs=1024):
    """Mean of valid token outputs -> (len(idx), d) embedding."""
    enc.eval()
    out = []
    dev = data.dev
    for s in range(0, len(idx), bs):
        b = torch.as_tensor(idx[s:s + bs], device=dev)
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=data.use_amp):
            h = enc(data.X_t[b], data.M_t[b])
        out.append(SpectralEncoder.pool(h.float(), data.M_t[b]).cpu().numpy())
    return np.concatenate(out)


def replicate_top1(E, groups, metric="cosine"):
    """Fraction of spectra whose nearest neighbour is one of their own replicates."""
    nn_ = NearestNeighbors(n_neighbors=2, metric=metric).fit(E)
    _, ind = nn_.kneighbors(E)
    return float((groups[ind[:, 1]] == groups).mean())


def make_random_encoder(data: DataBundle, cfg: Config):
    torch.manual_seed(cfg.seed + 1)
    return build_encoder(data, cfg).eval()


def run_representation_checks(data: DataBundle, cfg: Config, encoder, rand_encoder) -> SimpleNamespace:
    """Replicate-retrieval table + t-SNE of the pre-trained embeddings."""
    rng = data.rng
    val_groups = np.unique(data.inv[data.idx_val])
    n_g = min(1500, len(val_groups))
    sel_groups = rng.choice(val_groups, n_g, replace=False)
    idx_emb = data.idx_val[np.isin(data.inv[data.idx_val], sel_groups)]
    grp_emb = data.inv[idx_emb]

    E_pre = embed(encoder, data, idx_emb)
    E_rand = embed(rand_encoder, data, idx_emb)
    E_raw = data.X_all[idx_emb]

    res = pd.DataFrame({
        "representation": ["SFM (pre-trained)", "Random-init encoder", "Raw absorbance (257-D)"],
        "replicate top-1 retrieval": [replicate_top1(E_pre, grp_emb), replicate_top1(E_rand, grp_emb),
                                      replicate_top1(E_raw, grp_emb)],
    })
    res["chance"] = 2 / (len(idx_emb) - 1)

    Z = PCA(n_components=min(50, E_pre.shape[1]), random_state=0).fit_transform(E_pre)
    perplexity = min(40, max(5, (len(Z) - 1) // 3))
    tsne = TSNE(n_components=2, perplexity=perplexity, init="pca", learning_rate="auto",
                random_state=0).fit_transform(Z)

    embs = {"t-SNE": tsne}
    try:  # UMAP is optional
        import umap
        embs["UMAP"] = umap.UMAP(n_components=2, n_neighbors=30, min_dist=0.1, random_state=0).fit_transform(Z)
    except Exception as e:  # noqa: BLE001
        print("UMAP skipped:", type(e).__name__)

    return SimpleNamespace(idx_emb=idx_emb, grp_emb=grp_emb, sel_groups=sel_groups,
                           E_pre=E_pre, retrieval=res, tsne=tsne, embs=embs)
