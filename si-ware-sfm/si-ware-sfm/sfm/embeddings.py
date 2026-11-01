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
    """
    Extract feature embeddings from spectral data using the encoder.

    The mean of valid token representations is used to create
    one embedding vector for each spectrum.

    Returns:
        NumPy array of shape (len(idx), embedding_dimension).
    """

    # Set the encoder to evaluation mode.
    enc.eval()

    out = []
    dev = data.dev

    # Process spectra in batches to reduce memory consumption.
    for s in range(0, len(idx), bs):

        # Convert the current batch indices into a tensor on the selected device.
        b = torch.as_tensor(idx[s:s + bs], device=dev)

        # Extract spectral token representations using mixed precision if enabled.
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=data.use_amp):
            h = enc(data.X_t[b], data.M_t[b])

        # Apply mean pooling over valid tokens to obtain one embedding per spectrum.
        # Move the resulting embeddings to CPU and convert them to NumPy arrays.
        out.append(
            SpectralEncoder.pool(h.float(), data.M_t[b]).cpu().numpy()
        )

    # Combine all batches into one embedding matrix.
    return np.concatenate(out)


def replicate_top1(E, groups, metric="cosine"):
    """
    Evaluate replicate retrieval using nearest-neighbor search.

    Measures the fraction of spectra whose nearest neighbor
    belongs to the same replicate group.

    Higher values indicate better grouping of replicate spectra.
    """

    # Find the two nearest neighbors for every spectrum.
    # The first neighbor is the spectrum itself.
    nn_ = NearestNeighbors(n_neighbors=2, metric=metric).fit(E)
    _, ind = nn_.kneighbors(E)

    # Compare the group of the nearest non-self neighbor
    # with the original spectrum's group.
    return float((groups[ind[:, 1]] == groups).mean())


def make_random_encoder(data: DataBundle, cfg: Config):
    """
    Build an encoder with randomly initialized weights.

    This encoder serves as a baseline for comparison
    against the pre-trained encoder.
    """

    # Set a reproducible random seed.
    torch.manual_seed(cfg.seed + 1)

    # Build the encoder without pre-trained weights and set evaluation mode.
    return build_encoder(data, cfg).eval()


def run_representation_checks(data: DataBundle, cfg: Config, encoder, rand_encoder) -> SimpleNamespace:
    """
    Evaluate the quality of learned spectral representations.

    Includes:
    1. Replicate retrieval comparison.
    2. Comparison with a randomly initialized encoder.
    3. Comparison with raw spectral data.
    4. t-SNE and optional UMAP visualization.

    Labels are not used to construct the embeddings.
    """

    rng = data.rng

    # Get the unique replicate groups available in the validation set.
    val_groups = np.unique(data.inv[data.idx_val])

    # Limit the number of selected groups to 1500.
    n_g = min(1500, len(val_groups))

    # Randomly select replicate groups for evaluation.
    sel_groups = rng.choice(val_groups, n_g, replace=False)

    # Select all validation spectra belonging to the selected groups.
    idx_emb = data.idx_val[np.isin(data.inv[data.idx_val], sel_groups)]

    # Get the replicate group ID associated with each selected spectrum.
    grp_emb = data.inv[idx_emb]

    # Extract embeddings using the pre-trained encoder.
    E_pre = embed(encoder, data, idx_emb)

    # Extract embeddings using the randomly initialized encoder.
    E_rand = embed(rand_encoder, data, idx_emb)

    # Use the original absorbance spectra as a baseline representation.
    E_raw = data.X_all[idx_emb]

    # Create a comparison table for the three representations.
    res = pd.DataFrame({
        "representation": [
            "SFM (pre-trained)",
            "Random-init encoder",
            "Raw absorbance (257-D)"
        ],

        # Calculate replicate retrieval accuracy for each representation.
        "replicate top-1 retrieval": [
            replicate_top1(E_pre, grp_emb),
            replicate_top1(E_rand, grp_emb),
            replicate_top1(E_raw, grp_emb)
        ],
    })

    # Calculate a simple chance-level reference for retrieval performance.
    res["chance"] = 2 / (len(idx_emb) - 1)

    # Reduce the embedding dimensions using PCA before t-SNE.
    # This helps reduce computational complexity.
    Z = PCA(
        n_components=min(50, E_pre.shape[1]),
        random_state=0
    ).fit_transform(E_pre)

    # Select the t-SNE perplexity based on the number of samples.
    perplexity = min(40, max(5, (len(Z) - 1) // 3))

    # Apply t-SNE to project the embeddings into two dimensions.
    # This allows visual inspection of the learned representation.
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        random_state=0
    ).fit_transform(Z)

    # Store the t-SNE visualization results.
    embs = {"t-SNE": tsne}

    try:
        # UMAP is an optional dimensionality-reduction technique.
        # It provides another way to visualize the learned embeddings.
        import umap

        # Reduce embeddings to two dimensions using UMAP.
        embs["UMAP"] = umap.UMAP(
            n_components=2,
            n_neighbors=30,
            min_dist=0.1,
            random_state=0
        ).fit_transform(Z)

    except Exception as e:  # noqa: BLE001

        # Continue execution if UMAP is unavailable or fails.
        print("UMAP skipped:", type(e).__name__)

    # Return all evaluation results and visualization data.
    return SimpleNamespace(
        idx_emb=idx_emb,
        grp_emb=grp_emb,
        sel_groups=sel_groups,
        E_pre=E_pre,
        retrieval=res,
        tsne=tsne,
        embs=embs
    )