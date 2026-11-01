"""Transmission -> normalised absorbance (Beer-Lambert)."""
from __future__ import annotations

import numpy as np


def to_absorbance(T: np.ndarray) -> np.ndarray:
    return -np.log(np.clip(T, 1e-3, None)).astype(np.float32)


class Preproc:
    """Fit on TRAIN spectra only; transform = (A - channel mean) / global std, invalid -> 0."""

    def fit(self, T, M, max_n: int = 40000):
        sel = np.random.default_rng(0).choice(len(T), size=min(max_n, len(T)), replace=False)
        A = to_absorbance(T[sel])
        A = np.where(M[sel], A, np.nan)
        self.mu = np.nan_to_num(np.nanmean(A, 0).astype(np.float32))
        self.sd = float(np.nanstd(A - self.mu))
        return self

    def __call__(self, T, M):
        A = (to_absorbance(T) - self.mu) / self.sd
        A = np.clip(A, -20, 20)
        A[~M] = 0.0
        return A.astype(np.float32)
