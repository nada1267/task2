"""Degradation toolbox: x-shift/stretch -> multiplicative baseline drift -> additive Gaussian noise.

Distortions are applied to the RAW transmission (before absorbance / normalisation).
Placeholders (invalid channels) stay at 1.
"""
from __future__ import annotations

import numpy as np


def degrade(T, Mk, WN, drift=0.0, snr=None, shift=0.0, seed=0):
    """drift: max relative baseline amplitude | snr: signal-to-noise ratio (None = unchanged)
    | shift: max |x-shift| in cm^-1."""
    L = T.shape[1]
    LEG = np.polynomial.legendre.legvander(np.linspace(-1, 1, L), 4)
    XAX = np.linspace(-1, 1, L)
    r = np.random.default_rng(seed)
    S = len(T)
    Tn = T.astype(np.float64).copy()
    if shift > 0:                                   # x-axis shift + small stretch (per spectrum)
        d = r.uniform(-shift, shift, S)
        st = r.uniform(-1, 1, S) * shift / 4000.0
        src = (WN[None, :] - d[:, None]) / (1 + st[:, None])
        pos = np.clip((src - WN[0]) / (WN[1] - WN[0]), 0, L - 1 - 1e-9)
        i0 = np.floor(pos).astype(int)
        fr = pos - i0
        rows = np.arange(S)[:, None]
        Tn = Tn[rows, i0] * (1 - fr) + Tn[rows, i0 + 1] * fr
    if drift > 0:                                   # smooth multiplicative baseline drift
        coef = r.normal(size=(S, 5)) / (np.arange(5) + 1.0)
        shape = coef @ LEG.T
        shape = shape / np.abs(shape).max(1, keepdims=True)
        f = r.uniform(0.5, 1.5, (S, 1))
        ph = r.uniform(0, 2 * np.pi, (S, 1))
        wave = np.sin(np.pi * f * (XAX[None, :] + 1) + ph)
        curve = 0.7 * shape + 0.3 * wave
        curve = curve / np.abs(curve).max(1, keepdims=True) * r.uniform(0.6, 1.0, (S, 1)) * r.choice([-1, 1], (S, 1))
        Tn = Tn * (1 + drift * curve)
    if snr is not None and np.isfinite(snr):
        Tn = Tn + r.normal(size=Tn.shape) / snr
    Tn = np.where(Mk, Tn, 1.0)
    return Tn.astype(np.float32)
