"""Step 5 - classical baselines: PLSR and physics-informed (Beer-Lambert) NNLS.

Both baselines are tuned on the SAME internal validation set and with the same selection rule as the SFM
(see ``metrics.selection_score``), and follow a parsimony rule: among settings whose validation score is within
``PARSIMONY`` of the best one, the simplest (fewest components / lowest polynomial degree) is kept.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import r2_score, roc_auc_score

from .config import Config
from .data import DataBundle
from .metrics import selection_score
from .preprocessing import to_absorbance

PARSIMONY = 0.005


def pick_parsimonious(scores: dict):
    """scores: {setting: validation score (higher = better)} -> simplest setting within PARSIMONY of the best."""
    best = max(scores.values())
    return min(k for k, v in scores.items() if v >= best - PARSIMONY)


# ============================== PLSR ==============================
class PLSRBaseline:
    """One multi-output PLS for detection + one PLS per gas for log10(ppm).
    The number of components is chosen on the internal validation set (grid in ``cfg.nc_grid``)."""

    def __init__(self, data: DataBundle, cfg: Config):
        self.data, self.nc_grid = data, sorted(cfg.nc_grid)

    def fit(self, idx_tr, idx_va):
        d, G = self.data, self.data.G
        Xtr, Ytr, Xva = d.X_all[idx_tr], d.PRES[idx_tr].astype(np.float32), d.X_all[idx_va]
        Yv = d.PRES[idx_va]

        # ---- detection: macro AUC on validation
        det_scores, det_models = {}, {}
        for nc in [n for n in self.nc_grid if n < min(len(idx_tr) - 1, Xtr.shape[1])]:
            m = PLSRegression(n_components=nc, scale=False).fit(Xtr, Ytr)
            s = m.predict(Xva)
            det_scores[nc] = np.nanmean([roc_auc_score(Yv[:, g], s[:, g]) if 0 < Yv[:, g].sum() < len(Yv) else np.nan
                                         for g in range(G)])
            det_models[nc] = m
        self.nc_det = pick_parsimonious(det_scores)
        self.det = det_models[self.nc_det]
        self.det_scores = det_scores

        # ---- concentration: one PLS per gas, validation R2 on present gases
        self.reg, self.nc_reg, self.reg_scores = [], [], []
        for g in range(G):
            ok_tr = d.PRES[idx_tr, g] & np.isfinite(d.LPPM[idx_tr, g]) & ~d.BELOW_LOD[idx_tr, g]
            ok_va = d.PRES[idx_va, g] & np.isfinite(d.LPPM[idx_va, g]) & ~d.BELOW_LOD[idx_va, g]
            if ok_tr.sum() < 40:
                const = float(np.nanmean(d.LPPM[idx_tr, g])) if np.isfinite(d.LPPM[idx_tr, g]).any() else 0.0
                self.reg.append(("const", const))
                self.nc_reg.append(0)
                self.reg_scores.append({})
                continue
            sc, mods = {}, {}
            for nc in [n for n in self.nc_grid if n < ok_tr.sum() - 1]:
                m = PLSRegression(n_components=nc, scale=False).fit(Xtr[ok_tr], d.LPPM[idx_tr, g][ok_tr])
                if ok_va.sum() >= 10:
                    sc[nc] = r2_score(d.LPPM[idx_va, g][ok_va], np.ravel(m.predict(Xva[ok_va])))
                else:                                   # too few validation samples: stay small
                    sc[nc] = -float(nc) * 1e-3
                mods[nc] = m
            best = pick_parsimonious(sc)
            self.reg.append(("pls", mods[best]))
            self.nc_reg.append(best)
            self.reg_scores.append(sc)
        return self

    def predict(self, Xn):
        s = self.det.predict(Xn)
        r = np.column_stack([np.ravel(m.predict(Xn)) if k == "pls" else np.full(len(Xn), m) for k, m in self.reg])
        return s, r


# ============================== Physics-informed NNLS ==============================
def baseline_basis(L: int, deg: int) -> np.ndarray:
    """Legendre polynomial basis (columns 0..deg) over the wavenumber axis (models baseline drift)."""
    return np.polynomial.legendre.legvander(np.linspace(-1, 1, L), deg).astype(np.float64)


def cubic_baseline_basis(L: int) -> np.ndarray:        # kept for backwards compatibility
    return baseline_basis(L, 3)


def modpoly(y: np.ndarray, B: np.ndarray, valid: np.ndarray, n_iter: int = 25) -> np.ndarray:
    """Iterative polynomial baseline (ModPoly): the fit is repeatedly capped by the data, so absorption peaks
    do not pull the baseline up. Used instead of subtracting a median, which pushes empty channels below 0."""
    yy, Bv = y.copy(), B[valid]
    fit = np.zeros_like(y)
    for _ in range(n_iter):
        c = np.linalg.lstsq(Bv, yy[valid], rcond=None)[0]
        fit = B @ c
        yy = np.where(valid, np.minimum(yy, fit), yy)
    return fit


def build_library(data: DataBundle, idx_lib, B=None, bin_w=0.25, lo_peak=0.03, hi_peak=0.5, min_n=15):
    """Reference absorbance per ppm for each gas, estimated from single-gas spectra in the near-linear regime.
    Each averaged spectrum is detrended with ModPoly and clipped at 0 (absorbance cannot be negative)."""
    G, L = data.G, data.L
    B = baseline_basis(L, 3) if B is None else B
    K = np.zeros((G, L), np.float32)
    info = []
    for g in range(G):
        rows = idx_lib[(data.NCOMP[idx_lib] == 1) & data.PRES[idx_lib, g]
                       & np.isfinite(data.LPPM[idx_lib, g]) & ~data.BELOW_LOD[idx_lib, g]]
        if len(rows) < 3 * min_n:
            info.append((data.GAS[g], len(rows), 0, np.nan))
            continue
        A = np.where(data.M_all[rows], to_absorbance(data.T_all[rows]), np.nan)
        lp = data.LPPM[rows, g]
        edges = np.arange(np.floor(lp.min()), np.ceil(lp.max()) + bin_w, bin_w)
        b = np.digitize(lp, edges)
        cand = []
        for k in np.unique(b):
            sel = b == k
            if sel.sum() < min_n:
                continue
            ab = np.nanmean(A[sel], 0)
            valid = np.isfinite(ab)
            ab0 = np.nan_to_num(ab)
            ab = np.where(valid, np.maximum(ab0 - modpoly(ab0, B, valid), 0.0), 0.0)
            cand.append(dict(peak=float(ab.max()), ppm=float((10 ** lp[sel]).mean()), n=int(sel.sum()), spec=ab))
        use = [c for c in cand if lo_peak <= c["peak"] <= hi_peak]
        if not use:
            use = sorted([c for c in cand if c["peak"] >= 0.01], key=lambda c: c["peak"])[:2]
        if not use:
            info.append((data.GAS[g], len(rows), 0, np.nan))
            continue
        w = np.array([c["n"] * c["ppm"] ** 2 for c in use])
        w = w / w.sum()
        K[g] = sum(wi * c["spec"] / c["ppm"] for wi, c in zip(w, use))
        info.append((data.GAS[g], len(rows), len(use), float(np.abs(K[g]).max() * 1000)))
    return K, pd.DataFrame(info, columns=["gas", "single_gas_spectra", "bins_used", "peak_A_at_1000ppm"]).set_index("gas")


def _phys_chunk(A, Mk, K, B):
    out = np.zeros((len(A), K.shape[0]), np.float32)
    for i in range(len(A)):
        v = Mk[i]
        Kv = K[:, v].T.astype(np.float64)
        sc = np.linalg.norm(Kv, axis=0)
        ok = sc > 1e-9
        if not ok.any():
            continue
        D = np.hstack([Kv[:, ok] / sc[ok], B[v], -B[v]])
        try:
            coef, _ = nnls(D, A[i, v].astype(np.float64), maxiter=600)
        except Exception:  # noqa: BLE001
            continue
        c = np.zeros(K.shape[0])
        c[ok] = coef[:ok.sum()] / sc[ok]
        out[i] = c
    return out


def physics_fit(T, Mk, K, B, chunk=500):
    """Estimated ppm (S, G): joint NNLS fit of all gases + polynomial baseline, valid channels only."""
    A = to_absorbance(np.where(Mk, T, 1.0))
    try:
        from joblib import Parallel, delayed
        parts = Parallel(n_jobs=-1)(delayed(_phys_chunk)(A[s:s + chunk], Mk[s:s + chunk], K, B)
                                    for s in range(0, len(A), chunk))
    except Exception:  # noqa: BLE001
        parts = [_phys_chunk(A[s:s + chunk], Mk[s:s + chunk], K, B) for s in range(0, len(A), chunk)]
    return np.concatenate(parts)


def nnls_to_logppm(c: np.ndarray, data: DataBundle) -> np.ndarray:
    """NNLS ppm -> log10 ppm, floored at the lowest concentration of the calibrated range (not an arbitrary 1e-3)."""
    return np.minimum(np.log10(np.maximum(c, 10.0 ** data.LPPM_LO)), data.LPPM_HI)


def tune_nnls_degree(data: DataBundle, cfg: Config, idx_lib, idx_va):
    """Pick the baseline polynomial degree on the internal validation set (a flexible baseline can absorb gas
    peaks; too rigid a baseline cannot follow the drift). Returns (degree, K, B, search DataFrame, library info)."""
    rows, scores, store = [], {}, {}
    for deg in sorted(cfg.poly_grid):
        B = baseline_basis(data.L, deg)
        K, info_ = build_library(data, idx_lib, B=B)
        c = physics_fit(data.T_all[idx_va], data.M_all[idx_va], K, B)
        sc = selection_score(c, nnls_to_logppm(c, data), idx_va, data)
        scores[deg] = sc
        store[deg] = (K, B, info_)
        rows.append(dict(poly_degree=deg, val_score=sc))
    best = pick_parsimonious(scores)
    return best, store[best][0], store[best][1], pd.DataFrame(rows), store[best][2]
