"""Shared evaluation utilities - every method is scored by exactly the same functions."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, mean_absolute_error, r2_score, roc_auc_score

from .data import DataBundle


def tune_thresholds(score, idx, data: DataBundle):
    """Per-gas threshold maximising F1 on ``idx`` (score: (len(idx), G)).
    Works for probabilities and for ppm estimates."""
    Y = data.PRES[idx]
    thr = np.zeros(data.G)
    for g in range(data.G):
        if Y[:, g].sum() == 0:
            thr[g] = np.inf if score.max() <= 1 else score[:, g].max() * 2
            continue
        cand = np.unique(np.quantile(score[:, g], np.linspace(0.02, 0.98, 97)))
        f1s = [f1_score(Y[:, g], score[:, g] >= c, zero_division=0) for c in cand]
        thr[g] = cand[int(np.argmax(f1s))]
    return thr


def evaluate(score, logppm, idx, thr, data: DataBundle):
    """score/logppm: (len(idx), G). Returns (per-gas DataFrame, summary dict)."""
    Y = data.PRES[idx]
    rows = []
    for g in range(data.G):
        yt, ys = Y[:, g], score[:, g]
        f1 = f1_score(yt, ys >= thr[g], zero_division=0)
        try:
            auc = roc_auc_score(yt, ys) if 0 < yt.sum() < len(yt) else np.nan
        except ValueError:
            auc = np.nan
        sel = yt & np.isfinite(data.LPPM[idx, g]) & ~data.BELOW_LOD[idx, g]
        if sel.sum() >= 10:
            t, p = data.LPPM[idx, g][sel], logppm[sel, g]
            r2, mae_ = r2_score(t, p), mean_absolute_error(t, p)
            mre = float(np.median(np.abs(10 ** p - 10 ** t) / 10 ** t) * 100)
            w2 = float(np.mean(np.abs(p - t) <= np.log10(2)) * 100)     # share of estimates within a factor of 2
        else:
            r2 = mae_ = mre = w2 = np.nan
        rows.append(dict(gas=data.GAS[g], n_present=int(yt.sum()), F1=f1, AUC=auc,
                         R2_log=r2, MAE_log10=mae_, MedRelErr_pct=mre, Within2x_pct=w2))
    df = pd.DataFrame(rows).set_index("gas")
    return df, dict(macro_F1=float(df.F1.mean()), macro_AUC=float(df.AUC.mean()), mean_R2=float(df.R2_log.mean()),
                    mean_MAE_log10=float(df.MAE_log10.mean()), median_rel_err_pct=float(df.MedRelErr_pct.median()),
                    mean_within2x=float(df.Within2x_pct.mean()))


def selection_score(score, logppm, idx, data: DataBundle) -> float:
    """Single threshold-free number used ONLY for hyper-parameter selection (never for reporting):
    macro detection AUC minus mean MAE of log10(ppm). Both terms are dimensionless and O(1),
    so the two goals (detect, quantify) get equal weight."""
    Y = data.PRES[idx]
    aucs, maes = [], []
    for g in range(data.G):
        if 0 < Y[:, g].sum() < len(Y):
            aucs.append(roc_auc_score(Y[:, g], score[:, g]))
        sel = Y[:, g] & np.isfinite(data.LPPM[idx, g]) & ~data.BELOW_LOD[idx, g]
        if sel.sum() >= 5:
            maes.append(np.mean(np.abs(logppm[sel, g] - data.LPPM[idx, g][sel])))
    return float(np.mean(aucs) - np.mean(maes))
