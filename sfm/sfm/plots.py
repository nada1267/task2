"""All matplotlib figures (saved as PNG into <out>/figs)."""
from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .benchmark import SCEN, SWEEPS, TRAIN_RANGE
from .config import Config
from .data import DataBundle
from .degrade import degrade
from .utils import savefig


def plot_pretraining_curves(cfg: Config, history):
    if not history:
        return
    h = pd.DataFrame(history)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(h.epoch, h.train_huber, label="train (random masks)")
    ax[0].plot(h.epoch, h.val_huber, label="validation (fixed masks)")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("Huber loss on masked channels")
    ax[0].set_title("Masked spectral autoencoder: loss"); ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].plot(h.epoch, h.val_r2_masked, color="C2")
    ax[1].set_xlabel("epoch"); ax[1].set_ylabel("R² on masked channels")
    ax[1].set_title("Reconstruction R² (0 = predicting the channel mean)"); ax[1].grid(alpha=.3)
    savefig(cfg, "step3_pretraining_curves")


def plot_reconstruction(cfg: Config, data: DataBundle, pick, recon):
    xs, ps, ms, vs = recon
    WN = data.WN
    # undo the normalisation: the model works on z-scored absorbance (negative = "below the channel mean");
    # the figure shows physical absorbance A = -ln(T) so it can be read directly
    xs = xs * data.pp.sd + data.pp.mu[None, :]
    ps = ps * data.pp.sd + data.pp.mu[None, :]
    fig, axes = plt.subplots(len(pick), 1, figsize=(12, 3.0 * len(pick)), sharex=True)
    axes = np.atleast_1d(axes)
    for a, i, x, p, m, v in zip(axes, pick, xs, ps, ms, vs):
        a.plot(WN[v], x[v], color="k", lw=1.2, label="original absorbance")
        a.plot(WN[m], p[m], ".", color="tab:red", ms=4, label="reconstruction of hidden channels")
        for j in np.flatnonzero(m):
            a.axvspan(WN[j] - 10, WN[j] + 10, color="tab:orange", alpha=.15, lw=0)
        present = [data.GAS[g] for g in np.flatnonzero(data.PRES[i])]
        a.set_title(f"spectrum #{i} | N = {data.NCOMP[i]} | gases: {', '.join(present) if present else 'none'}", fontsize=10)
        a.grid(alpha=.25)
    axes[0].legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("Wavenumber (cm$^{-1}$)")
    for a in axes:
        a.set_ylabel("Absorbance  −ln(T)")
    savefig(cfg, "step3_reconstruction_examples")


def plot_tsne(cfg: Config, data: DataBundle, rep):
    GAS, LPPM, NCOMP = data.GAS, data.LPPM, data.NCOMP
    co2 = GAS.index("CO2") if "CO2" in GAS else 0
    h2o = GAS.index("H2O") if "H2O" in GAS else 1
    tsne, idx_emb, grp_emb = rep.tsne, rep.idx_emb, rep.grp_emb
    fig, ax = plt.subplots(2, 2, figsize=(13, 11))
    nc = np.clip(NCOMP[idx_emb], 0, 5)
    sc0 = ax[0, 0].scatter(*tsne.T, c=nc, cmap="viridis", s=5)
    ax[0, 0].set_title("Coloured by mixture size N (5 = N ≥ 5)")
    plt.colorbar(sc0, ax=ax[0, 0])
    for a, g, ttl in [(ax[0, 1], co2, GAS[co2]), (ax[1, 0], h2o, GAS[h2o])]:
        c = LPPM[idx_emb, g]
        absent = ~np.isfinite(c)
        a.scatter(*tsne[absent].T, c="lightgrey", s=4, label="gas absent / no ppm label")
        s_ = a.scatter(*tsne[~absent].T, c=c[~absent], cmap="plasma", s=5)
        plt.colorbar(s_, ax=a, label="log10 ppm")
        a.set_title(f"Coloured by {ttl} concentration"); a.legend(loc="lower right", fontsize=8)
    n_show = min(25, len(rep.sel_groups))
    show_g = data.rng.choice(rep.sel_groups, n_show, replace=False)
    ax[1, 1].scatter(*tsne.T, c="lightgrey", s=3)
    cmap = plt.get_cmap("tab20")
    for k, gg in enumerate(show_g):
        pts = tsne[grp_emb == gg]
        ax[1, 1].scatter(*pts.T, color=cmap(k % 20), s=40, edgecolor="k", linewidth=.5)
    ax[1, 1].set_title(f"{n_show} random groups (3 replicates each, same colour)")
    for a in ax.ravel():
        a.set_xticks([]); a.set_yticks([])
    plt.suptitle("Step 3 – t-SNE of self-supervised embeddings (labels used only for colouring)", y=1.0)
    savefig(cfg, "step3_tsne_embeddings")


def plot_head_comparison(cfg: Config, res4):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    res4[["macro_F1"]].plot.barh(ax=ax[0], legend=False, color="C0"); ax[0].set_title("Detection macro-F1 (higher = better)"); ax[0].set_xlim(0, 1)
    res4[["mean_within2x"]].plot.barh(ax=ax[1], legend=False, color="C2"); ax[1].set_title("Estimates within a factor of 2 (%)")
    ax[1].set_xlim(0, 100)
    res4[["mean_MAE_log10"]].plot.barh(ax=ax[2], legend=False, color="C3"); ax[2].set_title("Mean MAE of log10(ppm) (lower = better)")
    for a in ax:
        a.set_ylabel(""); a.grid(alpha=.3)
    for a in ax[1:]:
        a.set_yticklabels([])
    savefig(cfg, "step4_pretrained_vs_random")


def plot_pred_vs_true(cfg: Config, data: DataBundle, per_gas_main, idx_eval, rt):
    G = data.G
    ncol = 6
    nrow = math.ceil(G / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.1 * ncol, 3.1 * nrow))
    axes = axes.ravel()
    for g in range(G):
        sel = data.PRES[idx_eval, g] & np.isfinite(data.LPPM[idx_eval, g]) & ~data.BELOW_LOD[idx_eval, g]
        a = axes[g]
        if sel.sum() > 0:
            a.scatter(data.LPPM[idx_eval, g][sel], rt[sel, g], s=3, alpha=.35)
            lo, hi = data.LPPM[idx_eval, g][sel].min(), data.LPPM[idx_eval, g][sel].max()
            a.plot([lo, hi], [lo, hi], "r--", lw=1)
        a.set_title(f"{data.GAS[g]} (MAE={per_gas_main.MAE_log10.iloc[g]:.2f})", fontsize=9); a.grid(alpha=.3)
    for a in axes[G:]:
        a.axis("off")
    fig.supxlabel("true log10(ppm)"); fig.supylabel("predicted log10(ppm)")
    savefig(cfg, "step4_pred_vs_true")


def plot_label_curve(cfg: Config, curve):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for nm, d in curve.groupby("backbone"):
        ax[0].plot(d.fraction * 100, d.macro_F1, "o-", label=nm)
        ax[1].plot(d.fraction * 100, d.mean_within2x, "o-", label=nm)
    for a, t in zip(ax, ["Detection macro-F1", "Estimates within a factor of 2 (%)"]):
        a.set_xscale("log"); a.set_xlabel("% of train groups labelled"); a.set_title(t); a.grid(alpha=.3); a.legend()
    savefig(cfg, "step4_label_fraction_curve")


def plot_degradation_examples(cfg: Config, data: DataBundle, idx_eval):
    i0 = idx_eval[0]
    demo = {"clean": dict(), "drift 0.05": dict(drift=0.05), "drift 0.20": dict(drift=0.2),
            "SNR 100": dict(snr=100), "SNR 30": dict(snr=30), "shift ±20 cm⁻¹": dict(shift=20)}
    fig, axes = plt.subplots(2, 3, figsize=(15, 6), sharex=True, sharey=True)
    for a, (nm, kw) in zip(axes.ravel(), demo.items()):
        a.plot(data.WN, data.T_all[i0], color="0.7", lw=1, label="original")
        a.plot(data.WN, degrade(data.T_all[i0][None], data.M_all[i0][None], data.WN, seed=3, **kw)[0],
               lw=1, color="C3", label=nm)
        a.set_title(nm); a.grid(alpha=.3)
    axes[0, 0].legend(fontsize=8)
    fig.supxlabel("Wavenumber (cm$^{-1}$)"); fig.supylabel("Transmission")
    savefig(cfg, "step5_degradation_examples")


def plot_clean_per_gas(cfg: Config, data: DataBundle, clean_tabs, methods):
    G = data.G
    fig, ax = plt.subplots(1, 2, figsize=(15, 4))
    w, xg = 0.27, np.arange(G)
    for j, k in enumerate(methods):
        ax[0].bar(xg + (j - 1) * w, clean_tabs[k].F1.values, w, label=k)
        ax[1].bar(xg + (j - 1) * w, clean_tabs[k].Within2x_pct.fillna(0).values, w, label=k)
    for a, t in zip(ax, ["Detection F1 per gas (clean test)", "Estimates within a factor of 2 per gas (%, clean test)"]):
        a.set_xticks(xg); a.set_xticklabels(data.GAS, rotation=45); a.set_title(t); a.grid(alpha=.3, axis="y")
    ax[0].legend(fontsize=8)
    ax[1].set_ylim(0, 100)
    savefig(cfg, "step5_clean_per_gas")


def plot_scenario_bars(cfg: Config, bench, methods):
    fig, ax = plt.subplots(1, 3, figsize=(18, 4.5))
    sub = bench[bench.subset == "all"]
    xs, w = np.arange(len(SCEN)), 0.27
    for a, (met, ttl) in zip(ax, [("macro_F1", "Detection macro-F1  ↑"), ("mean_within2x", "Estimates within a factor of 2 (%)  ↑"),
                                  ("mean_MAE_log10", "Mean MAE of log10(ppm)  ↓")]):
        for j, k in enumerate(methods):
            v = sub[sub.method == k].set_index("scenario").reindex(list(SCEN))[met].values
            a.bar(xs + (j - 1) * w, v, w, label=k)
        a.set_xticks(xs); a.set_xticklabels(list(SCEN), rotation=30, ha="right"); a.set_title(ttl); a.grid(alpha=.3, axis="y")
    ax[0].legend(fontsize=8)
    savefig(cfg, "step5_scenarios_bars")


def plot_sweeps(cfg: Config, sweep, methods):
    fig, axes = plt.subplots(2, 3, figsize=(17, 8))
    for c, sname in enumerate(SWEEPS):
        d = sweep[sweep.sweep == sname]
        for r_, (met, lab) in enumerate([("macro_F1", "Detection macro-F1"), ("mean_within2x", "Within a factor of 2 (%)")]):
            a = axes[r_, c]
            for k in methods:
                dd = d[d.method == k].sort_values("order")
                a.plot(dd.order, dd[met], "o-", label=k)
            lo_, hi_ = TRAIN_RANGE[sname]
            a.axvspan(lo_ - .3, hi_ + .3, color="grey", alpha=.15, label="≈ training range")
            a.set_xticks(range(len(SWEEPS[sname][1]))); a.set_xticklabels([str(x) for x in SWEEPS[sname][1]])
            a.set_xlabel(sname); a.set_ylabel(lab); a.grid(alpha=.3)
    axes[0, 0].legend(fontsize=8)
    savefig(cfg, "step5_robustness_sweeps")


def plot_by_mixture_size(cfg: Config, byN, methods):
    fig, ax = plt.subplots(1, 3, figsize=(18, 4.5))
    for a, scen in zip(ax, ["Clean", "Degraded (drift+noise)", "Combined severe"]):
        d = byN[byN.scenario == scen]
        for k in methods:
            dd = d[d.method == k]
            a.plot(dd.N_bin, dd.macro_F1, "o-", label=k)
        a.set_title(f"Macro-F1 by mixture size - {scen}"); a.grid(alpha=.3); a.set_ylim(0, 1.02)
    ax[0].legend(fontsize=8)
    savefig(cfg, "step5_by_mixture_size")


def plot_heatmap_degraded(cfg: Config, data: DataBundle, tabs_scen, methods):
    heat = pd.DataFrame({k: tabs_scen["Degraded (drift+noise)"][k].F1 for k in methods})
    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(heat.values, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(methods))); ax.set_xticklabels(methods, rotation=20, ha="right")
    ax.set_yticks(range(data.G)); ax.set_yticklabels(data.GAS)
    for i in range(data.G):
        for j in range(len(methods)):
            ax.text(j, i, f"{heat.values[i, j]:.2f}", ha="center", va="center",
                    color="w" if heat.values[i, j] < .6 else "k", fontsize=8)
    plt.colorbar(im, label="F1")
    ax.set_title("Per-gas detection F1 - degraded scenario")
    savefig(cfg, "step5_per_gas_heatmap_degraded")
