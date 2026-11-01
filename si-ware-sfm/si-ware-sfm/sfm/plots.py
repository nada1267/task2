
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


# ============================================================
# Step 3: Pretraining visualization
# ============================================================

def plot_pretraining_curves(cfg: Config, history):
    # Stop if no training history is available.
    if not history:
        return

    # Convert the training history into a DataFrame for plotting.
    h = pd.DataFrame(history)

    # Create two side-by-side plots.
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))

    # Plot training and validation reconstruction losses across epochs.
    ax[0].plot(h.epoch, h.train_huber, label="train (random masks)")
    ax[0].plot(h.epoch, h.val_huber, label="validation (fixed masks)")
    ax[0].set_xlabel("epoch")
    ax[0].set_ylabel("Huber loss on masked channels")
    ax[0].set_title("Masked spectral autoencoder: loss")
    ax[0].legend()
    ax[0].grid(alpha=.3)

    # Plot the validation R² score for reconstructing masked channels.
    ax[1].plot(h.epoch, h.val_r2_masked, color="C2")
    ax[1].set_xlabel("epoch")
    ax[1].set_ylabel("R² on masked channels")
    ax[1].set_title("Reconstruction R² (0 = predicting the channel mean)")
    ax[1].grid(alpha=.3)

    # Save the figure in the configured output figures directory.
    savefig(cfg, "step3_pretraining_curves")


def plot_reconstruction(cfg: Config, data: DataBundle, pick, recon):
    # Unpack original spectra, reconstructed predictions, masks, and valid-channel masks.
    xs, ps, ms, vs = recon

    # Get the wavenumber values corresponding to spectral channels.
    WN = data.WN

    # Create one subplot for each selected spectrum.
    fig, axes = plt.subplots(len(pick), 1, figsize=(12, 3.0 * len(pick)), sharex=True)
    axes = np.atleast_1d(axes)

    # Plot the original spectrum and reconstructed hidden channels.
    for a, i, x, p, m, v in zip(axes, pick, xs, ps, ms, vs):

        # Show the original normalized absorbance values on valid channels.
        a.plot(WN[v], x[v], color="k", lw=1.2,
               label="original (normalised absorbance)")

        # Show the reconstructed values only at masked channels.
        a.plot(WN[m], p[m], ".", color="tab:red", ms=4,
               label="reconstruction of hidden channels")

        # Highlight the wavelength regions corresponding to masked channels.
        for j in np.flatnonzero(m):
            a.axvspan(WN[j] - 10, WN[j] + 10,
                      color="tab:orange", alpha=.15, lw=0)

        # Identify the gases present in the current spectrum.
        present = [data.GAS[g] for g in np.flatnonzero(data.PRES[i])]

        # Add the spectrum index, mixture size, and present gases to the title.
        a.set_title(
            f"spectrum #{i} | N = {data.NCOMP[i]} | gases: "
            f"{', '.join(present) if present else 'none'}",
            fontsize=10
        )
        a.grid(alpha=.25)

    # Add a legend to the first subplot.
    axes[0].legend(loc="upper right", fontsize=8)

    # Label the shared x-axis.
    axes[-1].set_xlabel("Wavenumber (cm$^{-1}$)")

    # Save the reconstruction examples figure.
    savefig(cfg, "step3_reconstruction_examples")


def plot_tsne(cfg: Config, data: DataBundle, rep):
    # Retrieve gas names, log10 concentration labels, and mixture sizes.
    GAS, LPPM, NCOMP = data.GAS, data.LPPM, data.NCOMP

    # Find the CO2 and H2O column indices, using fallback indices if unavailable.
    co2 = GAS.index("CO2") if "CO2" in GAS else 0
    h2o = GAS.index("H2O") if "H2O" in GAS else 1

    # Retrieve t-SNE coordinates and the corresponding sample/group indices.
    tsne, idx_emb, grp_emb = rep.tsne, rep.idx_emb, rep.grp_emb

    # Create a 2x2 grid of t-SNE visualizations.
    fig, ax = plt.subplots(2, 2, figsize=(13, 11))

    # Plot embeddings colored by the number of gases in each mixture.
    # Values are clipped at 5 so mixtures with 5 or more gases share one color.
    nc = np.clip(NCOMP[idx_emb], 0, 5)
    sc0 = ax[0, 0].scatter(*tsne.T, c=nc, cmap="viridis", s=5)
    ax[0, 0].set_title("Coloured by mixture size N (5 = N ≥ 5)")
    plt.colorbar(sc0, ax=ax[0, 0])

    # Plot embeddings colored by CO2 and H2O concentrations.
    for a, g, ttl in [
        (ax[0, 1], co2, GAS[co2]),
        (ax[1, 0], h2o, GAS[h2o])
    ]:
        c = LPPM[idx_emb, g]

        # Identify samples without a valid concentration label.
        absent = ~np.isfinite(c)

        # Display samples with missing labels in grey.
        a.scatter(*tsne[absent].T, c="lightgrey", s=4,
                  label="gas absent / no ppm label")

        # Color the remaining samples according to their log10 concentration.
        s_ = a.scatter(*tsne[~absent].T, c=c[~absent],
                       cmap="plasma", s=5)

        # Add a colorbar showing the concentration scale.
        plt.colorbar(s_, ax=a, label="log10 ppm")
        a.set_title(f"Coloured by {ttl} concentration")
        a.legend(loc="lower right", fontsize=8)

    # Randomly select up to 25 replicate groups for visualization.
    n_show = min(25, len(rep.sel_groups))
    show_g = data.rng.choice(rep.sel_groups, n_show, replace=False)

    # Display all embeddings in grey as the background.
    ax[1, 1].scatter(*tsne.T, c="lightgrey", s=3)

    # Assign colors to the selected replicate groups.
    cmap = plt.get_cmap("tab20")

    # Plot samples from the same replicate group using the same color.
    for k, gg in enumerate(show_g):
        pts = tsne[grp_emb == gg]
        ax[1, 1].scatter(
            *pts.T,
            color=cmap(k % 20),
            s=40,
            edgecolor="k",
            linewidth=.5
        )

    # Add a title describing the selected replicate groups.
    ax[1, 1].set_title(
        f"{n_show} random groups (3 replicates each, same colour)"
    )

    # Hide axis tick labels because the t-SNE coordinates are mainly visual.
    for a in ax.ravel():
        a.set_xticks([])
        a.set_yticks([])

    # Add the overall figure title.
    plt.suptitle(
        "Step 3 – t-SNE of self-supervised embeddings "
        "(labels used only for colouring)",
        y=1.0
    )

    # Save the t-SNE visualization.
    savefig(cfg, "step3_tsne_embeddings")


# ============================================================
# Step 4: Prediction head evaluation
# ============================================================

def plot_head_comparison(cfg: Config, res4):
    # Create three plots to compare prediction performance.
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))

    # Compare detection performance using macro-F1.
    res4[["macro_F1"]].plot.barh(ax=ax[0], legend=False, color="C0")
    ax[0].set_title("Detection macro-F1 (higher = better)")
    ax[0].set_xlim(0, 1)

    # Compare concentration prediction performance using mean R².
    res4[["mean_R2"]].plot.barh(ax=ax[1], legend=False, color="C2")
    ax[1].set_title("Mean R² of log10(ppm)")
    ax[1].set_xlim(min(0, res4.mean_R2.min()), 1)

    # Compare concentration prediction errors using mean MAE.
    res4[["mean_MAE_log10"]].plot.barh(
        ax=ax[2], legend=False, color="C3"
    )
    ax[2].set_title("Mean MAE of log10(ppm) (lower = better)")

    # Apply common grid and axis formatting.
    for a in ax:
        a.set_ylabel("")
        a.grid(alpha=.3)

    # Hide repeated y-axis labels in the second and third plots.
    for a in ax[1:]:
        a.set_yticklabels([])

    # Save the pretrained-versus-random comparison figure.
    savefig(cfg, "step4_pretrained_vs_random")


def plot_pred_vs_true(cfg: Config, data: DataBundle, per_gas_main, idx_eval, rt):
    # Get the total number of gases.
    G = data.G

    # Arrange the gas-specific plots into six columns.
    ncol = 6
    nrow = math.ceil(G / ncol)

    # Create one subplot for each gas.
    fig, axes = plt.subplots(
        nrow, ncol,
        figsize=(3.1 * ncol, 3.1 * nrow)
    )
    axes = axes.ravel()

    # Generate a true-versus-predicted concentration plot for every gas.
    for g in range(G):

        # Keep samples where the gas is present, its concentration is valid,
        # and the sample is not below the detection limit.
        sel = (
            data.PRES[idx_eval, g]
            & np.isfinite(data.LPPM[idx_eval, g])
            & ~data.BELOW_LOD[idx_eval, g]
        )

        a = axes[g]

        # Plot true and predicted log10(ppm) values when valid samples exist.
        if sel.sum() > 0:
            a.scatter(
                data.LPPM[idx_eval, g][sel],
                rt[sel, g],
                s=3,
                alpha=.35
            )

            # Calculate the range used to draw the ideal prediction line.
            lo, hi = (
                data.LPPM[idx_eval, g][sel].min(),
                data.LPPM[idx_eval, g][sel].max()
            )

            # The diagonal line represents perfect predictions.
            a.plot([lo, hi], [lo, hi], "r--", lw=1)

        # Display the gas name and its R² score.
        a.set_title(
            f"{data.GAS[g]} (R²={per_gas_main.R2_log.iloc[g]:.2f})",
            fontsize=9
        )
        a.grid(alpha=.3)

    # Hide unused subplots if the number of gases is not a multiple of six.
    for a in axes[G:]:
        a.axis("off")

    # Add shared axis labels.
    fig.supxlabel("true log10(ppm)")
    fig.supylabel("predicted log10(ppm)")

    # Save the true-versus-predicted plots.
    savefig(cfg, "step4_pred_vs_true")


def plot_label_curve(cfg: Config, curve):
    # Create separate plots for detection and concentration prediction.
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))

    # Group results by backbone to compare different encoder configurations.
    for nm, d in curve.groupby("backbone"):

        # Plot detection performance against the percentage of labeled data.
        ax[0].plot(
            d.fraction * 100,
            d.macro_F1,
            "o-",
            label=nm
        )

        # Plot concentration prediction performance against labeled data.
        ax[1].plot(
            d.fraction * 100,
            d.mean_R2,
            "o-",
            label=nm
        )

    # Apply logarithmic x-axis scaling and common plot formatting.
    for a, t in zip(
        ax,
        ["Detection macro-F1", "Mean R² (log10 ppm)"]
    ):
        a.set_xscale("log")
        a.set_xlabel("% of train groups labelled")
        a.set_title(t)
        a.grid(alpha=.3)
        a.legend()

    # Save the label-efficiency comparison figure.
    savefig(cfg, "step4_label_fraction_curve")


# ============================================================
# Step 5: Benchmarking and robustness visualization
# ============================================================

def plot_degradation_examples(cfg: Config, data: DataBundle, idx_eval):
    # Select the first evaluation sample as the demonstration spectrum.
    i0 = idx_eval[0]

    # Define the original spectrum and different degradation conditions.
    demo = {
        "clean": dict(),
        "drift 0.05": dict(drift=0.05),
        "drift 0.20": dict(drift=0.2),
        "SNR 100": dict(snr=100),
        "SNR 30": dict(snr=30),
        "shift ±20 cm⁻¹": dict(shift=20)
    }

    # Create six subplots to compare the degradation conditions.
    fig, axes = plt.subplots(
        2, 3,
        figsize=(15, 6),
        sharex=True,
        sharey=True
    )

    # Apply each degradation setting and compare it with the original spectrum.
    for a, (nm, kw) in zip(axes.ravel(), demo.items()):

        # Plot the original transmission spectrum.
        a.plot(
            data.WN,
            data.T_all[i0],
            color="0.7",
            lw=1,
            label="original"
        )

        # Generate and plot the degraded transmission spectrum.
        a.plot(
            data.WN,
            degrade(
                data.T_all[i0][None],
                data.M_all[i0][None],
                data.WN,
                seed=3,
                **kw
            )[0],
            lw=1,
            color="C3",
            label=nm
        )

        a.set_title(nm)
        a.grid(alpha=.3)

    # Add the legend and shared axis labels.
    axes[0, 0].legend(fontsize=8)
    fig.supxlabel("Wavenumber (cm$^{-1}$)")
    fig.supylabel("Transmission")

    # Save the degradation examples figure.
    savefig(cfg, "step5_degradation_examples")


def plot_clean_per_gas(cfg: Config, data: DataBundle, clean_tabs, methods):
    # Get the total number of gases.
    G = data.G

    # Create two plots for per-gas detection and concentration performance.
    fig, ax = plt.subplots(1, 2, figsize=(15, 4))

    # Define bar width and positions for the gas categories.
    w, xg = 0.27, np.arange(G)

    # Plot each method's performance for every gas.
    for j, k in enumerate(methods):

        # Plot detection F1 scores per gas.
        ax[0].bar(
            xg + (j - 1) * w,
            clean_tabs[k].F1.values,
            w,
            label=k
        )

        # Plot concentration R² scores per gas.
        # Missing R² values are replaced with zero for visualization.
        ax[1].bar(
            xg + (j - 1) * w,
            clean_tabs[k].R2_log.fillna(0).values,
            w,
            label=k
        )

    # Set gas names and titles for both plots.
    for a, t in zip(
        ax,
        [
            "Detection F1 per gas (clean test)",
            "R² of log10(ppm) per gas (clean test)"
        ]
    ):
        a.set_xticks(xg)
        a.set_xticklabels(data.GAS, rotation=45)
        a.set_title(t)
        a.grid(alpha=.3, axis="y")

    # Add the method legend to the detection plot.
    ax[0].legend(fontsize=8)

    # Set a lower y-axis limit that can accommodate negative R² values.
    ax[1].set_ylim(min(-0.2, ax[1].get_ylim()[0]), 1.0)

    # Save the clean per-gas comparison figure.
    savefig(cfg, "step5_clean_per_gas")


def plot_scenario_bars(cfg: Config, bench, methods):
    # Create three plots to compare metrics across benchmark scenarios.
    fig, ax = plt.subplots(1, 3, figsize=(18, 4.5))

    # Use results for all evaluation subsets.
    sub = bench[bench.subset == "all"]

    # Define scenario positions and grouped-bar width.
    xs, w = np.arange(len(SCEN)), 0.27

    # Define the metrics and their corresponding plot titles.
    for a, (met, ttl) in zip(
        ax,
        [
            ("macro_F1", "Detection macro-F1  ↑"),
            ("mean_R2", "Mean R² of log10(ppm)  ↑"),
            ("mean_MAE_log10", "Mean MAE of log10(ppm)  ↓")
        ]
    ):

        # Draw one set of bars for each method.
        for j, k in enumerate(methods):

            # Select the method's results and align them with scenario order.
            v = (
                sub[sub.method == k]
                .set_index("scenario")
                .reindex(list(SCEN))[met]
                .values
            )

            # Plot the metric values for the current method.
            a.bar(xs + (j - 1) * w, v, w, label=k)

        # Format scenario labels and plot title.
        a.set_xticks(xs)
        a.set_xticklabels(list(SCEN), rotation=30, ha="right")
        a.set_title(ttl)
        a.grid(alpha=.3, axis="y")

    # Add the legend to the first plot.
    ax[0].legend(fontsize=8)

    # Save the scenario comparison figure.
    savefig(cfg, "step5_scenarios_bars")


def plot_sweeps(cfg: Config, sweep, methods):
    # Create a 2x3 grid for robustness sweep results.
    fig, axes = plt.subplots(2, 3, figsize=(17, 8))

    # Process each robustness sweep defined in SWEEPS.
    for c, sname in enumerate(SWEEPS):

        # Select results belonging to the current sweep.
        d = sweep[sweep.sweep == sname]

        # Plot detection and concentration metrics in separate rows.
        for r_, (met, lab) in enumerate([
            ("macro_F1", "Detection macro-F1"),
            ("mean_R2", "Mean R² (log10 ppm)")
        ]):
            a = axes[r_, c]

            # Plot the metric against the sweep order for each method.
            for k in methods:
                dd = d[d.method == k].sort_values("order")
                a.plot(dd.order, dd[met], "o-", label=k)

            # Highlight the approximate training range for this sweep.
            lo_, hi_ = TRAIN_RANGE[sname]
            a.axvspan(
                lo_ - .3,
                hi_ + .3,
                color="grey",
                alpha=.15,
                label="≈ training range"
            )

            # Set x-axis ticks using the sweep's tested values.
            a.set_xticks(range(len(SWEEPS[sname][1])))
            a.set_xticklabels([str(x) for x in SWEEPS[sname][1]])

            # Add axis labels and grid.
            a.set_xlabel(sname)
            a.set_ylabel(lab)
            a.grid(alpha=.3)

    # Add the legend to the first subplot.
    axes[0, 0].legend(fontsize=8)

    # Save the robustness sweep figure.
    savefig(cfg, "step5_robustness_sweeps")


def plot_by_mixture_size(cfg: Config, byN, methods):
    # Create one plot for each selected evaluation scenario.
    fig, ax = plt.subplots(1, 3, figsize=(18, 4.5))

    # Compare performance for clean, degraded, and severe conditions.
    for a, scen in zip(
        ax,
        ["Clean", "Degraded (drift+noise)", "Combined severe"]
    ):

        # Select results for the current scenario.
        d = byN[byN.scenario == scen]

        # Plot macro-F1 against mixture size for every method.
        for k in methods:
            dd = d[d.method == k]
            a.plot(dd.N_bin, dd.macro_F1, "o-", label=k)

        # Set title, grid, and the F1 score range.
        a.set_title(f"Macro-F1 by mixture size - {scen}")
        a.grid(alpha=.3)
        a.set_ylim(0, 1.02)

    # Add the legend to the first plot.
    ax[0].legend(fontsize=8)

    # Save the mixture-size comparison figure.
    savefig(cfg, "step5_by_mixture_size")


def plot_heatmap_degraded(cfg: Config, data: DataBundle, tabs_scen, methods):
    # Build a DataFrame containing per-gas F1 scores for each method
    # under the degraded (drift + noise) scenario.
    heat = pd.DataFrame({
        k: tabs_scen["Degraded (drift+noise)"][k].F1
        for k in methods
    })

    # Create the heatmap figure.
    fig, ax = plt.subplots(figsize=(7, 5))

    # Display F1 scores using a color scale from 0 to 1.
    im = ax.imshow(
        heat.values,
        cmap="viridis",
        vmin=0,
        vmax=1,
        aspect="auto"
    )

    # Set method names on the x-axis.
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(methods, rotation=20, ha="right")

    # Set gas names on the y-axis.
    ax.set_yticks(range(data.G))
    ax.set_yticklabels(data.GAS)

    # Write the numerical F1 score inside each heatmap cell.
    for i in range(data.G):
        for j in range(len(methods)):
            ax.text(
                j,
                i,
                f"{heat.values[i, j]:.2f}",
                ha="center",
                va="center",
                color="w" if heat.values[i, j] < .6 else "k",
                fontsize=8
            )

    # Add a colorbar to explain the F1 score scale.
    plt.colorbar(im, label="F1")

    # Add the heatmap title.
    ax.set_title("Per-gas detection F1 - degraded scenario")

    # Save the degraded-scenario heatmap.
    savefig(cfg, "step5_per_gas_heatmap_degraded")
