
"""Shared evaluation utilities - every method is scored by exactly the same functions."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, mean_absolute_error, r2_score, roc_auc_score

from .data import DataBundle


def tune_thresholds(score, idx, data: DataBundle):
    """
    Find the best classification threshold for each gas by maximizing F1.

    Args:
        score: Prediction scores with shape (len(idx), G).
        idx: Indices of the samples used for threshold tuning.
        data: Dataset containing gas presence labels.

    Returns:
        An array containing one optimized threshold per gas.
    """

    # Get the ground-truth gas presence labels for the selected samples.
    Y = data.PRES[idx]

    # Initialize one threshold for each gas.
    thr = np.zeros(data.G)

    # Tune the threshold independently for every gas.
    for g in range(data.G):

        # Handle the case where the gas is absent from all selected samples.
        if Y[:, g].sum() == 0:

            # Use infinity for probability-like scores.
            # For larger concentration-like scores, use twice the maximum score.
            thr[g] = np.inf if score.max() <= 1 else score[:, g].max() * 2
            continue

        # Generate candidate thresholds from the score distribution.
        # Quantiles cover values between the 2nd and 98th percentiles.
        cand = np.unique(
            np.quantile(score[:, g], np.linspace(0.02, 0.98, 97))
        )

        # Calculate the F1 score for each candidate threshold.
        # A sample is classified as positive when its score >= threshold.
        f1s = [
            f1_score(Y[:, g], score[:, g] >= c, zero_division=0)
            for c in cand
        ]

        # Select the threshold that produces the highest F1 score.
        thr[g] = cand[int(np.argmax(f1s))]

    # Return the optimized thresholds for all gases.
    return thr


def evaluate(score, logppm, idx, thr, data: DataBundle):
    """
    Evaluate gas detection and concentration prediction.

    Args:
        score: Detection scores with shape (len(idx), G).
        logppm: Predicted log10(ppm) concentrations.
        idx: Indices of the evaluation samples.
        thr: Per-gas classification thresholds.
        data: Dataset containing ground-truth labels and concentrations.

    Returns:
        A per-gas DataFrame and a dictionary of overall performance metrics.
    """

    # Retrieve the true gas presence labels for the evaluation samples.
    Y = data.PRES[idx]

    # Store evaluation results for each gas.
    rows = []

    # Evaluate every gas independently.
    for g in range(data.G):

        # Get the true labels and predicted detection scores for this gas.
        yt, ys = Y[:, g], score[:, g]

        # Calculate F1 using the threshold optimized for this gas.
        f1 = f1_score(yt, ys >= thr[g], zero_division=0)

        # Calculate ROC-AUC only when both positive and negative samples exist.
        try:
            auc = (
                roc_auc_score(yt, ys)
                if 0 < yt.sum() < len(yt)
                else np.nan
            )
        except ValueError:
            # Return NaN if AUC cannot be calculated.
            auc = np.nan

        # Select samples where the gas is present, the concentration is valid,
        # and the sample is not below the limit of detection.
        sel = (
            yt
            & np.isfinite(data.LPPM[idx, g])
            & ~data.BELOW_LOD[idx, g]
        )

        # Calculate concentration metrics only when at least 10 valid samples exist.
        if sel.sum() >= 10:

            # Get true and predicted log10(ppm) concentrations.
            t, p = data.LPPM[idx, g][sel], logppm[sel, g]

            # Calculate R² to measure concentration prediction quality.
            r2 = r2_score(t, p)

            # Calculate Mean Absolute Error in log10(ppm) space.
            mae_ = mean_absolute_error(t, p)

            # Calculate the median relative concentration error as a percentage.
            # Convert log10(ppm) values back to ppm before comparing.
            mre = float(
                np.median(np.abs(10 ** p - 10 ** t) / 10 ** t) * 100
            )

        else:
            # Mark concentration metrics as unavailable when there are
            # fewer than 10 valid concentration samples.
            r2 = mae_ = mre = np.nan

        # Store all evaluation metrics for the current gas.
        rows.append(
            dict(
                gas=data.GAS[g],
                n_present=int(yt.sum()),
                F1=f1,
                AUC=auc,
                R2_log=r2,
                MAE_log10=mae_,
                MedRelErr_pct=mre
            )
        )

    # Convert per-gas results into a DataFrame indexed by gas name.
    df = pd.DataFrame(rows).set_index("gas")

    # Calculate overall summary metrics across gases.
    # NaN values are ignored by pandas mean and median operations.
    return df, dict(
        macro_F1=float(df.F1.mean()),
        macro_AUC=float(df.AUC.mean()),
        mean_R2=float(df.R2_log.mean()),
        mean_MAE_log10=float(df.MAE_log10.mean()),
        median_rel_err_pct=float(df.MedRelErr_pct.median())
    )
