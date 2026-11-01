
"""Step 5 - classical baselines: PLSR and physics-informed (Beer-Lambert) NNLS."""
from __future__ import annotations

# Import libraries for numerical operations, data handling, and optimization.
import numpy as np
import pandas as pd
from scipy.optimize import nnls

# Import PLS regression and evaluation metrics.
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import r2_score, roc_auc_score

# Import project configuration, dataset structure, and preprocessing function.
from .config import Config
from .data import DataBundle
from .preprocessing import to_absorbance


# ============================== PLSR ==============================
class PLSRBaseline:
    """
    One multi-output PLS for detection + one PLS per gas for log10(ppm);
    components tuned on internal validation data.
    """

    def __init__(self, data: DataBundle, cfg: Config):
        # Store the dataset and candidate numbers of latent components.
        self.data, self.nc_grid = data, list(cfg.nc_grid)

    def fit(self, idx_tr, idx_va):
        # Get the dataset and number of gases.
        d, G = self.data, self.data.G

        # Prepare training features, training presence labels, and validation features.
        Xtr, Ytr, Xva = d.X_all[idx_tr], d.PRES[idx_tr].astype(np.float32), d.X_all[idx_va]

        # Initialize the best detection model:
        # (best AUC score, selected number of components, fitted model).
        best = (-1, None, None)

        # Train and evaluate a PLS detection model for each candidate component count.
        for nc in self.nc_grid:
            m = PLSRegression(n_components=nc, scale=False).fit(Xtr, Ytr)

            # Predict gas detection scores on the validation set.
            s = m.predict(Xva)
            Yv = d.PRES[idx_va]

            # Calculate ROC AUC for each gas that has both positive and negative labels.
            # Use the mean AUC across valid gases as the model selection score.
            auc = np.nanmean([roc_auc_score(Yv[:, g], s[:, g]) if 0 < Yv[:, g].sum() < len(Yv) else np.nan
                              for g in range(G)])

            # Keep the model with the highest average validation AUC.
            if auc > best[0]:
                best = (auc, nc, m)

        # Store the best multi-output detection model and its component count.
        self.det, self.nc_det = best[2], best[1]

        # Initialize lists for individual gas concentration regressors and their component counts.
        self.reg, self.nc_reg = [], []

        # Train a separate concentration regression model for each gas.
        for g in range(G):

            # Select training samples where the gas is present,
            # its concentration label is finite, and it is above the detection limit.
            ok_tr = d.PRES[idx_tr, g] & np.isfinite(d.LPPM[idx_tr, g]) & ~d.BELOW_LOD[idx_tr, g]

            # Apply the same filtering to validation samples.
            ok_va = d.PRES[idx_va, g] & np.isfinite(d.LPPM[idx_va, g]) & ~d.BELOW_LOD[idx_va, g]

            # If fewer than 40 valid training samples are available,
            # use a constant prediction based on the mean log concentration.
            if ok_tr.sum() < 40:
                const = float(np.nanmean(d.LPPM[idx_tr, g])) if np.isfinite(d.LPPM[idx_tr, g]).any() else 0.0
                self.reg.append(("const", const))
                self.nc_reg.append(0)
                continue

            # Initialize the best regression model for the current gas.
            bestg = (-1e9, None, None)

            # Test candidate component counts that are smaller than the available training sample count.
            for nc in [n for n in self.nc_grid if n < ok_tr.sum() - 1]:

                # Fit a PLS regression model using only valid training samples for this gas.
                m = PLSRegression(n_components=nc, scale=False).fit(Xtr[ok_tr], d.LPPM[idx_tr, g][ok_tr])

                # If at least 10 valid validation samples are available,
                # evaluate the model using the R-squared metric.
                if ok_va.sum() >= 10:
                    sc_ = r2_score(d.LPPM[idx_va, g][ok_va], np.ravel(m.predict(Xva[ok_va])))

                # Otherwise, use negative mean absolute error on the first 50 validation samples.
                else:
                    sc_ = -np.mean(np.abs(np.ravel(m.predict(Xva[:50]))))

                # Keep the regression model with the highest validation score.
                if sc_ > bestg[0]:
                    bestg = (sc_, nc, m)

            # Store the best PLS regressor and its selected number of components.
            self.reg.append(("pls", bestg[2]))
            self.nc_reg.append(bestg[1])

        # Return the fitted baseline object.
        return self

    def predict(self, Xn):
        # Predict gas detection scores using the multi-output PLS model.
        s = self.det.predict(Xn)

        # Predict log10 concentration for each gas.
        # PLS models generate predictions, while constant models return a fixed value.
        r = np.column_stack([np.ravel(m.predict(Xn)) if k == "pls" else np.full(len(Xn), m)
                             for k, m in self.reg])

        # Return detection scores and concentration predictions.
        return s, r


# ============================== Physics-informed NNLS ==============================
def build_library(data: DataBundle, idx_lib, bin_w=0.25, lo_peak=0.03, hi_peak=0.5, min_n=15):
    """
    Build reference absorbance spectra per ppm for each gas.
    The reference spectra are estimated from single-gas samples in the near-linear regime.
    """

    # Get the number of gases and spectral channels.
    G, L = data.G, data.L

    # Initialize the reference library.
    # Each row represents the reference spectral response of one gas per ppm.
    K = np.zeros((G, L), np.float32)

    # Store summary information about the reference spectra.
    info = []

    # Build a reference spectrum for each gas separately.
    for g in range(G):

        # Select single-gas samples where:
        # - The current gas is present.
        # - Its log10 concentration is available.
        # - Its concentration is above the detection limit.
        rows = idx_lib[(data.NCOMP[idx_lib] == 1) & data.PRES[idx_lib, g]
                       & np.isfinite(data.LPPM[idx_lib, g]) & ~data.BELOW_LOD[idx_lib, g]]

        # Skip gases with too few available samples.
        if len(rows) < 3 * min_n:
            info.append((data.GAS[g], len(rows), 0, np.nan))
            continue

        # Convert transmission spectra into absorbance.
        # Invalid spectral channels are represented as NaN.
        A = np.where(data.M_all[rows], to_absorbance(data.T_all[rows]), np.nan)

        # Get the log10 concentration values for the current gas.
        lp = data.LPPM[rows, g]

        # Divide the concentration range into bins.
        edges = np.arange(np.floor(lp.min()), np.ceil(lp.max()) + bin_w, bin_w)
        b = np.digitize(lp, edges)

        # Store candidate reference spectra from valid concentration bins.
        cand = []

        # Process each concentration bin separately.
        for k in np.unique(b):
            sel = b == k

            # Skip bins containing fewer than the required number of samples.
            if sel.sum() < min_n:
                continue

            # Calculate the mean absorbance spectrum for this bin.
            ab = np.nanmean(A[sel], 0)

            # Remove the median baseline and replace invalid values with zero.
            ab = np.nan_to_num(ab - np.nanmedian(ab))

            # Store the spectral peak, average concentration, sample count, and spectrum.
            cand.append(dict(peak=float(np.abs(ab).max()), ppm=float((10 ** lp[sel]).mean()),
                             n=int(sel.sum()), spec=ab))

        # Keep candidate spectra whose peak absorbance falls within the specified range.
        use = [c for c in cand if lo_peak <= c["peak"] <= hi_peak]

        # If no candidate meets the peak range, use up to two candidates
        # with the smallest peaks that are at least 0.01.
        if not use:
            use = sorted([c for c in cand if c["peak"] >= 0.01], key=lambda c: c["peak"])[:2]

        # If no usable reference spectrum exists, record the missing library entry.
        if not use:
            info.append((data.GAS[g], len(rows), 0, np.nan))
            continue

        # Calculate weights based on sample count and squared concentration.
        w = np.array([c["n"] * c["ppm"] ** 2 for c in use])

        # Normalize the weights so that their sum equals one.
        w = w / w.sum()

        # Combine the selected spectra after dividing each by its concentration.
        # This estimates the reference absorbance response per ppm.
        K[g] = sum(wi * c["spec"] / c["ppm"] for wi, c in zip(w, use))

        # Store information about the constructed reference spectrum.
        info.append((data.GAS[g], len(rows), len(use), float(np.abs(K[g]).max() * 1000)))

    # Return the reference library and a summary DataFrame.
    return K, pd.DataFrame(info, columns=["gas", "single_gas_spectra", "bins_used", "peak_A_at_1000ppm"]).set_index("gas")


def cubic_baseline_basis(L: int) -> np.ndarray:
    """
    Generate a cubic Legendre polynomial basis over the spectral axis.
    This basis is used to model smooth baseline variations.
    """

    # Generate polynomial basis values over an axis ranging from -1 to 1.
    return np.polynomial.legendre.legvander(np.linspace(-1, 1, L), 3).astype(np.float64)


def _phys_chunk(A, Mk, K, B):
    # Initialize concentration estimates for all samples in the current chunk.
    out = np.zeros((len(A), K.shape[0]), np.float32)

    # Process each spectrum independently.
    for i in range(len(A)):

        # Get the valid spectral channels for the current sample.
        v = Mk[i]

        # Select reference spectra at valid channels and transpose the matrix.
        Kv = K[:, v].T.astype(np.float64)

        # Calculate the norm of each gas reference spectrum.
        sc = np.linalg.norm(Kv, axis=0)

        # Identify gas signatures with non-negligible norms.
        ok = sc > 1e-9

        # Skip the sample if no valid gas reference signatures are available.
        if not ok.any():
            continue

        # Normalize the valid gas signatures.
        # Add the positive and negative baseline basis to model baseline drift.
        D = np.hstack([Kv[:, ok] / sc[ok], B[v], -B[v]])

        # Fit the observed absorbance spectrum using non-negative least squares.
        # NNLS estimates non-negative contributions from gas signatures and baseline terms.
        try:
            coef, _ = nnls(D, A[i, v].astype(np.float64), maxiter=600)
        except Exception:  # noqa: BLE001
            # Skip the current sample if the optimization fails.
            continue

        # Initialize concentration coefficients for all gases.
        c = np.zeros(K.shape[0])

        # Convert normalized gas coefficients back to their original scale.
        c[ok] = coef[:ok.sum()] / sc[ok]

        # Store the estimated gas concentrations for the current sample.
        out[i] = c

    # Return the estimated concentrations for this chunk.
    return out


def physics_fit(T, Mk, K, B, chunk=500):
    """
    Estimate gas concentrations (S, G) using joint NNLS fitting.
    All gases and the cubic polynomial baseline are fitted together
    using valid spectral channels only.
    """

    # Convert the input transmission spectra into absorbance.
    A = to_absorbance(T)

    # Try to process chunks in parallel using all available CPU cores.
    try:
        from joblib import Parallel, delayed

        # Split the dataset into chunks and fit each chunk in parallel.
        parts = Parallel(n_jobs=-1)(delayed(_phys_chunk)(A[s:s + chunk], Mk[s:s + chunk], K, B)
                                    for s in range(0, len(A), chunk))

    except Exception:  # noqa: BLE001
        # If parallel processing is unavailable or fails, process chunks sequentially.
        parts = [_phys_chunk(A[s:s + chunk], Mk[s:s + chunk], K, B) for s in range(0, len(A), chunk)]

    # Combine the predictions from all chunks into one concentration matrix.
    return np.concatenate(parts)
