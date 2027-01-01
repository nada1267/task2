"""Step 5 - benchmark of the SFM against classical methods, clean and under unseen distortions."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .baselines import PLSRBaseline, nnls_to_logppm, physics_fit, tune_nnls_degree
from .config import Config
from .data import DataBundle
from .degrade import degrade
from .metrics import evaluate, tune_thresholds
from .train_head import predict_sfm
from .utils import show

MAIN = "SFM + attention head"

# Distortion scenarios applied to the raw transmission of the test set
SCEN = {
    "Clean": dict(),
    "Degraded (drift+noise)": dict(drift=0.05, snr=200, shift=4),
    "Severe baseline drift": dict(drift=0.20),
    "Heavy noise": dict(snr=40),
    "Large x-shift": dict(shift=25),
    "Combined severe": dict(drift=0.10, snr=60, shift=15),
}

# Severity sweeps: each distortion is increased step by step
SWEEPS = {
    "Baseline drift amplitude": ("drift", [0.0, 0.02, 0.05, 0.1, 0.2, 0.4]),
    "Noise level (SNR)": ("snr", [None, 1000, 300, 100, 50, 20]),
    "x-axis shift (± cm⁻¹)": ("shift", [0, 4, 10, 20, 40, 80]),
}
TRAIN_RANGE = {"Baseline drift amplitude": (0, 1), "Noise level (SNR)": (1, 2), "x-axis shift (± cm⁻¹)": (0, 1)}


class Benchmark:
    """Wraps the 3 methods (SFM, PLSR, physics NNLS) behind one ``predict_all(raw transmission)``."""

    def __init__(self, data: DataBundle, cfg: Config, models):
        self.data, self.cfg, self.models = data, cfg, models

    # ---- fit the classical baselines on the same 10 % label budget; hyper-parameters tuned on the same
    # ---- internal validation set (and with the same parsimony rule) as the SFM
    def fit_baselines(self):
        d, cfg = self.data, self.cfg
        t0 = time.time()
        self.plsr = PLSRBaseline(d, cfg).fit(d.idx_lab_train, d.idx_lab_val)
        print(f"PLSR fitted in {time.time()-t0:.0f}s | detection components: {self.plsr.nc_det} "
              f"(grid {list(cfg.nc_grid)}) | per-gas regression components: {dict(zip(d.GAS, self.plsr.nc_reg))}")

        idx_lib = d.idx_train if cfg.library_source == "train_full" else d.idx_lab_train
        t0 = time.time()
        self.poly_deg, self.K_LIB, self.B_POLY, self.nnls_search, self.lib_info = tune_nnls_degree(d, cfg, idx_lib, d.idx_lab_val)
        print(f"NNLS baseline-polynomial degree selected on validation: {self.poly_deg} "
              f"({time.time()-t0:.0f}s for {len(cfg.poly_grid)} candidates)")
        show(self.nnls_search)
        show(self.lib_info)
        return self

    # ---- unified prediction interface: raw transmission in, (score, log10 ppm) per method out
    def predict_all(self, T, Mk):
        d = self.data
        Xn = d.pp(T, Mk)
        out = {}
        p, r, _ = predict_sfm(self.models[MAIN], Xn, Mk, d)
        out["SFM (10% labels)"] = (p, r)
        s, r = self.plsr.predict(Xn)
        if self.cfg.clip_predictions:                 # never extrapolate beyond the calibrated concentration range
            r = np.clip(r, d.LPPM_LO, d.LPPM_HI)
        out["PLSR (10% labels)"] = (s, r)
        c = physics_fit(T, Mk, self.K_LIB, self.B_POLY)
        out["Physics NNLS"] = (c, nnls_to_logppm(c, d))
        return out

    # ---- thresholds tuned ONCE on the clean internal validation set, then frozen
    def tune_thresholds(self):
        d = self.data
        val_pred = self.predict_all(d.T_all[d.idx_lab_val], d.M_all[d.idx_lab_val])
        self.THR = {k: tune_thresholds(v[0], d.idx_lab_val, d) for k, v in val_pred.items()}
        self.METHODS = list(self.THR)
        print("thresholds tuned on clean internal validation:", self.METHODS)
        return self

    def score_methods(self, preds, idx, subset=None):
        """Evaluate all methods; ``subset`` optionally restricts to a boolean mask over idx (e.g. N >= 4)."""
        rows, tabs = [], {}
        for k, (s, r) in preds.items():
            sel = np.ones(len(idx), bool) if subset is None else subset
            df, sm = evaluate(s[sel], r[sel], idx[sel], self.THR[k], self.data)
            rows.append(dict(method=k, **sm))
            tabs[k] = df
        return pd.DataFrame(rows).set_index("method"), tabs

    # ---- 4.3 / 4.5 scenario benchmark
    def run_scenarios(self, idx_eval):
        d = self.data
        T_eval, M_eval = d.T_all[idx_eval], d.M_all[idx_eval]
        t0 = time.time()
        clean_pred = self.predict_all(T_eval, M_eval)
        print(f"inference on {len(idx_eval):,} spectra: {time.time()-t0:.0f}s")
        clean_sum, clean_tabs = self.score_methods(clean_pred, idx_eval)

        multi = d.NCOMP[idx_eval] >= 4
        print(f"eval spectra: {len(idx_eval):,} | overlap-heavy subset (N>=4): {int(multi.sum()):,}")
        rows, tabs_scen, preds_scen = [], {}, {}
        for nm, kw in SCEN.items():
            t0 = time.time()
            Td = degrade(T_eval, M_eval, d.WN, seed=11, **kw) if kw else T_eval
            pr = clean_pred if not kw else self.predict_all(Td, M_eval)
            preds_scen[nm] = pr
            for subset_name, sub in [("all", None), ("N>=4", multi)]:
                sm_, tb = self.score_methods(pr, idx_eval, sub)
                if subset_name == "all":
                    tabs_scen[nm] = tb
                for k in self.METHODS:
                    rows.append(dict(scenario=nm, subset=subset_name, method=k, **sm_.loc[k].to_dict()))
            print(f"  {nm:26s} done in {time.time()-t0:.0f}s")
        bench = pd.DataFrame(rows)
        bench.to_csv(self.cfg.out / "step5_benchmark_scenarios.csv", index=False)
        return dict(clean_pred=clean_pred, clean_sum=clean_sum, clean_tabs=clean_tabs,
                    bench=bench, tabs_scen=tabs_scen, preds_scen=preds_scen)

    # ---- 4.6 severity sweeps
    def run_sweeps(self, idx_eval):
        d, cfg = self.data, self.cfg
        sw_idx = d.rng.choice(len(idx_eval), min(cfg.sweep_n, len(idx_eval)), replace=False)
        T_sw, M_sw, idx_sw = d.T_all[idx_eval][sw_idx], d.M_all[idx_eval][sw_idx], idx_eval[sw_idx]
        rows = []
        for sname, (par, levels) in SWEEPS.items():
            for lv in levels:
                kw = {par: lv} if lv not in (0, 0.0, None) else {}
                Td = degrade(T_sw, M_sw, d.WN, seed=5, **kw) if kw else T_sw
                pr = self.predict_all(Td, M_sw)
                sm_, _ = self.score_methods(pr, idx_sw)
                for k in self.METHODS:
                    rows.append(dict(sweep=sname, level=str(lv), order=levels.index(lv), method=k,
                                     **sm_.loc[k].to_dict()))
            print("finished sweep:", sname)
        sweep = pd.DataFrame(rows)
        sweep.to_csv(cfg.out / "step5_sweeps.csv", index=False)
        return sweep

    # ---- 4.7 per mixture size
    def run_by_mixture_size(self, idx_eval, preds_scen):
        d = self.data
        n = d.NCOMP[idx_eval]
        bins = {"N=0-1": n <= 1, "N=2": n == 2, "N=3": n == 3, "N=4-5": (n >= 4) & (n <= 5), "N>=6": n >= 6}
        rows = []
        for scen in ["Clean", "Degraded (drift+noise)", "Combined severe"]:
            for bn, mk in bins.items():
                if mk.sum() < 30:
                    continue
                sm_, _ = self.score_methods(preds_scen[scen], idx_eval, mk)
                for k in self.METHODS:
                    rows.append(dict(scenario=scen, N_bin=bn, n_spectra=int(mk.sum()), method=k,
                                     macro_F1=sm_.loc[k, "macro_F1"], mean_R2=sm_.loc[k, "mean_R2"]))
        return pd.DataFrame(rows)


def make_scorecard(bench: pd.DataFrame) -> pd.DataFrame:
    """For each scenario: best method on detection (macro-F1) and on concentration (mean MAE log10 ppm)."""
    rows = []
    for scen in SCEN:
        d = bench[(bench.scenario == scen) & (bench.subset == "all")].set_index("method")
        rows.append(dict(scenario=scen, best_detection=d.macro_F1.idxmax(), F1=d.macro_F1.max(),
                         best_concentration=d.mean_MAE_log10.idxmin(), MAE_log10=d.mean_MAE_log10.min()))
    return pd.DataFrame(rows).set_index("scenario")
