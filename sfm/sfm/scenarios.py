"""Section 3.6 - application scenarios: real held-out spectra -> SFM -> report -> advisory."""
from __future__ import annotations

import json

import numpy as np

from .advisory import analyze_spectrum, build_report
from .config import Config
from .data import DataBundle
from .train_head import predict_sfm


def ppm_col(data: DataBundle, name: str):
    if name not in data.GAS:
        return None
    g = data.GAS.index(name)
    return np.where(data.PRES[:, g] & np.isfinite(data.LPPM[:, g]), 10 ** data.LPPM[:, g], np.nan)


def pick_case(data: DataBundle, model, thr, cond, target_gases=None, tries=60, require_all=False):
    cand = data.idx_test[cond[data.idx_test]]
    if not len(cand):
        return None
    cand = data.rng.permutation(cand)[:tries]
    for i in cand:
        p, r, _ = predict_sfm(model, data.pp(data.T_all[i][None], data.M_all[i][None]), data.M_all[i][None], data)
        rep = build_report(p[0], r[0], thr, data, data.M_all[i])
        found = {d["gas"] for d in rep["detected_gases"] if not d["borderline"] or d["confidence"] >= 0.5}
        true = {data.GAS[g] for g in np.flatnonzero(data.PRES[i] & ~data.BELOW_LOD[i])}
        ok = (target_gases is None or found & set(target_gases)) and (not require_all or true <= found)
        if ok:
            return int(i)
    print("  warning: no suitable case found; scenario skipped")
    return None


def define_scenarios(data: DataBundle, model, thr):
    """A/A2 air quality, B bad smell, C combustion / industrial, D natural-gas leak."""
    GAS, NCOMP = data.GAS, data.NCOMP
    sc = []
    if "CO2" in GAS:
        c = ppm_col(data, "CO2")
        sc.append(("A. Indoor air quality - classroom with closed windows",
                   pick_case(data, model, thr, (c >= 1500) & (c <= 30000) & (NCOMP <= 3), ["CO2"])))
        sc.append(("A2. Indoor air quality - well ventilated room",
                   pick_case(data, model, thr, (c >= 350) & (c <= 900) & (NCOMP <= 2), ["CO2"], require_all=True)))
    sm = [ppm_col(data, n) for n in ("H2S", "NH3") if n in GAS]
    if sm:
        sc.append(("B. Bad smell near a drain / waste storage",
                   pick_case(data, model, thr, np.any([np.nan_to_num(x) >= 5 for x in sm], axis=0), ["H2S", "NH3"])))
    ind = [ppm_col(data, n) for n in ("CO", "SO2", "HCl", "HCN") if n in GAS]
    if ind:
        sc.append(("C. Combustion / industrial process area",
                   pick_case(data, model, thr, np.any([np.nan_to_num(x) >= 10 for x in ind], axis=0),
                             ["CO", "SO2", "HCl", "HCN"])))
    if "CH4" in GAS:
        sc.append(("D. Natural-gas leak in a boiler room",
                   pick_case(data, model, thr, np.nan_to_num(ppm_col(data, "CH4")) >= 5000, ["CH4"])))
    return [s for s in sc if s[1] is not None]


def check_against_truth(data: DataBundle, i: int, rep: dict) -> str:
    """Compare the report with the ground truth of the spectrum: missed gases and false alarms."""
    detected = {d["gas"] for d in rep["detected_gases"]}
    true = {data.GAS[g]: g for g in np.flatnonzero(data.PRES[i] & ~data.BELOW_LOD[i])}
    missed = [f"{k} ({10 ** data.LPPM[i, g]:.3g} ppm)" if np.isfinite(data.LPPM[i, g]) else f"{k} (scale only)"
              for k, g in true.items() if k not in detected]
    extra = sorted(detected - set(true))
    parts = []
    if missed:
        parts.append("MISSED: " + ", ".join(missed))
    if extra:
        parts.append("FALSE ALARM: " + ", ".join(extra))
    return "; ".join(parts) or "all true gases detected, no false alarms"


def run_application_scenarios(data: DataBundle, cfg: Config, model, thr):
    """Returns a list of (title, spectrum index, ground-truth string, advisory text, check vs ground truth)."""
    results = []
    for title, i in define_scenarios(data, model, thr):
        truth = ", ".join(
            f"{data.GAS[g]} {10**data.LPPM[i, g]:.3g} ppm" if np.isfinite(data.LPPM[i, g]) else f"{data.GAS[g]} (scale only)"
            for g in np.flatnonzero(data.PRES[i]))
        rep, text = analyze_spectrum(data.T_all[i], data.M_all[i], data=data, cfg=cfg, model=model,
                                     thr=thr, scenario=title)
        print("=" * 100)
        print(title)
        check = check_against_truth(data, i, rep)
        print("Ground truth:", truth or "no gas")
        print("Check vs ground truth:", check)
        print("-" * 100)
        print(text)
        print("\nDetected gases:")
        print(json.dumps(rep["detected_gases"], indent=1, ensure_ascii=False)[:1500])
        results.append((title, i, truth, text, check))
    return results


def demo_single_spectrum(data: DataBundle, cfg: Config, model, thr):
    """First test spectrum through the full pipeline (the notebook's final demo cell)."""
    i = data.idx_test[0]
    print("Spectrum shape:", data.T_all[i].shape, "| valid channels:", int(data.M_all[i].sum()))
    rep, advice = analyze_spectrum(data.T_all[i], data.M_all[i], data=data, cfg=cfg, model=model,
                                   thr=thr, scenario="Indoor air monitoring")
    print("=== GAS DETECTION REPORT ===")
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    print("\n=== ADVISORY ===")
    print(advice)
    return rep, advice
