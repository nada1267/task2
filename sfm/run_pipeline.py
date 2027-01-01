#!/usr/bin/env python
"""End-to-end pipeline: pre-training -> multi-gas head (+ LLM layer) -> benchmark -> report.

Examples
--------
    python run_pipeline.py --quick                       # tiny smoke test
    python run_pipeline.py --root /path/to/synthetic_poc # full run
    python run_pipeline.py --root ... --label-curve      # + data-efficiency curve
"""
from __future__ import annotations

import argparse
import json
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from sfm import plots
from sfm.advisory import llm_backend_name
from sfm.benchmark import MAIN, Benchmark, make_scorecard
from sfm.config import Config
from sfm.data import load_data
from sfm.embeddings import make_random_encoder, run_representation_checks
from sfm.pretrain import eval_mae, load_or_train_backbone, pick_reconstruction_examples, reconstruct
from sfm.report import build_html_report
from sfm.scenarios import demo_single_spectrum, run_application_scenarios
from sfm.train_head import evaluate_heads, label_fraction_curve, predict_sfm, train_all_heads
from sfm.tune import load_config_file, save_best_config, tune_backbone, tune_head
from sfm.utils import load_dotenv_if_available, set_seed, show


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", help="folder with components.json and data/spectra_*.h5 (env: SIWARE_ROOT)")
    ap.add_argument("--out", help="output folder (env: SIWARE_OUT)")
    ap.add_argument("--eda-out", help="folder with optional group_split.npz / findings.json (env: SIWARE_EDA_OUT)")
    ap.add_argument("--quick", action="store_true", help="tiny run (1 shard, 2+3 epochs) for debugging")
    ap.add_argument("--force-retrain", action="store_true", help="ignore the cached backbone checkpoint")
    ap.add_argument("--label-curve", action="store_true", help="also run the data-efficiency curve (slower)")
    ap.add_argument("--no-llm", action="store_true", help="never call the LLM; use the offline template")
    ap.add_argument("--tune", action="store_true", help="search hyper-parameters first (backbone, then head); see sfm/tune.py")
    ap.add_argument("--tune-trials", type=int, help="random-search trials for the backbone and for the head (default 8 + 8)")
    ap.add_argument("--config", help="best_config.json from an earlier --tune run: reuse its settings without searching again")
    ap.add_argument("--batch-size", type=int, help="override pre-training and head batch size (use a small value if you run out of memory)")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def main():
    load_dotenv_if_available()
    a = parse_args()
    kw = dict(quick=a.quick, force_retrain=a.force_retrain, run_label_fraction_curve=a.label_curve,
              use_llm=not a.no_llm, seed=a.seed, tune=a.tune)
    if a.root: kw["root"] = a.root
    if a.out: kw["out"] = a.out
    if a.eda_out: kw["eda_out"] = a.eda_out
    if a.batch_size: kw.update(pretrain_bs=a.batch_size, head_bs=a.batch_size)
    cfg = Config(**kw)
    if a.tune_trials:
        cfg.tune_trials_pretrain = cfg.tune_trials_head = a.tune_trials
    if a.config:
        cfg.apply_overrides(load_config_file(a.config))
        print("Loaded settings from", a.config)
    set_seed(cfg.seed)
    t_start = time.time()

    # ------------------------------------------------------------------ Part 1: data
    print("\n===== Part 1: data =====")
    data = load_data(cfg)

    # ------------------------------------------------------- Part 2 (Step 3): pre-training
    print("\n===== Part 2 / Step 3: self-supervised pre-training =====")
    tuning, best_bb, best_head = None, None, None
    if cfg.tune:
        best_bb, log_bb = tune_backbone(data, cfg)
        cfg.apply_overrides(best_bb)
        tuning = dict(backbone_log=log_bb, head_log=None)
    mae, encoder, history = load_or_train_backbone(data, cfg)
    plots.plot_pretraining_curves(cfg, history)
    final_rec = eval_mae(mae, data, cfg, data.idx_test[:5000])
    print("Held-out (test spectra, fixed masks):", {k: round(v, 4) for k, v in final_rec.items()})

    pick = pick_reconstruction_examples(data)
    recon = reconstruct(mae, data, cfg, pick)
    plots.plot_reconstruction(cfg, data, pick, recon)

    rand_encoder = make_random_encoder(data, cfg)
    rep = run_representation_checks(data, cfg, encoder, rand_encoder)
    show(rep.retrieval, 4)
    plots.plot_tsne(cfg, data, rep)

    # ------------------------------------------------------------ Part 3 (Step 4): heads
    print("\n===== Part 3 / Step 4: multi-gas head on 10 % labels =====")
    if cfg.tune:
        best_head, log_head = tune_head(data, cfg, encoder)
        cfg.apply_overrides(best_head)
        tuning["head_log"] = log_head
        save_best_config(cfg, best_bb, best_head)
    models, _hists = train_all_heads(data, cfg, encoder, rand_encoder)
    idx_eval = (data.idx_test if cfg.eval_n is None
                else data.rng.choice(data.idx_test, min(cfg.eval_n, len(data.idx_test)), replace=False))
    res4, per_gas, thr_sfm = evaluate_heads(models, data, cfg, idx_eval)
    print(f"TEST split ({len(idx_eval):,} spectra), 10 % label budget:")
    show(res4)
    plots.plot_head_comparison(cfg, res4)
    print("Per-gas results of the main model (SFM + attention head):")
    show(per_gas[MAIN])
    _, rt, _ = predict_sfm(models[MAIN], data.X_all[idx_eval], data.M_all[idx_eval], data)
    plots.plot_pred_vs_true(cfg, data, per_gas[MAIN], idx_eval, rt)

    curve = None
    if cfg.run_label_fraction_curve:
        curve = label_fraction_curve(data, cfg, encoder, rand_encoder, idx_eval)
        plots.plot_label_curve(cfg, curve)

    # --------------------------------------------------------------- LLM layer
    print("\n===== LLM advisory layer =====")
    print("LLM backend:", llm_backend_name(cfg))
    scenario_results = run_application_scenarios(data, cfg, models[MAIN], thr_sfm[MAIN])
    demo_single_spectrum(data, cfg, models[MAIN], thr_sfm[MAIN])

    # ------------------------------------------------------- Part 4 (Step 5): benchmark
    print("\n===== Part 4 / Step 5: benchmark vs classical methods =====")
    bm = Benchmark(data, cfg, models).fit_baselines().tune_thresholds()
    plots.plot_degradation_examples(cfg, data, idx_eval)
    sc = bm.run_scenarios(idx_eval)
    print("CLEAN test split:")
    show(sc["clean_sum"])
    plots.plot_clean_per_gas(cfg, data, sc["clean_tabs"], bm.METHODS)
    plots.plot_scenario_bars(cfg, sc["bench"], bm.METHODS)

    sweep = bm.run_sweeps(idx_eval)
    plots.plot_sweeps(cfg, sweep, bm.METHODS)
    byN = bm.run_by_mixture_size(idx_eval, sc["preds_scen"])
    plots.plot_by_mixture_size(cfg, byN, bm.METHODS)
    plots.plot_heatmap_degraded(cfg, data, sc["tabs_scen"], bm.METHODS)

    scorecard = make_scorecard(sc["bench"])
    show(scorecard)
    wins = scorecard.best_detection.tolist() + scorecard.best_concentration.tolist()
    print("\nNumber of wins (detection + concentration):")
    print(pd.Series(wins).value_counts().to_string())

    # ------------------------------------------------------------ Part 5: artifacts
    print("\n===== Part 5: saving artifacts =====")
    torch.save({k: v.head.state_dict() for k, v in models.items()}, cfg.out / "heads.pt")
    sc["clean_sum"].to_csv(cfg.out / "step5_clean_summary.csv")
    res4.to_csv(cfg.out / "step4_head_comparison.csv")
    scorecard.to_csv(cfg.out / "step5_scorecard.csv")
    json.dump(dict(gases=data.GAS, gas_ids=data.GAS_IDS.tolist(),
                   thresholds={k: [None if not np.isfinite(x) else float(x) for x in v] for k, v in bm.THR.items()},
                   arch=cfg.arch, label_fraction=cfg.label_fraction,
                   hyperparameters={k: (list(v) if isinstance(v, tuple) else v) for k, v in
                                    ((k, getattr(cfg, k)) for k in Config.TUNABLE)},
                   plsr_components=dict(detection=bm.plsr.nc_det, per_gas=dict(zip(data.GAS, bm.plsr.nc_reg))),
                   nnls_poly_degree=bm.poly_deg, tuned=bool(cfg.tune), n_spectra=int(data.N),
                   seed=cfg.seed, preproc_std=data.pp.sd),
              open(cfg.out / "run_config.json", "w"), indent=2)
    np.save(cfg.out / "preproc_channel_mean.npy", data.pp.mu)

    R = SimpleNamespace(cfg=cfg, data=data, history=history, pick=pick, recon=recon, rep=rep,
                        sweep=sweep, bench=sc["bench"], scorecard=scorecard, clean_tabs=sc["clean_tabs"],
                        methods=bm.METHODS, curve=curve, scenario_results=scenario_results, idx_eval=idx_eval,
                        tuning=tuning,
                        baselines=dict(plsr_nc_det=bm.plsr.nc_det, plsr_nc_reg=bm.plsr.nc_reg,
                                       poly_deg=bm.poly_deg, nnls_search=bm.nnls_search))
    build_html_report(R)

    print("Saved to", cfg.out)
    print(sorted(p.name for p in cfg.out.iterdir()))
    print(f"Total time: {(time.time()-t_start)/60:.1f} min")


if __name__ == "__main__":
    main()
