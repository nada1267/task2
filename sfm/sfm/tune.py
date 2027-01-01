"""Hyper-parameter search for the SFM, designed so that the final configuration is an engineering decision
backed by validation evidence, and so that the test split is never touched.

Three stages (all budgets are in ``Config``):

  A. Backbone, label-free   - random search over architecture / masking / learning rate. Each trial pre-trains for a
                              few epochs on a subset of TRAIN spectra and is scored by masked-channel R^2 on
                              unlabelled VALIDATION spectra with a FIXED mask protocol (comparable across trials).
                              The default configuration is always trial 0, so a change must beat it.
  B. Backbone, downstream   - the top-k backbones of stage A are re-ranked by a short head probe trained on the
                              labelled pool (10 % budget only) and scored on its internal validation set with
                              ``metrics.selection_score``. Reconstruction quality does not guarantee useful
                              features, so the final choice is made on the downstream task.
  C. Head                   - random search over head learning rate, weight decay, LOD weighting and attention
                              heads on the final (fully pre-trained) backbone, same score and validation set.

Only the internal validation set of the labelled pool is used for label-based decisions, so the 10 % label
budget is respected. With a small validation set the ranking carries selection noise: results of close trials
should not be over-interpreted (the logs are saved in ``tuning_*.csv``).
"""
from __future__ import annotations

import copy
import json
import time

import numpy as np
import pandas as pd
import torch

from .config import Config
from .data import DataBundle
from .metrics import selection_score
from .model import build_mae, n_params
from .pretrain import eval_mae, pretrain
from .train_head import predict_sfm, train_head
from .utils import set_seed, show

# fixed protocol so reconstruction scores of different mask settings are comparable
EVAL_RATIO, EVAL_SPAN = (0.15, 0.30), 4

BACKBONE_SPACE = dict(
    d_model=[64, 128, 192],
    n_layers=[2, 3, 4, 6],
    n_heads=[2, 4, 8],
    d_ff_mult=[2, 4],
    dropout=[0.0, 0.1, 0.2],
    mask_ratio=[(0.10, 0.20), (0.15, 0.30), (0.25, 0.45)],
    mask_span=[1, 4, 8],
    pretrain_lr=("log", 2e-4, 2e-3),
)
HEAD_SPACE = dict(
    head_lr=("log", 5e-4, 5e-3),
    head_wd=[1e-3, 1e-2, 1e-1],
    lod_weight=[0.0, 0.2, 0.5, 1.0],
    head_attn_heads=[2, 4, 8],
)


def _sample(space: dict, rng) -> dict:
    out = {}
    for k, v in space.items():
        if isinstance(v, tuple) and v and v[0] == "log":
            out[k] = float(np.exp(rng.uniform(np.log(v[1]), np.log(v[2]))))
        else:
            out[k] = v[int(rng.integers(len(v)))]
    return out


def _trial_cfg(cfg: Config, params: dict) -> Config:
    t = copy.copy(cfg)
    p = dict(params)
    if "d_ff_mult" in p:
        p["d_ff"] = int(p.pop("d_ff_mult")) * int(p.get("d_model", t.d_model))
    t.apply_overrides(p)
    return t


def _default_backbone(cfg: Config) -> dict:
    return dict(d_model=cfg.d_model, n_layers=cfg.n_layers, n_heads=cfg.n_heads, d_ff_mult=cfg.d_ff // cfg.d_model,
                dropout=cfg.dropout, mask_ratio=tuple(cfg.mask_ratio), mask_span=cfg.mask_span,
                pretrain_lr=cfg.pretrain_lr)


def _default_head(cfg: Config) -> dict:
    return dict(head_lr=cfg.head_lr, head_wd=cfg.head_wd, lod_weight=cfg.lod_weight,
                head_attn_heads=cfg.head_attn_heads)


def _free(*objs):
    for o in objs:
        del o
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def tune_backbone(data: DataBundle, cfg: Config):
    """Stages A + B. Returns (overrides for Config.apply_overrides, log DataFrame)."""
    rng = np.random.default_rng(cfg.seed + 1000)
    sub = rng.choice(data.idx_train, max(int(cfg.tune_train_frac * len(data.idx_train)), cfg.pretrain_bs),
                     replace=False)
    val_idx = data.idx_val[: min(len(data.idx_val), 3000)]
    trials = [_default_backbone(cfg)] + [_sample(BACKBONE_SPACE, rng) for _ in range(cfg.tune_trials_pretrain)]
    print(f"\n[tuning A] {len(trials)} backbone trials (trial 0 = current defaults), "
          f"{cfg.tune_epochs_pretrain} epochs on {len(sub):,} train spectra each")

    rows, kept = [], []                              # kept: top-k (score, trial id, trial cfg, mae)
    for k, params in enumerate(trials):
        set_seed(cfg.seed + 100 + k)
        t0 = time.time()
        tc = _trial_cfg(cfg, params)
        mae = build_mae(data, tc)
        pretrain(mae, data, tc, idx_tr=sub, epochs=cfg.tune_epochs_pretrain, verbose=False)
        ev = eval_mae(mae, data, tc, val_idx, ratio=EVAL_RATIO, span=EVAL_SPAN)
        rows.append(dict(trial=k, **params, params_M=n_params(mae.encoder) / 1e6,
                         val_r2_masked=ev["r2_masked"], minutes=(time.time() - t0) / 60))
        print(f"  trial {k:2d} | R2(masked) {ev['r2_masked']:.3f} | {rows[-1]['minutes']:.1f} min | {params}")
        kept.append((ev["r2_masked"], k, tc, mae))
        kept.sort(key=lambda x: -x[0])
        for dropped in kept[cfg.tune_top_k:]:
            _free(dropped[3])
        kept = kept[: cfg.tune_top_k]

    print(f"\n[tuning B] re-ranking the top {len(kept)} backbones with a short head probe on the labelled pool")
    probe = {}
    for r2, k, tc, mae in kept:
        set_seed(cfg.seed + 200 + k)
        m_, _ = train_head(mae.encoder, "attn", data.idx_lab_train, data.idx_lab_val, data, tc,
                           epochs=cfg.tune_epochs_head, verbose=False)
        P, R, _ = predict_sfm(m_, data.X_all[data.idx_lab_val], data.M_all[data.idx_lab_val], data)
        probe[k] = selection_score(P, R, data.idx_lab_val, data)
        print(f"  trial {k:2d} | recon R2 {r2:.3f} | probe score {probe[k]:.3f}")
    log = pd.DataFrame(rows)
    log["probe_score"] = log.trial.map(probe)
    win = max(probe, key=probe.get)
    best = dict(trials[win])
    best["d_ff"] = int(best.pop("d_ff_mult")) * int(best["d_model"])
    log["selected"] = log.trial == win
    log.to_csv(cfg.out / "tuning_backbone.csv", index=False)
    print(f"[tuning] selected backbone trial {win}: {best}")
    for _, _, _, mae in kept:
        _free(mae)
    return best, log


def tune_head(data: DataBundle, cfg: Config, encoder):
    """Stage C on the final pre-trained backbone. Returns (overrides, log DataFrame)."""
    rng = np.random.default_rng(cfg.seed + 2000)
    trials = [_default_head(cfg)] + [_sample(HEAD_SPACE, rng) for _ in range(cfg.tune_trials_head)]
    trials = [t for t in trials if cfg.d_model % t["head_attn_heads"] == 0]
    print(f"\n[tuning C] {len(trials)} head trials (trial 0 = current defaults), {cfg.tune_epochs_head} epochs each")
    rows = []
    for k, params in enumerate(trials):
        set_seed(cfg.seed + 300 + k)
        tc = _trial_cfg(cfg, params)
        t0 = time.time()
        m_, _ = train_head(encoder, "attn", data.idx_lab_train, data.idx_lab_val, data, tc,
                           epochs=cfg.tune_epochs_head, verbose=False)
        P, R, _ = predict_sfm(m_, data.X_all[data.idx_lab_val], data.M_all[data.idx_lab_val], data)
        sc = selection_score(P, R, data.idx_lab_val, data)
        rows.append(dict(trial=k, **params, val_score=sc, minutes=(time.time() - t0) / 60))
        print(f"  trial {k:2d} | score {sc:.3f} | {params}")
    log = pd.DataFrame(rows)
    win = int(log.val_score.idxmax())
    log["selected"] = log.index == win
    log.to_csv(cfg.out / "tuning_head.csv", index=False)
    best = {k: trials[win][k] for k in trials[win]}
    print(f"[tuning] selected head trial {win}: {best}")
    return best, log


def save_best_config(cfg: Config, backbone: dict | None, head: dict | None) -> None:
    payload = dict(backbone=backbone or {}, head=head or {},
                   note="Selected on validation data only (see tuning_*.csv). Load with --config.")
    (cfg.out / "best_config.json").write_text(json.dumps(payload, indent=2, default=list))


def load_config_file(path) -> dict:
    d = json.loads(open(path).read())
    return {**d.get("backbone", {}), **d.get("head", {})}
