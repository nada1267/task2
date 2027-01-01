"""Step 4 - multi-gas identification head on a frozen backbone, trained on the 10 % label budget."""
from __future__ import annotations

import copy
import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as Fnn

from .config import Config
from .data import DataBundle, make_pool
from .metrics import evaluate, tune_thresholds
from .model import GasModel


def head_loss(out, b, data: DataBundle, cfg: Config):
    """Presence BCE + masked ppm Huber + masked scale Huber. Labels below LOD are down-weighted."""
    lp, lr_, ls = out
    y = data.PRES_t[b]
    blod = data.BLOD_t[b]
    w = torch.where(blod, torch.full_like(y, cfg.lod_weight), torch.ones_like(y))
    l_pres = (Fnn.binary_cross_entropy_with_logits(lp.float(), y, reduction="none") * w).mean()
    tp = (data.LPPM_t[b] - data.PPM_MU_t) / data.PPM_SD_t
    mp = (y > 0) & torch.isfinite(tp) & ~blod
    l_ppm = Fnn.smooth_l1_loss(lr_.float()[mp], tp[mp]) if mp.any() else lp.sum() * 0
    ts = (data.LSC_t[b] - data.SC_MU_t) / data.SC_SD_t
    ms_ = torch.isfinite(ts)
    l_sc = Fnn.smooth_l1_loss(ls.float()[ms_], ts[ms_]) if ms_.any() else lp.sum() * 0
    return l_pres + l_ppm + 0.5 * l_sc, (l_pres.item(), l_ppm.item(), l_sc.item())


def train_head(enc, head_kind, idx_tr, idx_va, data: DataBundle, cfg: Config, patience=8, verbose=True, tag="", epochs=None):
    dev, rng = data.dev, data.rng
    epochs = epochs or cfg.head_epochs
    bs, lr = cfg.head_bs, cfg.head_lr
    model = GasModel(enc, head_kind, data.G, cfg.d_model, cfg.head_attn_heads).to(dev)
    opt = torch.optim.AdamW(model.head.parameters(), lr=lr, weight_decay=cfg.head_wd)
    steps = max(1, math.ceil(len(idx_tr) / bs)) * epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=data.use_amp)
    best, best_state, bad, hist = 1e9, None, 0, []
    for ep in range(epochs):
        model.train()
        perm = torch.as_tensor(rng.permutation(idx_tr), device=dev)
        tl, nb = 0.0, 0
        for s in range(0, len(perm), bs):
            b = perm[s:s + bs]
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=data.use_amp):
                out = model(data.X_t[b], data.M_t[b])
            loss, _ = head_loss(out, b, data, cfg)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tl += loss.item()
            nb += 1
        model.eval()
        vl, vn = 0.0, 0
        with torch.no_grad():
            for s in range(0, len(idx_va), 1024):
                b = torch.as_tensor(idx_va[s:s + 1024], device=dev)
                with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=data.use_amp):
                    out = model(data.X_t[b], data.M_t[b])
                vl += head_loss(out, b, data, cfg)[0].item() * len(b)
                vn += len(b)
        vl /= vn
        hist.append(dict(epoch=ep + 1, train=tl / nb, val=vl))
        if vl < best - 1e-4:
            best, bad, best_state = vl, 0, copy.deepcopy(model.head.state_dict())
        else:
            bad += 1
        if verbose and (ep % 5 == 0 or ep == epochs - 1):
            print(f"[{tag}] epoch {ep+1:3d} | train {tl/nb:.4f} | internal-val {vl:.4f}")
        if bad >= patience:
            break
    model.head.load_state_dict(best_state)
    model.eval()
    return model, pd.DataFrame(hist)


@torch.no_grad()
def predict_sfm(model, Xn, Mk, data: DataBundle, bs=1024):
    """Xn: normalised absorbance (S, L) | Mk: valid mask (S, L).
    Returns presence probability, log10 ppm, log1p scale (all numpy, (S, G))."""
    model.eval()
    dev = data.dev
    P, R, S_ = [], [], []
    for s in range(0, len(Xn), bs):
        x = torch.as_tensor(Xn[s:s + bs], device=dev)
        v = torch.as_tensor(Mk[s:s + bs], device=dev)
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=data.use_amp):
            lp, lr_, ls = model(x, v)
        P.append(torch.sigmoid(lp.float()).cpu().numpy())
        r_ = (lr_.float() * data.PPM_SD_t + data.PPM_MU_t).cpu().numpy()
        R.append(np.clip(r_, data.LPPM_LO, data.LPPM_HI) if data.cfg.clip_predictions else r_)
        S_.append((ls.float() * data.SC_SD_t + data.SC_MU_t).cpu().numpy())
    return np.concatenate(P), np.concatenate(R), np.concatenate(S_)


def train_all_heads(data: DataBundle, cfg: Config, encoder, rand_encoder):
    """Train the 4 variants: {pre-trained, random} backbone x {attention, pooled-MLP} head."""
    print(f"Labelled spectra used for head training: {len(data.idx_lab_train):,} "
          f"(+{len(data.idx_lab_val):,} internal validation)")
    models, hists = {}, {}
    for name, enc_, kind in [("SFM + attention head", encoder, "attn"),
                             ("SFM + pooled-MLP head", encoder, "mlp"),
                             ("Random encoder + attention head", rand_encoder, "attn"),
                             ("Random encoder + pooled-MLP head", rand_encoder, "mlp")]:
        t0 = time.time()
        models[name], hists[name] = train_head(enc_, kind, data.idx_lab_train, data.idx_lab_val,
                                               data, cfg, tag=name)
        print(f"  -> {name}: {time.time()-t0:.0f}s\n")
    return models, hists


def evaluate_heads(models, data: DataBundle, cfg: Config, idx_eval):
    """Thresholds from the internal validation set; evaluation on the untouched TEST split."""
    summary, per_gas, thr = [], {}, {}
    for name, mdl in models.items():
        pv, _, _ = predict_sfm(mdl, data.X_all[data.idx_lab_val], data.M_all[data.idx_lab_val], data)
        thr[name] = tune_thresholds(pv, data.idx_lab_val, data)
        pt, rt, _ = predict_sfm(mdl, data.X_all[idx_eval], data.M_all[idx_eval], data)
        per_gas[name], s = evaluate(pt, rt, idx_eval, thr[name], data)
        summary.append(dict(model=name, **s))
    return pd.DataFrame(summary).set_index("model"), per_gas, thr


def label_fraction_curve(data: DataBundle, cfg: Config, encoder, rand_encoder, idx_eval,
                         fractions=(0.01, 0.03, 0.10, 0.30)):
    """Data-efficiency curve: pre-trained vs random backbone with growing label budgets."""
    rows = []
    for frac in fractions:
        itr, iva = make_pool(data, frac)
        for nm, enc_ in [("SFM (pre-trained)", encoder), ("Random encoder", rand_encoder)]:
            m_, _ = train_head(enc_, "attn", itr, iva, data, cfg, verbose=False)
            pv, _, _ = predict_sfm(m_, data.X_all[iva], data.M_all[iva], data)
            th = tune_thresholds(pv, iva, data)
            pt_, rt_, _ = predict_sfm(m_, data.X_all[idx_eval], data.M_all[idx_eval], data)
            _, s = evaluate(pt_, rt_, idx_eval, th, data)
            rows.append(dict(fraction=frac, backbone=nm, **s))
            print(frac, nm, {k: round(v, 3) for k, v in s.items()})
    return pd.DataFrame(rows)
