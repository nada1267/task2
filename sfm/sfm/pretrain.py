"""Step 3 - self-supervised pre-training with a Masked Spectral Autoencoder."""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fnn

from .config import Config
from .data import DataBundle
from .model import MaskedSpectralAutoencoder, SpectralEncoder, build_mae, n_params


def make_span_mask(valid, ratio_range, span, gen=None):
    """Random block mask restricted to valid channels. Returns bool (B, L): True = hidden."""
    B, Lc = valid.shape
    nb = math.ceil(Lc / span)
    lo, hi = ratio_range
    ratio = lo + (hi - lo) * torch.rand(B, device=valid.device, generator=gen)
    k = (ratio * nb).round().clamp(min=1).long()
    ranks = torch.rand(B, nb, device=valid.device, generator=gen).argsort(1).argsort(1)
    blocks = ranks < k[:, None]
    m = blocks.repeat_interleave(span, dim=1)[:, :Lc]
    if span > 1:                       # random phase so blocks are not grid-aligned
        shift = int(torch.randint(0, span, (1,), device=valid.device, generator=gen))
        m = torch.roll(m, shifts=shift, dims=1)
    return m & valid


def mae_loss(pred, x, masked):
    l = Fnn.smooth_l1_loss(pred.float(), x, reduction="none", beta=1.0)
    return (l * masked).sum() / masked.sum().clamp(min=1)


@torch.no_grad()
def eval_mae(model, data: DataBundle, cfg: Config, idx, bs=1024, seed=123, ratio=None, span=None):
    """Reconstruction quality on held-out spectra with a FIXED mask (comparable across epochs)."""
    dev = data.dev
    model.eval()
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    se, var, cnt, hub = 0.0, 0.0, 0, 0.0
    for s in range(0, len(idx), bs):
        b = torch.as_tensor(idx[s:s + bs], device=dev)
        x, v = data.X_t[b], data.M_t[b]
        m = make_span_mask(v, ratio or cfg.mask_ratio, span or cfg.mask_span, gen=gen)
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=data.use_amp):
            p = model(x, v, m)
        d = (p.float() - x)[m]
        se += float((d ** 2).sum())
        var += float((x[m] ** 2).sum())
        cnt += int(m.sum())
        hub += float(mae_loss(p, x, m)) * int(m.sum())
    return dict(huber=hub / cnt, mse=se / cnt, r2_masked=1 - se / var)


def pretrain(model, data: DataBundle, cfg: Config, idx_tr=None, epochs=None, verbose=True):
    """Pre-train on TRAIN spectra only, without labels (validation spectra only monitor quality)."""
    dev, rng = data.dev, data.rng
    idx_tr = data.idx_train if idx_tr is None else idx_tr
    epochs = epochs or cfg.pretrain_epochs
    bs, lr = cfg.pretrain_bs, cfg.pretrain_lr
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05, betas=(0.9, 0.95))
    steps_per_epoch = max(1, len(idx_tr) // bs)
    total, warm = epochs * steps_per_epoch, max(1, int(0.05 * epochs * steps_per_epoch))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    scaler = torch.amp.GradScaler("cuda", enabled=data.use_amp)
    hist, t0 = [], time.time()
    val_idx = data.idx_val[: min(len(data.idx_val), 5000)]
    for ep in range(epochs):
        model.train()
        perm = torch.as_tensor(rng.permutation(idx_tr), device=dev)
        tl = 0.0
        for s in range(steps_per_epoch):
            b = perm[s * bs:(s + 1) * bs]
            x, v = data.X_t[b], data.M_t[b]
            m = make_span_mask(v, cfg.mask_ratio, cfg.mask_span)
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=data.use_amp):
                p = model(x, v, m)
            loss = mae_loss(p, x, m)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tl += float(loss.detach())
        ev = eval_mae(model, data, cfg, val_idx)
        hist.append(dict(epoch=ep + 1, train_huber=tl / steps_per_epoch, **{f"val_{k}": v for k, v in ev.items()}))
        if verbose:
            print(f"epoch {ep+1:3d}/{epochs} | train {tl/steps_per_epoch:.4f} | val huber {ev['huber']:.4f} | "
                  f"val R2(masked) {ev['r2_masked']:.3f} | {time.time()-t0:.0f}s")
    return hist


def load_or_train_backbone(data: DataBundle, cfg: Config):
    """Return (mae, frozen_encoder, history). Reuses the cached checkpoint unless force_retrain."""
    mae = build_mae(data, cfg)
    tmp = n_params(mae.encoder), n_params(mae.decoder)
    print(f"Backbone params: {tmp[0]/1e6:.3f} M | decoder: {tmp[1]/1e3:.1f} K")

    history, loaded = [], False
    if cfg.ckpt_path.exists() and not cfg.force_retrain:
        ck = torch.load(cfg.ckpt_path, map_location=data.dev, weights_only=False)
        if ck.get("arch") == cfg.arch:
            mae.load_state_dict(ck["model"])
            history = ck.get("history", [])
            loaded = True
            print("Loaded cached backbone:", cfg.ckpt_path)
        else:
            print("Cached checkpoint has a different architecture -> retraining.")
    if not loaded:
        history = pretrain(mae, data, cfg)
        torch.save(dict(model=mae.state_dict(), arch=cfg.arch, history=history), cfg.ckpt_path)

    encoder = mae.encoder.eval()
    for p in encoder.parameters():
        p.requires_grad = False
    return mae, encoder, history


@torch.no_grad()
def reconstruct(mae: MaskedSpectralAutoencoder, data: DataBundle, cfg: Config, idx_list, seed=7):
    gen = torch.Generator(device=data.dev)
    gen.manual_seed(seed)
    b = torch.as_tensor(idx_list, device=data.dev)
    x, v = data.X_t[b], data.M_t[b]
    m = make_span_mask(v, cfg.mask_ratio, cfg.mask_span, gen=gen)
    mae.eval()
    p = mae(x, v, m).float()
    return x.cpu().numpy(), p.cpu().numpy(), m.cpu().numpy(), v.cpu().numpy()


def pick_reconstruction_examples(data: DataBundle):
    """One held-out test spectrum for mixture sizes N = 1, 3, 6 (when available)."""
    return [data.idx_test[np.flatnonzero(data.NCOMP[data.idx_test] == k)[0]]
            for k in (1, 3, 6) if (data.NCOMP[data.idx_test] == k).any()]
