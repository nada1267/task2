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
    """
    Generate random block masks for spectral channels.

    Args:
        valid: Boolean tensor (B, L) indicating valid spectral channels.
        ratio_range: Minimum and maximum masking ratios.
        span: Number of consecutive channels in each masking block.
        gen: Optional random generator for reproducibility.

    Returns:
        Boolean tensor (B, L), where True indicates a hidden channel.
    """
    B, Lc = valid.shape

    # Calculate the number of blocks needed to cover all spectral channels.
    nb = math.ceil(Lc / span)

    lo, hi = ratio_range

    # Randomly select a masking ratio for each spectrum.
    ratio = lo + (hi - lo) * torch.rand(B, device=valid.device, generator=gen)

    # Determine how many blocks will be masked in each spectrum.
    k = (ratio * nb).round().clamp(min=1).long()

    # Generate random rankings for blocks.
    # The lowest k ranks will be selected for masking.
    ranks = torch.rand(B, nb, device=valid.device, generator=gen).argsort(1).argsort(1)

    # Select the blocks that should be masked.
    blocks = ranks < k[:, None]

    # Expand each block into consecutive spectral channels.
    m = blocks.repeat_interleave(span, dim=1)[:, :Lc]

    if span > 1:
        # Apply a random shift to avoid fixed block boundaries.
        shift = int(torch.randint(0, span, (1,), device=valid.device, generator=gen))
        m = torch.roll(m, shifts=shift, dims=1)

    # Mask only valid spectral channels.
    return m & valid


def mae_loss(pred, x, masked):
    """
    Calculate reconstruction loss only on masked spectral channels.

    pred: Reconstructed spectral values.
    x: Original spectral values.
    masked: Boolean mask identifying hidden channels.
    """

    # Calculate Smooth L1 (Huber) loss for each spectral channel.
    l = Fnn.smooth_l1_loss(pred.float(), x, reduction="none", beta=1.0)

    # Ignore visible channels and calculate the average loss over masked channels.
    return (l * masked).sum() / masked.sum().clamp(min=1)


@torch.no_grad()
def eval_mae(model, data: DataBundle, cfg: Config, idx, bs=1024, seed=123):
    """
    Evaluate reconstruction performance on held-out validation spectra.

    A fixed random mask is used to ensure that evaluation results
    are comparable across different training epochs.

    No gradients are calculated during evaluation.
    """

    dev = data.dev
    model.eval()

    # Create a fixed random generator for reproducible evaluation masks.
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    # Initialize evaluation metrics.
    se, var, cnt, hub = 0.0, 0.0, 0, 0.0

    # Process validation data in batches.
    for s in range(0, len(idx), bs):

        # Move the current batch indices to the selected device.
        b = torch.as_tensor(idx[s:s + bs], device=dev)

        # Retrieve original spectra and their valid-channel masks.
        x, v = data.X_t[b], data.M_t[b]

        # Generate a fixed masking pattern for this batch.
        m = make_span_mask(v, cfg.mask_ratio, cfg.mask_span, gen=gen)

        # Perform reconstruction using mixed precision when enabled.
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=data.use_amp):
            p = model(x, v, m)

        # Calculate reconstruction errors only on masked channels.
        d = (p.float() - x)[m]

        # Accumulate squared reconstruction errors.
        se += float((d ** 2).sum())

        # Accumulate squared original values for the R2 calculation.
        var += float((x[m] ** 2).sum())

        # Count the total number of masked channels.
        cnt += int(m.sum())

        # Accumulate the weighted Huber loss.
        hub += float(mae_loss(p, x, m)) * int(m.sum())

    # Return the average reconstruction metrics.
    return dict(
        huber=hub / cnt,
        mse=se / cnt,
        r2_masked=1 - se / var
    )


def pretrain(model, data: DataBundle, cfg: Config):
    """
    Pre-train the Masked Spectral Autoencoder using training spectra only.

    The model learns spectral representations by reconstructing masked
    spectral channels without using gas concentration labels.
    """

    dev, rng = data.dev, data.rng

    # Read pre-training hyperparameters from the configuration.
    epochs, bs, lr = cfg.pretrain_epochs, cfg.pretrain_bs, cfg.pretrain_lr

    # Initialize the AdamW optimizer.
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=0.05,
        betas=(0.9, 0.95)
    )

    # Calculate the number of complete batches in each epoch.
    steps_per_epoch = len(data.idx_train) // bs

    # Calculate total training steps and warm-up steps.
    total = epochs * steps_per_epoch
    warm = max(1, int(0.05 * epochs * steps_per_epoch))

    # Use linear warm-up followed by cosine learning-rate decay.
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1, (s + 1) / warm) *
        0.5 * (1 + math.cos(math.pi * min(1.0, s / total)))
    )

    # Initialize gradient scaling for mixed-precision training.
    scaler = torch.amp.GradScaler("cuda", enabled=data.use_amp)

    hist, t0 = [], time.time()

    # Use a subset of validation spectra to monitor reconstruction quality.
    val_idx = data.idx_val[: min(len(data.idx_val), 5000)]

    # Start the pre-training loop.
    for ep in range(epochs):

        model.train()

        # Randomly shuffle training spectrum indices at the beginning of each epoch.
        perm = torch.as_tensor(rng.permutation(data.idx_train), device=dev)

        tl = 0.0

        # Iterate over training batches.
        for s in range(steps_per_epoch):

            # Select the current batch.
            b = perm[s * bs:(s + 1) * bs]

            # Load original spectra and valid-channel masks.
            x, v = data.X_t[b], data.M_t[b]

            # Randomly hide spectral blocks to create the MAE training task.
            m = make_span_mask(v, cfg.mask_ratio, cfg.mask_span)

            # Forward pass through the Masked Spectral Autoencoder.
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=data.use_amp):
                p = model(x, v, m)

            # Calculate reconstruction loss on masked channels only.
            loss = mae_loss(p, x, m)

            # Reset gradients before backpropagation.
            opt.zero_grad(set_to_none=True)

            # Scale the loss and calculate gradients.
            scaler.scale(loss).backward()

            # Unscale gradients before applying gradient clipping.
            scaler.unscale_(opt)

            # Prevent excessively large gradients.
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            # Update model parameters.
            scaler.step(opt)
            scaler.update()

            # Update the learning rate.
            sched.step()

            # Accumulate training loss.
            tl += float(loss.detach())

        # Evaluate the model after completing the current epoch.
        ev = eval_mae(model, data, cfg, val_idx)

        # Save training and validation metrics for this epoch.
        hist.append(
            dict(
                epoch=ep + 1,
                train_huber=tl / steps_per_epoch,
                **{f"val_{k}": v for k, v in ev.items()}
            )
        )

        # Print training progress and evaluation results.
        print(
            f"epoch {ep+1:3d}/{epochs} | "
            f"train {tl/steps_per_epoch:.4f} | "
            f"val huber {ev['huber']:.4f} | "
            f"val R2(masked) {ev['r2_masked']:.3f} | "
            f"{time.time()-t0:.0f}s"
        )

    return hist


def load_or_train_backbone(data: DataBundle, cfg: Config):
    """
    Load a previously trained MAE checkpoint or train a new backbone.

    Returns:
        mae: The complete Masked Spectral Autoencoder.
        encoder: The frozen spectral encoder.
        history: Training history.
    """

    # Build the Masked Spectral Autoencoder architecture.
    mae = build_mae(data, cfg)

    # Count the parameters in the encoder and decoder.
    tmp = n_params(mae.encoder), n_params(mae.decoder)

    print(
        f"Backbone params: {tmp[0]/1e6:.3f} M | "
        f"decoder: {tmp[1]/1e3:.1f} K"
    )

    history, loaded = [], False

    # Check whether a checkpoint already exists and retraining is not forced.
    if cfg.ckpt_path.exists() and not cfg.force_retrain:

        # Load the saved checkpoint onto the selected device.
        ck = torch.load(cfg.ckpt_path, map_location=data.dev, weights_only=False)

        # Verify that the saved checkpoint matches the current architecture.
        if ck.get("arch") == cfg.arch:

            # Restore the saved model parameters.
            mae.load_state_dict(ck["model"])

            # Restore previous training history.
            history = ck.get("history", [])

            loaded = True
            print("Loaded cached backbone:", cfg.ckpt_path)

        else:
            # Retrain if the saved checkpoint uses a different architecture.
            print("Cached checkpoint has a different architecture -> retraining.")

    # Train a new model if no compatible checkpoint was loaded.
    if not loaded:

        history = pretrain(mae, data, cfg)

        # Save model weights, architecture information, and training history.
        torch.save(
            dict(
                model=mae.state_dict(),
                arch=cfg.arch,
                history=history
            ),
            cfg.ckpt_path
        )

    # Switch the encoder to evaluation mode.
    encoder = mae.encoder.eval()

    # Freeze encoder parameters to prevent further training.
    for p in encoder.parameters():
        p.requires_grad = False

    return mae, encoder, history


@torch.no_grad()
def reconstruct(mae: MaskedSpectralAutoencoder, data: DataBundle, cfg: Config, idx_list, seed=7):
    """
    Reconstruct selected spectra using the trained Masked Spectral Autoencoder.

    Returns:
        Original spectra, reconstructed spectra, masking patterns,
        and valid-channel masks as NumPy arrays.
    """

    # Create a reproducible random generator.
    gen = torch.Generator(device=data.dev)
    gen.manual_seed(seed)

    # Convert selected spectrum indices into a tensor.
    b = torch.as_tensor(idx_list, device=data.dev)

    # Retrieve original spectra and valid-channel masks.
    x, v = data.X_t[b], data.M_t[b]

    # Generate random masked spectral channels.
    m = make_span_mask(v, cfg.mask_ratio, cfg.mask_span, gen=gen)

    # Set the model to evaluation mode.
    mae.eval()

    # Reconstruct the masked spectra.
    p = mae(x, v, m).float()

    # Return the results as NumPy arrays on the CPU.
    return (
        x.cpu().numpy(),
        p.cpu().numpy(),
        m.cpu().numpy(),
        v.cpu().numpy()
    )


def pick_reconstruction_examples(data: DataBundle):
    """
    Select one held-out test spectrum for each mixture size:
    N = 1, N = 3, and N = 6, when available.

    This provides examples for visualizing reconstruction quality
    across different numbers of gas components.
    """

    return [
        data.idx_test[np.flatnonzero(data.NCOMP[data.idx_test] == k)[0]]
        for k in (1, 3, 6)
        if (data.NCOMP[data.idx_test] == k).any()
    ]