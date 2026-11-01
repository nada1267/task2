"""Fast unit tests that need no dataset:  pytest -q"""
import numpy as np
import torch

from sfm.advisory import severity_for
from sfm.degrade import degrade
from sfm.pretrain import make_span_mask
from sfm.preprocessing import Preproc, to_absorbance


def test_span_mask_only_hides_valid_channels():
    valid = torch.ones(8, 257, dtype=torch.bool)
    valid[:, :10] = False
    m = make_span_mask(valid, (0.15, 0.30), 4)
    assert not (m & ~valid).any()
    assert 0.05 < m.float().mean() < 0.5


def test_preproc_invalid_channels_are_zero():
    T = np.random.default_rng(0).uniform(0.5, 1.0, (50, 257)).astype(np.float32)
    M = np.ones_like(T, bool)
    M[:, :5] = False
    X = Preproc().fit(T, M)(T, M)
    assert np.all(X[:, :5] == 0)


def test_degrade_keeps_placeholders_at_one():
    T = np.full((4, 257), 0.9, np.float32)
    M = np.ones_like(T, bool)
    M[:, :3] = False
    wn = np.linspace(2083, 7143, 257)
    out = degrade(T, M, wn, drift=0.1, snr=100, shift=10, seed=1)
    assert np.all(out[:, :3] == 1.0) and out.shape == T.shape


def test_severity_tiers():
    assert severity_for("CO2", 400)[0] == "none"
    assert severity_for("CO2", 2500)[0] == "warning"
    assert severity_for("CH4", 30000)[0] == "danger"
