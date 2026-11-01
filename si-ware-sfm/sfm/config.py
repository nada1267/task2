"""Central configuration for the whole pipeline.

Every tunable setting lives here. Paths can be overridden with environment
variables (or a .env file) or with CLI flags in ``run_pipeline.py``.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env_path(name: str, default: str) -> Path:
    return Path(os.environ.get(name, default))


@dataclass
class Config:
    # ---------------------------------------------------------------- run mode
    quick: bool = False                 # True -> tiny run for debugging / smoke tests

    # ------------------------------------------------------------------- paths
    # ROOT must contain  components.json  and  data/spectra_*.h5
    root: Path = field(default_factory=lambda: _env_path("SIWARE_ROOT", "data/synthetic_poc"))
    out: Path = field(default_factory=lambda: _env_path("SIWARE_OUT", "outputs/sfm"))
    # Optional files produced by the EDA notebook (group_split.npz, findings.json)
    eda_out: Path = field(default_factory=lambda: _env_path("SIWARE_EDA_OUT", "outputs/analysis"))

    # ------------------------------------------------------------- general
    seed: int = 0
    n_shards: int = 5                   # EDA: 5 shards (150k spectra) are representative
    label_fraction: float = 0.10        # Step 4: fraction of TRAIN groups that are labelled
    internal_val_frac: float = 0.10     # part of labelled pool kept for early stopping / thresholds
    expected_gases: int = 12

    # ---------------------------------------------------------------- backbone
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 512
    dropout: float = 0.1

    # ------------------------------------------- masked spectral autoencoder (Step 3)
    mask_ratio: tuple = (0.15, 0.30)    # per-spectrum ratio drawn uniformly from this range
    mask_span: int = 4                  # channels per masked block (1 = independent channels)
    pretrain_epochs: int = 20
    pretrain_bs: int = 256
    pretrain_lr: float = 5e-4

    # ------------------------------------------------------------ head (Step 4)
    head_epochs: int = 40
    head_bs: int = 256
    head_lr: float = 2e-3
    lod_weight: float = 0.2             # weight of "present but below LOD" presence labels
    run_label_fraction_curve: bool = False

    # -------------------------------------------------------- benchmark (Step 5)
    eval_n: int | None = None           # None = whole test split; or an int to subsample
    sweep_n: int = 3000                 # spectra per severity level in robustness sweeps
    force_retrain: bool = False         # ignore cached backbone checkpoint
    library_source: str = "train_full"  # "train_full" or "labeled_pool"
    nc_grid: tuple = (10, 20, 30, 40)   # PLSR components

    # --------------------------------------------------------------- LLM layer
    use_llm: bool = True                # False -> always use the offline rule-based template
    llm_model: str = field(default_factory=lambda: os.environ.get("LLM_MODEL", "openai/gpt-oss-20b"))
    llm_base_url: str = field(default_factory=lambda: os.environ.get("LLM_BASE_URL", "https://api.bluesminds.com/v1"))
    llm_key_env: str = "BLUESMINDS_API_KEY"

    def __post_init__(self):
        self.root, self.out, self.eda_out = Path(self.root), Path(self.out), Path(self.eda_out)
        if self.quick:
            self.n_shards, self.pretrain_epochs, self.head_epochs = 1, 2, 3
            self.eval_n, self.sweep_n = 1500, 600
        self.out.mkdir(parents=True, exist_ok=True)
        self.fig_dir.mkdir(parents=True, exist_ok=True)

    # ----------------------------------------------------------- derived paths
    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def fig_dir(self) -> Path:
        return self.out / "figs"

    @property
    def ckpt_path(self) -> Path:
        return self.out / "sfm_backbone.pt"

    @property
    def arch(self) -> dict:
        """Architecture fingerprint stored inside the checkpoint (used to validate the cache)."""
        return dict(d=self.d_model, layers=self.n_layers, heads=self.n_heads,
                    dff=self.d_ff, span=self.mask_span, ratio=self.mask_ratio)
