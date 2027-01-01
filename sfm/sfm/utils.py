"""Small helpers: seeding, device selection, figure saving, table printing."""
from __future__ import annotations

import os
import random

import matplotlib

matplotlib.use("Agg")  # headless: figures are saved to disk, never shown
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> tuple[torch.device, bool]:
    """Return (device, use_amp). Mixed precision is only used on CUDA."""
    use_cuda = torch.cuda.is_available()
    return torch.device("cuda" if use_cuda else "cpu"), use_cuda


def savefig(cfg, name: str) -> None:
    plt.tight_layout()
    path = cfg.fig_dir / f"{name}.png"
    plt.savefig(path, dpi=110, bbox_inches="tight")
    plt.close()
    print(f"  [figure] {path}")


def show(obj, digits: int = 3) -> None:
    """Print a DataFrame / object nicely (replacement for notebook display())."""
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 50)
    if isinstance(obj, pd.DataFrame):
        print(obj.round(digits).to_string())
    else:
        print(obj)


def load_dotenv_if_available() -> None:
    """Load a local .env file (API keys, paths) if python-dotenv is installed."""
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    os.environ.setdefault("PYTHONHASHSEED", "0")
