
"""
Small helper functions for:
- Setting random seeds for reproducibility.
- Selecting the available computing device (GPU or CPU).
- Saving figures to disk.
- Printing DataFrames and other objects in a readable format.
- Loading environment variables from a local .env file.
"""

from __future__ import annotations

import os
import random

# Use a non-interactive backend because figures are saved to files
# instead of being displayed directly in the notebook.
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch


def set_seed(seed: int) -> None:
    """
    Set random seeds to make experiments reproducible.

    Seeds are applied to Python, NumPy, and PyTorch.
    If CUDA is available, all GPU random generators are seeded as well.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Set the seed for all available CUDA devices.
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> tuple[torch.device, bool]:
    """
    Detect the available computing device.

    Returns:
        device: CUDA GPU if available, otherwise CPU.
        use_amp: Whether mixed precision can be used.
                 Mixed precision is enabled only when CUDA is available.
    """
    use_cuda = torch.cuda.is_available()

    return torch.device("cuda" if use_cuda else "cpu"), use_cuda


def savefig(cfg, name: str) -> None:
    """
    Save the current Matplotlib figure as a PNG file.

    Args:
        cfg: Configuration object containing the figure directory.
        name: Name of the output figure without the file extension.
    """

    # Adjust the layout to prevent overlapping elements.
    plt.tight_layout()

    # Construct the output file path.
    path = cfg.fig_dir / f"{name}.png"

    # Save the figure with 110 DPI and remove unnecessary whitespace.
    plt.savefig(path, dpi=110, bbox_inches="tight")

    # Close the figure to release memory.
    plt.close()

    print(f"  [figure] {path}")


def show(obj, digits: int = 3) -> None:
    """
    Print a DataFrame or another object in a readable format.

    Args:
        obj: DataFrame or object to be printed.
        digits: Number of decimal places for DataFrame values.
    """

    # Configure Pandas display settings.
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 50)

    # Round DataFrame values and print them as a formatted table.
    if isinstance(obj, pd.DataFrame):
        print(obj.round(digits).to_string())
    else:
        # Print other objects directly.
        print(obj)


def load_dotenv_if_available() -> None:
    """
    Load environment variables from a local .env file
    if the python-dotenv package is installed.

    If the package is unavailable, the function continues
    without raising an error.
    """

    try:
        # Import and load environment variables from the .env file.
        from dotenv import load_dotenv
        load_dotenv()

    except ImportError:
        # Skip loading if python-dotenv is not installed.
        pass

    # Set the default Python hash seed if it is not already defined.
    os.environ.setdefault("PYTHONHASHSEED", "0")
