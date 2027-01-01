# Spectral Foundation Model (SFM) for Multi-Gas FTIR Analysis

Self-supervised pre-training → multi-gas identification head (+ LLM advisory layer) → benchmark against
classical chemometric methods, on the Si-Ware synthetic FTIR dataset
(3 M spectra, 257 channels, 2083–7143 cm⁻¹, 12 gases).

This repository is the modular version of the `si-ware-eda` notebook (Steps 3 – 5).

| Stage | What it does | Module |
|---|---|---|
| Data | Load HDF5 shards, build targets, **group-level** 80/10/10 split, 10 % label budget, absorbance preprocessing | `sfm/data.py`, `sfm/preprocessing.py` |
| Step 3 | 1D Conv-Transformer backbone + Masked Spectral Autoencoder (span masking, 15–30 %) | `sfm/model.py`, `sfm/pretrain.py`, `sfm/embeddings.py` |
| Step 4 | Frozen backbone + multi-label / regression head trained on 10 % of the labels, data-efficiency curve | `sfm/train_head.py`, `sfm/metrics.py` |
| LLM layer | JSON report → safety knowledge base → LLM (or offline template) → plain-language advice | `sfm/advisory.py`, `sfm/scenarios.py` |
| Tuning | Label-free backbone search, downstream re-ranking, head search (optional `--tune`) | `sfm/tune.py` |
| Step 5 | PLSR and physics-informed NNLS baselines, noisy / drifted / shifted test sets, severity sweeps | `sfm/baselines.py`, `sfm/degrade.py`, `sfm/benchmark.py` |
| Outputs | Figures, CSVs, checkpoints, interactive `report.html` | `sfm/plots.py`, `sfm/report.py` |

## Project structure

```
si-ware-sfm/
├── run_pipeline.py        # entry point: runs everything end to end
├── requirements.txt
├── .env.example           # copy to .env and edit
├── sfm/
│   ├── config.py          # ALL settings in one dataclass
│   ├── utils.py           # seeding, device, figure saving
│   ├── data.py            # loading, split, label budget, tensors  -> DataBundle
│   ├── preprocessing.py   # transmission -> normalised absorbance
│   ├── model.py           # encoder, masked autoencoder, heads
│   ├── pretrain.py        # masking, pre-training loop, checkpoint cache
│   ├── embeddings.py      # replicate retrieval + t-SNE / UMAP
│   ├── train_head.py      # head losses, training, prediction, label-fraction curve
│   ├── tune.py            # hyper-parameter search (backbone, then head)
│   ├── metrics.py         # threshold tuning + F1 / AUC / R² / MAE
│   ├── advisory.py        # safety KB, report builder, LLM call, offline fallback
│   ├── scenarios.py       # application scenarios A–D and single-spectrum demo
│   ├── baselines.py       # PLSR and physics-informed NNLS
│   ├── degrade.py         # drift / noise / x-shift toolbox
│   ├── benchmark.py       # scenarios, sweeps, per-N breakdown, scorecard
│   ├── plots.py           # matplotlib figures
│   └── report.py          # self-contained HTML report
├── scripts/make_fake_data.py   # tiny fake dataset for smoke tests
└── tests/test_smoke.py         # unit tests (no dataset needed)
```

## 1. Installation

Requires **Python 3.10+**.

```bash
git clone <your-repo-url> si-ware-sfm
cd si-ware-sfm

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# (GPU users) install the CUDA build of PyTorch first: https://pytorch.org/get-started/locally/
pip install -r requirements.txt
```

## 2. Data layout

Point `SIWARE_ROOT` to a folder with this structure (same as the Kaggle dataset `synthetic_poc`):

```
synthetic_poc/
├── components.json
└── data/
    ├── spectra_000.h5
    ├── spectra_001.h5
    └── ...
```

Optional files from the EDA notebook are used automatically if found in `SIWARE_EDA_OUT`:
`group_split.npz` (reuse the exact same split) and `findings.json` (per-gas limits of detection).

## 3. Configuration

```bash
cp .env.example .env     # then edit the values
```

| Variable | Meaning |
|---|---|
| `SIWARE_ROOT` | dataset folder (see above) |
| `SIWARE_OUT` | where outputs are written (default `outputs/sfm`) |
| `SIWARE_EDA_OUT` | optional EDA outputs (default `outputs/analysis`) |
| `BLUESMINDS_API_KEY` | optional, enables the real LLM advisory; without it an offline template is used |
| `LLM_BASE_URL`, `LLM_MODEL` | optional, any OpenAI-compatible endpoint / model |

Model, training and benchmark hyper-parameters are fields of `Config` in `sfm/config.py`.

## 4. Running

**Smoke test without the real data** (about a minute on CPU, results are meaningless — it only checks that the code runs):

```bash
python scripts/make_fake_data.py --out data/fake_poc --groups 400
python run_pipeline.py --quick --root data/fake_poc --out outputs/fake_run --no-llm
```

**Quick run on the real data** (1 shard, 2 + 3 epochs):

```bash
python run_pipeline.py --quick
```

**Full run:**

```bash
python run_pipeline.py                    # uses paths from .env
python run_pipeline.py --root /path/to/synthetic_poc --out outputs/sfm
```

Options:

| Flag | Effect |
|---|---|
| `--quick` | tiny run for debugging |
| `--force-retrain` | ignore the cached `sfm_backbone.pt` and pre-train again |
| `--label-curve` | also run the data-efficiency curve (1 / 3 / 10 / 30 % labels, slower) |
| `--tune` | search hyper-parameters first (see section 5); writes `best_config.json` and `tuning_*.csv` |
| `--tune-trials N` | number of random-search trials for the backbone and for the head (default 8 + 8) |
| `--config FILE` | reuse the settings of an earlier `--tune` run (`best_config.json`) without searching again |
| `--no-llm` | never call the LLM, always use the offline template |
| `--batch-size N` | override the pre-training / head batch size (use e.g. 32 if you run out of memory) |
| `--root`, `--out`, `--eda-out`, `--seed` | override paths / seed |

Pre-training is **cached**: if `sfm_backbone.pt` exists in the output folder and the architecture matches, it is
reused, so re-runs skip straight to the head training.

Unit tests (no dataset needed): `pytest -q`

## 5. How the model settings are chosen

Nothing is tuned on the test split. The search (`--tune`) has three stages:

1. **Backbone, label-free.** Random search over width, depth, heads, feed-forward size, dropout, mask ratio, mask span
   and learning rate. Each trial pre-trains for a few epochs on a subset of train spectra and is scored by
   masked-channel R² on *unlabelled* validation spectra with a fixed mask protocol (so different mask settings are comparable).
   The current defaults are always trial 0: a change has to beat them.
2. **Backbone, downstream.** The top candidates are re-ranked with a short head probe on the 10 % labelled pool
   (score = macro AUC − mean MAE of log₁₀ ppm, on the pool's internal validation set), because good reconstruction
   does not guarantee useful features.
3. **Head.** Learning rate, weight decay, LOD weighting and attention heads on the final backbone.

PLSR (number of components) and Physics NNLS (baseline-polynomial degree) are tuned on the **same** validation set with the
**same** score, and a parsimony rule: the simplest setting within 0.005 of the best is kept. So all three methods get a tuning budget.

The 10 % label budget is respected: labels are only used through the labelled pool and its internal validation set.
That set is small, so very close trials are within selection noise (the logs `tuning_*.csv` show every trial).

**Calibrated range.** `log10(ppm)` predictions of all methods are clipped to the range seen in the labelled pool
(`clip_predictions` in `Config`), so no method extrapolates beyond what it was calibrated on.

**Metrics.** Besides F1 and MAE of log₁₀ ppm, figures show the share of estimates *within a factor of 2* (always 0–100 %).
R² is still in the tables and CSV files; it is computed only on spectra where the gas is present and can be negative when
the estimates are worse than predicting that gas's mean concentration. Spectrum plots show physical absorbance −ln(T).

## 6. Outputs

Everything is written to `SIWARE_OUT`:

| File | Content |
|---|---|
| `sfm_backbone.pt` | pre-trained masked-autoencoder weights |
| `heads.pt` | trained head weights (4 variants) |
| `run_config.json`, `preproc_channel_mean.npy` | thresholds, architecture, preprocessing statistics (needed for deployment) |
| `best_config.json`, `tuning_backbone.csv`, `tuning_head.csv` | only with `--tune`: selected settings and every trial |
| `step4_head_comparison.csv` | pre-trained vs random backbone at 10 % labels |
| `step5_benchmark_scenarios.csv`, `step5_sweeps.csv`, `step5_scorecard.csv`, `step5_clean_summary.csv` | benchmark results |
| `figs/*.png` | all figures |
| `report.html` | self-contained interactive report (open it in any browser) |

## 7. Notes

* The 10 % label budget is applied to **train groups**, never to rows: the 3 replicates of a group always stay together.
* The safety thresholds in the advisory layer are **illustrative**. This is a research prototype, not a certified safety device.
* The "Limitations" section of `report.html` is computed from each run's results; nothing in it is hard-coded.
* The LLM text is not checked automatically against the JSON report. Read it before relying on it.
