#  Spectral Foundation Model (SFM) for Multi-Gas FTIR Analysis
*(3 M spectra, 257 channels, 2083–7143 cm⁻¹, 12 gases)*

**This repository is the modular version of the `si-ware-eda` notebook .**
--- 
##  Problem Statement
 Quantitative and qualitative analysis of complex gas mixtures using Fourier-Transform Infrared (FTIR) spectroscopy is often hindered by severe spectral overlaps, environmental noise, baseline drifts, and high data labeling costs. Conventional chemometric methods struggle to generalize across diverse multi-gas scenarios ($0 \le N \le 10$ gases) without massive amounts of fully labeled empirical data. This project addresses this challenge by introducing a **Spectral Foundation Model (SFM)** leveraging self-supervised pre-training on large-scale synthetic spectra to learn robust representations, enabling accurate multi-gas identification and concentration estimation even with minimal labeled data. 

---

## 📌 Pipeline Stages

| Stage | What it does | Module |
| :--- | :--- | :--- |
| **Data** | Load HDF5 shards, build targets, **group-level** 80/10/10 split, 10 % label budget, absorbance preprocessing | `sfm/data.py`, `sfm/preprocessing.py` |
| **Step 3** | 1D Conv-Transformer backbone + Masked Spectral Autoencoder (span masking, 15–30 %) | `sfm/model.py`, `sfm/pretrain.py`, `sfm/embeddings.py` |
| **Step 4** | Frozen backbone + multi-label / regression head trained on 10 % of the labels, data-efficiency curve | `sfm/train_head.py`, `sfm/metrics.py` |
| **LLM layer** | JSON report $\rightarrow$ safety knowledge base $\rightarrow$ LLM (or offline template) $\rightarrow$ plain-language advice | `sfm/advisory.py`, `sfm/scenarios.py` |
| **Step 5** | PLSR and physics-informed NNLS baselines, noisy / drifted / shifted test sets, severity sweeps | `sfm/baselines.py`, `sfm/degrade.py`, `sfm/benchmark.py` |
| **Outputs** | Figures, CSVs, checkpoints, interactive `report.html` | `sfm/plots.py`, `sfm/report.py` |

---

## 📂 Project Structure

```text
si-ware-sfm/
├── run_pipeline.py          # entry point: runs everything end to end
├── requirements.txt
├── .env.example             # copy to .env and edit
├── sfm/
│   ├── config.py            # ALL settings in one dataclass
│   ├── utils.py             # seeding, device, figure saving
│   ├── data.py              # loading, split, label budget, tensors  -> DataBundle
│   ├── preprocessing.py     # transmission -> normalised absorbance
│   ├── model.py             # encoder, masked autoencoder, heads
│   ├── pretrain.py          # masking, pre-training loop, checkpoint cache
│   ├── embeddings.py        # replicate retrieval + t-SNE / UMAP
│   ├── train_head.py        # head losses, training, prediction, label-fraction curve
│   ├── metrics.py           # threshold tuning + F1 / AUC / R² / MAE
│   ├── advisory.py          # safety KB, report builder, LLM call, offline fallback
│   ├── scenarios.py         # application scenarios A–D and single-spectrum demo
│   ├── baselines.py         # PLSR and physics-informed NNLS
│   ├── degrade.py           # drift / noise / x-shift toolbox
│   ├── benchmark.py         # scenarios, sweeps, per-N breakdown, scorecard
│   ├── plots.py             # matplotlib figures
│   └── report.py            # self-contained HTML report
├── scripts/make_fake_data.py   # tiny fake dataset for smoke tests
└── tests/test_smoke.py         # unit tests (no dataset needed)
```

---

## ⚙️ 1. Installation

> **Requires Python 3.10+**

```bash
git clone <your-repo-url> si-ware-sfm
cd si-ware-sfm

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# (GPU users) install the CUDA build of PyTorch first: [https://pytorch.org/get-started/locally/](https://pytorch.org/get-started/locally/)
pip install -r requirements.txt

```

---

## 📊 2. Data Layout

Point `SIWARE_ROOT` to a folder with this structure (same as the Kaggle dataset `synthetic_poc`):

```text
synthetic_poc/
├── components.json
└── data/
    ├── spectra_000.h5
    ├── spectra_001.h5
    └── ...

```

*Optional files from the EDA notebook are used automatically if found in `SIWARE_EDA_OUT`:*

`group_split.npz` (reuse the exact same split) and `findings.json` (per-gas limits of detection).

---

## 🔧 3. Configuration

```bash
cp .env.example .env     # then edit the values

```

| Environment Variable | Meaning |
| --- | --- |
| `SIWARE_ROOT` | dataset folder (you can download it through drive) |
| `SIWARE_OUT` | where outputs are written (default `outputs/sfm`) |
| `SIWARE_EDA_OUT` | optional EDA outputs (default `outputs/analysis`) |
| `BLUESMINDS_API_KEY` | optional, enables the real LLM advisory; without it an offline template is used |
| `LLM_BASE_URL`, `LLM_MODEL` | optional, any OpenAI-compatible endpoint / model |

*Model, training and benchmark hyper-parameters are fields of `Config` in `sfm/config.py`.*

---

## 🚀 4. Running

* **Smoke test without the real data** (about a minute on CPU, results are meaningless — it only checks that the code runs):
```bash
python scripts/make_fake_data.py --out data/fake_poc --groups 400
python run_pipeline.py --quick --root data/fake_poc --out outputs/fake_run --no-llm

```


* **Quick run on the real data** (1 shard, 2 + 3 epochs):
```bash
python run_pipeline.py --quick

```


* **Full run:**
```bash
python run_pipeline.py                      # uses paths from .env
python run_pipeline.py --root /path/to/synthetic_poc --out outputs/sfm

```



### Available Flags:

| Flag | Effect |
| --- | --- |
| `--quick` | tiny run for debugging |
| `--force-retrain` | ignore the cached `sfm_backbone.pt` and pre-train again |
| `--label-curve` | also run the data-efficiency curve (1 / 3 / 10 / 30 % labels, slower) |
| `--no-llm` | never call the LLM, always use the offline template |
| `--batch-size N` | override the pre-training / head batch size (use e.g. 32 if you run out of memory) |
| `--root`, `--out`, `--eda-out`, `--seed` | override paths / seed |

> 💡 **Pre-training is cached:** if `sfm_backbone.pt` exists in the output folder and the architecture matches, it is reused, so re-runs skip straight to the head training.
> 🧪 **Unit tests (no dataset needed):** `pytest -q`

---

## 📦 5. Outputs

Everything is written to `SIWARE_OUT`:

| Output File / Directory | Content |
| --- | --- |
| `sfm_backbone.pt` | pre-trained masked-autoencoder weights |
| `heads.pt` | trained head weights (4 variants) |
| `run_config.json`, `preproc_channel_mean.npy` | thresholds, architecture, preprocessing statistics (needed for deployment) |
| `step4_head_comparison.csv` | pre-trained vs random backbone at 10 % labels |
| `step5_benchmark_scenarios.csv`, `step5_sweeps.csv`, `step5_scorecard.csv`, `step5_clean_summary.csv` | benchmark results |
| `figs/*.png` | all figures |
| `report.html` | self-contained interactive report (open it in any browser) |

---

## ⚠️ 6. Notes

* The 10 % label budget is applied to **train groups**, never to rows: the 3 replicates of a group always stay together.
* The safety thresholds in the advisory layer are **illustrative**. This is a research prototype, not a certified safety device.
* The "Limitations" section of `report.html` is static text (`LIMITATIONS` in `sfm/report.py`) — update it after your own runs.

```

```