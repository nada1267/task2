
# Synthetic FTIR Gas Mixture Spectra Dataset

This repository contains a large-scale dataset of **3,000,000 synthetic Fourier-Transform Infrared (FTIR) spectra** generated for gas-phase quantitative analysis and component identification.

The dataset models complex gas mixtures (0 ≤ N ≤ 10 gases) using high-resolution line-by-line spectroscopy combined with realistic instrument degradation and environmental perturbations.

---

## 📁 Accessing the Dataset & Generation Materials

Due to GitHub's file size limits (~2.37 GB total size), the raw dataset files, generation notebook, and generation presentation are hosted externally on Google Drive:

* 📁 **Full Dataset on Google Drive:** [Download Dataset from Google Drive](https://drive.google.com/drive/folders/1P2ZyuGoNLDCG6yZlj3VemRlHUknZm3_2)
* 📓 **Generation Notebook:** Included in the GitHub Repo (`generation_notebook.ipynb`) for reproducing or extending the spectrum generation pipeline.
* 📊 **Generation Presentation:** Available in the Repo (`generation_presentation.pptx` / `.pdf`) explaining the theoretical baseline, optical modeling parameters, and synthesis methodology.

---

## 📊 Dataset Overview

* **Total Spectra:** 3,000,000 training spectra (no pre-defined test split; split by `group_id`).
* **Spectral Resolution / Channels:** 257 spectral channels per spectrum, provided in groups of 3 rows sharing identical gas compositions.
* **Target Gases (12 Molecules):** 
  `CO2`, `H2O`, `CH4`, `CO`, `NH3`, `N2O`, `C2H2`, `HCN`, `H2S`, `SO2`, `NO2`, `HCl`
* **Physical Modeling Basis:** 
  * HITRAN line-by-line database (via **HAPI**).
  * Temperature T = 296.0 K, Pressure p = 1.0 atm, Path length L = 1000.0 cm.
  * Beer-Lambert absorption physics.
* **Instrument Simulation:**
  * Sinc Instrumental Line Shape (ILS).
  * Spectral Resolution: 40 cm⁻¹ (OPD = 1 / (2 × res) = 0.01250 cm).
* **Real-world Noise & Perturbations:**
  * Baseline drift (Polynomial + Low-frequency Sinusoid).
  * X-axis shifts and stretching.
  * Additive & Multiplicative Gaussian noise (SNR = 500 - 3000).

---

## 📂 Repository & File Structure

```text
├── components.json         # Mapping of target gas molecules, CAS numbers, and HITRAN IDs
├── manifest.json           # File manifest containing SHA256 checksums and file sizes
├── xsec_12gases.npz        # Compressed NumPy file containing absorption cross-sections for the 12 target gases
├── hitran_data/            # Directory containing raw molecular line-by-line absorption data from HITRAN
└── data/                   # HDF5 spectra files (Available on Google Drive)
    ├── spectra_0000.h5
    ├── spectra_0001.h5
    └── ... (100 HDF5 files total, ~25 MB each)

```

---

## 👥 Author & Generation

This dataset, along with its simulation pipeline notebook and generation presentation, was created and maintained by **ENG: Nada Ayman**.

For inquiries or suggestions regarding the dataset generation, feel free to open an issue or reach out directly via [na6513210@gmail.com](mailto:na6513210@gmail.com).

```

<FollowUp label="هل ظهرت الرموز بشكل سليم الآن بعد هذا التعديل على جيت هب؟" query="هل ظهرت الرموز بشكل سليم الآن بعد هذا التعديل على جيت هب؟"/>

```
