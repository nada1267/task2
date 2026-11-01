\# Synthetic FTIR Gas Mixture Spectra Dataset

&nbsp;

This repository contains a large-scale dataset of \*\*3,000,000 synthetic Fourier-Transform Infrared (FTIR) spectra\*\* generated for gas-phase quantitative analysis and component identification.

&nbsp;

The dataset models complex gas mixtures ($0\leq N\leq 10$ gases) using high-resolution line-by-line spectroscopy combined with realistic instrument degradation and environmental perturbations.

&nbsp;

\---

&nbsp;

\#\#  Accessing the Dataset & Generation Materials

&nbsp;

Due to GitHub's file size limits (\~2.37 GB total size), the raw dataset files, generation notebook, and generation presentation are hosted externally on Google Drive:

&nbsp;

\* 📁 \*\*Full Dataset on Google Drive:\*\* \[Download Dataset from Google Drive\](https\://drive.google.com/drive/folders/1P2ZyuGoNLDCG6yZlj3VemRlHUknZm3\_2)

\* 📓 \*\*Generation Notebook:\*\* Included in the GitHub Reop(\`generation\_notebook.ipynb\`) for reproducing or extending the spectrum generation pipeline.

\* 📊 \*\*Generation Presentation:\*\* Available in the Reop (\`generation\_presentation.pptx\` / \`.pdf\`) explaining the theoretical baseline, optical modeling parameters, and synthesis methodology.

&nbsp;

\---

&nbsp;

\#\# 📊 Dataset Overview

&nbsp;

\* \*\*Total Spectra:\*\* 3,000,000 training spectra (no pre-defined test split; split by \`group\_id\`).

\* \*\*Spectral Resolution / Channels:\*\* 257 spectral channels per spectrum, provided in groups of 3 rows sharing identical gas compositions.

\* \*\*Target Gases (12 Molecules):\*\*&nbsp;

&nbsp;&nbsp;\`CO2\`, \`H2O\`, \`CH4\`, \`CO\`, \`NH3\`, \`N2O\`, \`C2H2\`, \`HCN\`, \`H2S\`, \`SO2\`, \`NO2\`, \`HCl\`

\* \*\*Physical Modeling Basis:\*\*&nbsp;

&nbsp;&nbsp;\* HITRAN line-by-line database (via \*\*HAPI\*\*).

&nbsp;&nbsp;\* Temperature $T=296.0K$, Pressure $p=1.0atm$, Path length $L=1000.0cm$.

&nbsp;&nbsp;\* Beer-Lambert absorption physics.

\* \*\*Instrument Simulation:\*\*

&nbsp;&nbsp;\* Sinc Instrumental Line Shape (ILS).

&nbsp;&nbsp;\* Spectral Resolution: $40c{m}^{-1}$ ($OPD=\frac{1}{2\times res}=0.01250cm$).

\* \*\*Real-world Noise & Perturbations:\*\*

&nbsp;&nbsp;\* Baseline drift (Polynomial \+ Low-frequency Sinusoid).

&nbsp;&nbsp;\* X-axis shifts and stretching.

&nbsp;&nbsp;\* Additive & Multiplicative Gaussian noise ($SNR=500-3000$).

&nbsp;

\---

&nbsp;

\#\# 📂 Repository & File Structure

&nbsp;

\`\`\`

├── components.json         \# Mapping of target gas molecules, CAS numbers, and HITRAN IDs\[cite: 2\]

├── manifest.json           \# File manifest containing SHA256 checksums and file sizes\[cite: 3\]

├── xsec\_12gases.npz        \# Compressed NumPy file containing absorption cross-sections for the 12 target gases

├── hitran\_data/            \# Directory containing raw molecular line-by-line absorption data from HITRAN

└── data/                   \# HDF5 spectra files (Available on Google Drive)

&nbsp;&nbsp;&nbsp;&nbsp;├── spectra\_0000.h5

&nbsp;&nbsp;&nbsp;&nbsp;├── spectra\_0001.h5

&nbsp;&nbsp;&nbsp;&nbsp;└── ... (100 HDF5 files total, \~25 MB each)

&nbsp;

\`\`\`

&nbsp;

\#\# 👥 Author & Generation

&nbsp;

This dataset, along with its simulation pipeline notebook and generation presentation, was created and maintained by \*\*ENG:Nada Ayman\*\*.

&nbsp;

&nbsp;&nbsp;

&nbsp;

For inquiries or suggestions regarding the dataset generation, feel free to open an issue or reach out directly via [na6513210@gmail.com](mailto:na6513210@gmail.com).

&nbsp;