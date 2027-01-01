"""Data loading, group-level split, label budget, preprocessing and device tensors.

Everything the rest of the pipeline needs is returned in ONE ``DataBundle`` object
(this replaces the many notebook globals: ``X_t``, ``PRES``, ``idx_train`` ...).
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

from .config import Config
from .preprocessing import Preproc
from .utils import get_device


@dataclass
class DataBundle:
    cfg: Config
    rng: np.random.Generator
    dev: torch.device
    use_amp: bool
    # --- metadata
    comps: pd.DataFrame
    GAS_IDS: np.ndarray
    GAS: list
    G: int
    WN: np.ndarray
    L: int
    N: int
    # --- raw arrays (numpy)
    T_all: np.ndarray
    M_all: np.ndarray
    PRES: np.ndarray
    LPPM: np.ndarray
    LSC: np.ndarray
    GKEY: np.ndarray
    NCOMP: np.ndarray
    # --- splits
    inv: np.ndarray
    SPLIT: np.ndarray
    idx_train: np.ndarray
    idx_val: np.ndarray
    idx_test: np.ndarray
    tr_groups: np.ndarray
    idx_lab_train: np.ndarray
    idx_lab_val: np.ndarray
    # --- preprocessing / LOD
    pp: Preproc
    X_all: np.ndarray
    LOD: np.ndarray
    BELOW_LOD: np.ndarray
    # --- torch tensors on device
    X_t: torch.Tensor
    M_t: torch.Tensor
    PRES_t: torch.Tensor
    LPPM_t: torch.Tensor
    LSC_t: torch.Tensor
    BLOD_t: torch.Tensor
    PPM_MU_t: torch.Tensor
    PPM_SD_t: torch.Tensor
    SC_MU_t: torch.Tensor
    SC_SD_t: torch.Tensor
    POS_ENC_WN: torch.Tensor
    # --- calibrated concentration range per gas (log10 ppm), from the labelled pool only
    LPPM_LO: np.ndarray
    LPPM_HI: np.ndarray


# ----------------------------------------------------------------------------- loading
def _load_components(root: Path) -> pd.DataFrame:
    comps = pd.DataFrame(json.loads((root / "components.json").read_text()))
    comps["component_id"] = comps["component_id"].astype(int)
    comps = comps.set_index("component_id").sort_index()
    comps["formula_n"] = comps["formula"].astype(str).str.replace(r"\s+", "", regex=True)
    return comps


def _load_shard(path, shard_idx, id2col, G):
    with h5py.File(path, "r") as f:
        T = f["spectra"][:].astype(np.float32)
        M = f["valid_mask"][:].astype(bool)
        gid = f["group_id"][:].astype(np.int64)
        off = f["component_offsets"][:].astype(np.int64)
        ids = f["component_ids"][:].astype(np.int32)
        ppm = f["component_ppm"][:].astype(np.float32)
        sc = f["optical_depth_scale"][:].astype(np.float32)
        wn = f["wavenumbers"][:].astype(np.float64)
    n = len(T)
    lens = np.diff(off)
    row = np.repeat(np.arange(n), lens)
    col = id2col[ids]
    keep = col >= 0
    PRES = np.zeros((n, G), bool)
    LPPM = np.full((n, G), np.nan, np.float32)
    LSC = np.full((n, G), np.nan, np.float32)
    PRES[row[keep], col[keep]] = True
    okp = keep & np.isfinite(ppm)
    LPPM[row[okp], col[okp]] = np.log10(np.maximum(ppm[okp], 1e-6))
    oks = keep & np.isfinite(sc)
    LSC[row[oks], col[oks]] = np.log1p(np.maximum(sc[oks], 0))
    gkey = np.int64(shard_idx) * (1 << 32) + gid
    return T, M, PRES, LPPM, LSC, gkey, lens.astype(np.int16), wn


def _find_split_file(cfg: Config):
    for c in [cfg.eda_out / "group_split.npz", cfg.out / "group_split.npz",
              cfg.root / "group_split.npz", Path("group_split.npz")]:
        if c.exists():
            return c
    return None


def _make_group_split(cfg: Config, ug: np.ndarray, rng) -> np.ndarray:
    """Return per-group split code: 0 = train, 1 = val, 2 = test (80/10/10)."""
    sp_file = _find_split_file(cfg)
    if sp_file is not None:
        z = np.load(sp_file, allow_pickle=True)
        order = np.argsort(z["gkey"])
        saved_gkey, saved_split = z["gkey"][order], z["split"][order]
        assert len(np.unique(saved_gkey)) == len(saved_gkey), "Duplicate group keys in saved split."
        if np.array_equal(saved_gkey, ug):
            assert np.all(np.isin(saved_split, [0, 1, 2]))
            print("Reusing split from", sp_file)
            return saved_split.astype(np.int8)
        print("Saved split does not match current groups. Creating a new split.")

    perm = rng.permutation(len(ug))
    code_of = np.zeros(len(ug), np.int8)
    n_tr, n_va = int(.8 * len(ug)), int(.1 * len(ug))
    code_of[perm[n_tr:n_tr + n_va]] = 1
    code_of[perm[n_tr + n_va:]] = 2
    np.savez_compressed(cfg.out / "group_split.npz", gkey=ug, split=code_of,
                        names=np.array(["train", "val", "test"]))
    print("Generated a new group split (saved to", cfg.out, ")")
    return code_of


def _load_lod(cfg: Config, comps, GAS_IDS, GAS):
    G = len(GAS)
    LOD = np.full(G, 0.0)
    fj = [p for p in [cfg.eda_out / "findings.json", cfg.out / "findings.json", cfg.root / "findings.json"] if p.exists()]
    if fj:
        dl = json.loads(fj[0].read_text()).get("detection_limits", {})
        name2col = {str(comps.at[i, "name"]): c for c, i in enumerate(GAS_IDS)}
        for nm, d in dl.items():
            if nm in name2col and d.get("LOD_ppm") is not None and np.isfinite(d["LOD_ppm"]):
                LOD[name2col[nm]] = float(d["LOD_ppm"])
        print("LOD (ppm) loaded from", fj[0].name, ":", dict(zip(GAS, np.round(LOD, 3))))
    else:
        print("findings.json not found -> LOD weighting disabled (all LOD = 0).")
    return LOD


# ----------------------------------------------------------------------------- main entry
def load_data(cfg: Config) -> DataBundle:
    """Load shards, build targets, split by group, preprocess, move to device."""
    rng = np.random.default_rng(cfg.seed)
    dev, use_amp = get_device()

    files = sorted(cfg.data_dir.glob("spectra_*.h5"))[: cfg.n_shards]
    if not files:
        raise FileNotFoundError(
            f"No spectra_*.h5 in {cfg.data_dir}. Set SIWARE_ROOT (env / .env) or pass --root.")
    print(f"Device: {dev} | AMP: {use_amp} | shards used: {len(files)} | output: {cfg.out}")

    # ---- gases
    comps = _load_components(cfg.root)
    seen_ids = set()
    for p in files:
        with h5py.File(p, "r") as f:
            seen_ids |= set(np.unique(f["component_ids"][:]).tolist())
    GAS_IDS = np.array(sorted(seen_ids))
    G = len(GAS_IDS)
    missing = sorted(set(comps.index) - seen_ids)
    assert G == cfg.expected_gases, f"Expected {cfg.expected_gases} gases but found {G}: {GAS_IDS.tolist()}"
    if missing:
        print("WARNING: ids in components.json but absent from the loaded shards:", missing)
    GAS = [comps.at[i, "formula_n"] for i in GAS_IDS]
    id2col = np.full(int(max(GAS_IDS.max(), comps.index.max())) + 1, -1, np.int16)
    id2col[GAS_IDS] = np.arange(G)
    print(f"{G} gases:", GAS)

    # ---- spectra + targets
    t0 = time.time()
    parts = [_load_shard(p, i, id2col, G) for i, p in enumerate(files)]
    T_all = np.concatenate([p[0] for p in parts]); M_all = np.concatenate([p[1] for p in parts])
    PRES = np.concatenate([p[2] for p in parts]); LPPM = np.concatenate([p[3] for p in parts])
    LSC = np.concatenate([p[4] for p in parts]); GKEY = np.concatenate([p[5] for p in parts])
    NCOMP = np.concatenate([p[6] for p in parts]); WN = parts[0][7]
    del parts
    N, L = T_all.shape
    print(f"Loaded {N:,} spectra x {L} channels in {time.time()-t0:.1f}s | valid fraction {M_all.mean():.4f}")
    print("Mixture size N distribution (%):",
          (pd.Series(NCOMP).value_counts(normalize=True).sort_index() * 100).round(1).to_dict())

    # ---- group-level split (no group in two splits)
    ug, inv = np.unique(GKEY, return_inverse=True)
    code_of = _make_group_split(cfg, ug, rng)
    SPLIT = code_of[inv]
    idx_train, idx_val, idx_test = (np.flatnonzero(SPLIT == k) for k in range(3))
    for k in range(3):
        gk = np.unique(GKEY[SPLIT == k])
        for j in range(k + 1, 3):
            assert len(np.intersect1d(gk, np.unique(GKEY[SPLIT == j]))) == 0, f"Data leakage between splits {k} and {j}!"
    leak = int((pd.Series(SPLIT).groupby(GKEY).nunique() > 1).sum())
    print(f"train/val/test = {len(idx_train):,} / {len(idx_val):,} / {len(idx_test):,} | groups in >1 split: {leak}")
    assert leak == 0, "Data leakage detected!"

    # ---- 10 % label budget
    tr_groups = np.unique(inv[idx_train])
    pool_groups = rng.choice(tr_groups, size=max(int(cfg.label_fraction * len(tr_groups)), 10), replace=False)
    n_iv = max(int(cfg.internal_val_frac * len(pool_groups)), 5)
    iv_groups, lt_groups = pool_groups[:n_iv], pool_groups[n_iv:]
    idx_lab_train = idx_train[np.isin(inv[idx_train], lt_groups)]
    idx_lab_val = idx_train[np.isin(inv[idx_train], iv_groups)]
    print(f"Labelled pool: {len(pool_groups):,} groups = {100*len(pool_groups)/len(tr_groups):.1f}% of train groups "
          f"-> {len(idx_lab_train):,} training spectra + {len(idx_lab_val):,} internal-validation spectra")

    # ---- preprocessing (statistics from TRAIN split only)
    pp = Preproc().fit(T_all[idx_train], M_all[idx_train])
    print(f"global absorbance std used for scaling: {pp.sd:.4f}")
    X_all = pp(T_all, M_all)

    # ---- LOD
    LOD = _load_lod(cfg, comps, GAS_IDS, GAS)
    BELOW_LOD = (PRES & np.isfinite(LPPM) & (LPPM < np.log10(np.maximum(LOD, 1e-12))[None, :]) & (LOD[None, :] > 0))
    print(f"labels below LOD: {BELOW_LOD.sum():,} of {PRES.sum():,} present entries")

    # ---- tensors on device (whole sample lives on the GPU; batches are plain index slices)
    X_t = torch.from_numpy(X_all).to(dev)
    M_t = torch.from_numpy(M_all).to(dev)
    PRES_t = torch.from_numpy(PRES.astype(np.float32)).to(dev)
    LPPM_t = torch.from_numpy(LPPM).to(dev)
    LSC_t = torch.from_numpy(LSC).to(dev)
    BLOD_t = torch.from_numpy(BELOW_LOD).to(dev)

    # target standardisation from the labelled training pool only
    _p = LPPM[idx_lab_train]; PPM_MU, PPM_SD = np.nanmean(_p, 0), np.nanstd(_p, 0) + 1e-6
    _s = LSC[idx_lab_train];  SC_MU, SC_SD = np.nanmean(_s, 0), np.nanstd(_s, 0) + 1e-6
    PPM_MU_t, PPM_SD_t, SC_MU_t, SC_SD_t = (torch.tensor(a, dtype=torch.float32, device=dev)
                                            for a in (PPM_MU, PPM_SD, SC_MU, SC_SD))
    POS_ENC_WN = torch.tensor((WN - WN.mean()) / (WN.max() - WN.min()), dtype=torch.float32, device=dev)

    # calibrated range of every gas (labelled pool only): predictions are never extrapolated beyond it
    LPPM_LO, LPPM_HI = np.nanmin(_p, 0), np.nanmax(_p, 0)
    fin = ~np.isfinite(LPPM_LO)
    LPPM_LO[fin], LPPM_HI[fin] = np.nanmin(LPPM), np.nanmax(LPPM)
    print("ready:", tuple(X_t.shape), "on", X_t.device)

    return DataBundle(
        cfg=cfg, rng=rng, dev=dev, use_amp=use_amp, comps=comps, GAS_IDS=GAS_IDS, GAS=GAS, G=G, WN=WN, L=L, N=N,
        T_all=T_all, M_all=M_all, PRES=PRES, LPPM=LPPM, LSC=LSC, GKEY=GKEY, NCOMP=NCOMP,
        inv=inv, SPLIT=SPLIT, idx_train=idx_train, idx_val=idx_val, idx_test=idx_test, tr_groups=tr_groups,
        idx_lab_train=idx_lab_train, idx_lab_val=idx_lab_val, pp=pp, X_all=X_all, LOD=LOD, BELOW_LOD=BELOW_LOD,
        X_t=X_t, M_t=M_t, PRES_t=PRES_t, LPPM_t=LPPM_t, LSC_t=LSC_t, BLOD_t=BLOD_t,
        PPM_MU_t=PPM_MU_t, PPM_SD_t=PPM_SD_t, SC_MU_t=SC_MU_t, SC_SD_t=SC_SD_t, POS_ENC_WN=POS_ENC_WN,
        LPPM_LO=LPPM_LO.astype(np.float32), LPPM_HI=LPPM_HI.astype(np.float32))


def make_pool(data: DataBundle, frac: float, seed: int = 1):
    """Labelled pool for the data-efficiency curve: (train_idx, internal_val_idx)."""
    r = np.random.default_rng(seed)
    gsel = r.choice(data.tr_groups, max(int(frac * len(data.tr_groups)), 10), replace=False)
    nv = max(int(0.1 * len(gsel)), 5)
    return (data.idx_train[np.isin(data.inv[data.idx_train], gsel[nv:])],
            data.idx_train[np.isin(data.inv[data.idx_train], gsel[:nv])])
