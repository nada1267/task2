#!/usr/bin/env python
"""Generate a TINY synthetic dataset with the same file layout as the real one.

Only for smoke-testing the code (NOT physically meaningful):
    python scripts/make_fake_data.py --out data/fake_poc --groups 400
    python run_pipeline.py --quick --root data/fake_poc --out outputs/fake_run
"""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np

GASES = [("CO2", "carbon dioxide"), ("H2O", "water"), ("CH4", "methane"), ("CO", "carbon monoxide"),
         ("H2S", "hydrogen sulfide"), ("NH3", "ammonia"), ("HCN", "hydrogen cyanide"), ("SO2", "sulfur dioxide"),
         ("HCl", "hydrogen chloride"), ("N2O", "nitrous oxide"), ("NO2", "nitrogen dioxide"), ("C2H2", "acetylene")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/fake_poc")
    ap.add_argument("--groups", type=int, default=400, help="groups per shard (3 replicates each)")
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    root = Path(a.out)
    (root / "data").mkdir(parents=True, exist_ok=True)
    G, L = len(GASES), 257
    wn = np.linspace(2083, 7143, L)
    json.dump([dict(component_id=i + 1, formula=f, name=n) for i, (f, n) in enumerate(GASES)],
              open(root / "components.json", "w"))
    centers = rng.uniform(2300, 7000, (G, 3))
    K = sum(np.exp(-0.5 * ((wn[None, :] - centers[:, [j]]) / rng.uniform(30, 90, (G, 1))) ** 2) * rng.uniform(.3, 1, (G, 1))
            for j in range(3))                                   # (G, L) fake absorption lines

    for s in range(a.shards):
        spectra, masks, gids, offs, cids, ppms, scs = [], [], [], [0], [], [], []
        for gi in range(a.groups):
            n = int(rng.choice([1, 1, 2, 3, 4, 5], p=[.25, .25, .2, .15, .1, .05]))
            comp = rng.choice(G, n, replace=False)
            lppm = rng.uniform(0, 4, n)
            for _ in range(3):                                   # 3 replicates share the composition
                A = (10 ** lppm[:, None] * 1e-4 * K[comp]).sum(0)
                T = np.exp(-A) * (1 + 0.01 * rng.standard_normal() * np.linspace(-1, 1, L)) + rng.normal(0, 5e-4, L)
                m = np.ones(L, bool); m[:rng.integers(0, 8)] = False
                spectra.append(np.where(m, T, 1.0)); masks.append(m); gids.append(gi)
                cids += list(comp + 1); ppms += list(10 ** lppm); scs += list(10 ** lppm * 1e-4)
                offs.append(offs[-1] + n)
        with h5py.File(root / "data" / f"spectra_{s:03d}.h5", "w") as f:
            f["spectra"] = np.array(spectra, np.float32); f["valid_mask"] = np.array(masks)
            f["group_id"] = np.array(gids, np.int64); f["component_offsets"] = np.array(offs, np.int64)
            f["component_ids"] = np.array(cids, np.int32); f["component_ppm"] = np.array(ppms, np.float32)
            f["optical_depth_scale"] = np.array(scs, np.float32); f["wavenumbers"] = wn
    print("fake dataset written to", root)


if __name__ == "__main__":
    main()
