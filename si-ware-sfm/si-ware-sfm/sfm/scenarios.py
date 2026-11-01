
"""Section 3.6 - Application scenarios:
Real held-out spectra -> SFM -> report -> advisory.
"""

from __future__ import annotations

import json

import numpy as np

from .advisory import analyze_spectrum, build_report
from .config import Config
from .data import DataBundle
from .train_head import predict_sfm


def ppm_col(data: DataBundle, name: str):
    """Extract the true concentration values (in ppm) for a specific gas."""

    # Check whether the requested gas exists in the dataset.
    if name not in data.GAS:
        return None

    # Get the column index corresponding to the requested gas.
    g = data.GAS.index(name)

    # Convert log10(ppm) values into ppm.
    # Return NaN when the gas is absent or its concentration is invalid.
    return np.where(
        data.PRES[:, g] & np.isfinite(data.LPPM[:, g]),
        10 ** data.LPPM[:, g],
        np.nan
    )


def pick_case(
    data: DataBundle,
    model,
    thr,
    cond,
    target_gases=None,
    tries=60,
    require_all=False
):
    """Select a suitable test spectrum for a specific application scenario."""

    # Select test samples that satisfy the scenario's ground-truth condition.
    cand = data.idx_test[cond[data.idx_test]]

    # Return None if no test sample satisfies the condition.
    if not len(cand):
        return None

    # Randomize the candidate order and examine at most 'tries' samples.
    cand = data.rng.permutation(cand)[:tries]

    # Examine candidate spectra one by one.
    for i in cand:

        # Prepare the selected spectrum and its valid-channel mask.
        # Then use the trained SFM model to predict gas scores and concentrations.
        p, r, _ = predict_sfm(
            model,
            data.pp(data.T_all[i][None], data.M_all[i][None]),
            data.M_all[i][None],
            data
        )

        # Generate a detection report using the model predictions and thresholds.
        rep = build_report(
            p[0],
            r[0],
            thr,
            data,
            data.M_all[i]
        )

        # Collect detected gases.
        # Exclude borderline detections unless their confidence is at least 0.5.
        found = {
            d["gas"]
            for d in rep["detected_gases"]
            if not d["borderline"] or d["confidence"] >= 0.5
        }

        # Identify the gases actually present in the selected spectrum,
        # excluding gases whose concentrations are below the detection limit.
        true = {
            data.GAS[g]
            for g in np.flatnonzero(
                data.PRES[i] & ~data.BELOW_LOD[i]
            )
        }

        # Check whether the predicted detections satisfy the scenario requirements.
        # If target_gases is provided, at least one target gas must be detected.
        # If require_all is True, every true gas must be detected.
        ok = (
            (target_gases is None or found & set(target_gases))
            and (not require_all or true <= found)
        )

        # Return the index of the first candidate that satisfies the requirements.
        if ok:
            return int(i)

    # Warn the user if no suitable spectrum was found among the examined candidates.
    print("  warning: no suitable case found; scenario skipped")
    return None


def define_scenarios(data: DataBundle, model, thr):
    """Define application scenarios and select a suitable test spectrum for each."""

    # Retrieve the gas names and the number of components in each spectrum.
    GAS, NCOMP = data.GAS, data.NCOMP

    # Store the scenario titles and their selected spectrum indices.
    sc = []

    # ---------------------------------------------------------
    # Scenario A: Indoor air quality - classroom with closed windows
    # ---------------------------------------------------------
    if "CO2" in GAS:
        # Extract the true CO2 concentration for every spectrum.
        c = ppm_col(data, "CO2")

        # Select a sample with CO2 between 1500 and 30000 ppm
        # and no more than 3 gas components.
        sc.append((
            "A. Indoor air quality - classroom with closed windows",
            pick_case(
                data, model, thr,
                (c >= 1500) & (c <= 30000) & (NCOMP <= 3),
                ["CO2"]
            )
        ))

        # ---------------------------------------------------------
        # Scenario A2: Indoor air quality - well ventilated room
        # ---------------------------------------------------------

        # Select a sample with CO2 between 350 and 900 ppm
        # and no more than 2 gas components.
        # require_all=True means all gases present above the detection limit
        # must also be detected by the model.
        sc.append((
            "A2. Indoor air quality - well ventilated room",
            pick_case(
                data, model, thr,
                (c >= 350) & (c <= 900) & (NCOMP <= 2),
                ["CO2"],
                require_all=True
            )
        ))

    # ---------------------------------------------------------
    # Scenario B: Bad smell near a drain / waste storage
    # ---------------------------------------------------------

    # Collect the available H2S and NH3 concentration arrays.
    sm = [
        ppm_col(data, n)
        for n in ("H2S", "NH3")
        if n in GAS
    ]

    if sm:
        # Select samples where at least one of the available gases
        # has a concentration of 5 ppm or higher.
        sc.append((
            "B. Bad smell near a drain / waste storage",
            pick_case(
                data, model, thr,
                np.any(
                    [np.nan_to_num(x) >= 5 for x in sm],
                    axis=0
                ),
                ["H2S", "NH3"]
            )
        ))

    # ---------------------------------------------------------
    # Scenario C: Combustion / industrial process area
    # ---------------------------------------------------------

    # Collect the available CO, SO2, HCl, and HCN concentration arrays.
    ind = [
        ppm_col(data, n)
        for n in ("CO", "SO2", "HCl", "HCN")
        if n in GAS
    ]

    if ind:
        # Select samples where at least one of the available gases
        # has a concentration of 10 ppm or higher.
        sc.append((
            "C. Combustion / industrial process area",
            pick_case(
                data, model, thr,
                np.any(
                    [np.nan_to_num(x) >= 10 for x in ind],
                    axis=0
                ),
                ["CO", "SO2", "HCl", "HCN"]
            )
        ))

    # ---------------------------------------------------------
    # Scenario D: Natural-gas leak in a boiler room
    # ---------------------------------------------------------

    if "CH4" in GAS:
        # Select samples with a methane concentration of at least 5000 ppm.
        sc.append((
            "D. Natural-gas leak in a boiler room",
            pick_case(
                data, model, thr,
                np.nan_to_num(ppm_col(data, "CH4")) >= 5000,
                ["CH4"]
            )
        ))

    # Keep only scenarios for which a suitable test spectrum was found.
    return [s for s in sc if s[1] is not None]


def run_application_scenarios(
    data: DataBundle,
    cfg: Config,
    model,
    thr
):
    """Run all selected application scenarios and display their results."""

    # Store the final results for all successfully selected scenarios.
    results = []

    # Define the scenarios and retrieve their selected spectrum indices.
    for title, i in define_scenarios(data, model, thr):

        # Build a ground-truth description using the actual gas labels
        # and their true concentrations.
        # If a concentration value is unavailable, display 'scale only'.
        truth = ", ".join(
            f"{data.GAS[g]} {10**data.LPPM[i, g]:.3g} ppm"
            if np.isfinite(data.LPPM[i, g])
            else f"{data.GAS[g]} (scale only)"
            for g in np.flatnonzero(data.PRES[i])
        )

        # Run the complete analysis pipeline:
        # preprocessing -> SFM prediction -> report -> advisory.
        rep, text = analyze_spectrum(
            data.T_all[i],
            data.M_all[i],
            data=data,
            cfg=cfg,
            model=model,
            thr=thr,
            scenario=title
        )

        # Print a separator and the scenario title.
        print("=" * 100)
        print(title)

        # Display the actual ground-truth gas information.
        print("Ground truth:", truth or "no gas")

        print("-" * 100)

        # Display the generated advisory text.
        print(text)

        # Display the detected gases in a readable JSON format.
        print("\nDetected gases:")
        print(
            json.dumps(
                rep["detected_gases"],
                indent=1,
                ensure_ascii=False
            )[:1500]
        )

        # Save the scenario title, spectrum index, ground truth, and advisory.
        results.append((title, i, truth, text))

    # Return the results of all executed scenarios.
    return results


def demo_single_spectrum(
    data: DataBundle,
    cfg: Config,
    model,
    thr
):
    """Run the complete analysis pipeline on the first test spectrum."""

    # Select the first spectrum from the held-out test set.
    i = data.idx_test[0]

    # Display the spectrum dimensions and the number of valid spectral channels.
    print(
        "Spectrum shape:", data.T_all[i].shape,
        "| valid channels:", int(data.M_all[i].sum())
    )

    # Analyze the selected spectrum and generate its report and advisory.
    rep, advice = analyze_spectrum(
        data.T_all[i],
        data.M_all[i],
        data=data,
        cfg=cfg,
        model=model,
        thr=thr,
        scenario="Indoor air monitoring"
    )

    # Print the complete gas detection report.
    print("=== GAS DETECTION REPORT ===")
    print(json.dumps(rep, indent=2, ensure_ascii=False))

    # Print the advisory generated from the report.
    print("\n=== ADVISORY ===")
    print(advice)

    # Return both the structured report and the advisory text.
    return rep, advice
