"""LLM advisory layer.

1. ``build_report``      - model predictions -> structured JSON report (+ severity from a safety KB)
2. ``call_llm``          - grounded LLM call (OpenAI-compatible API); returns None on any failure
3. ``rule_based_advisory`` - deterministic offline fallback, so the pipeline always works

The knowledge-base thresholds are widely quoted occupational / indoor-air limits
(OSHA, NIOSH, WHO) and are ILLUSTRATIVE. This is a research demo, not a safety device.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

from .config import Config
from .data import DataBundle
from .train_head import predict_sfm

SEV = {"none": 0, "info": 1, "caution": 2, "warning": 3, "danger": 4}

# tiers: (ppm threshold, severity, message), ascending
GAS_KB = {
    "CO2": dict(name="Carbon dioxide", odour="odourless", tiers=[
        (1000, "caution", "Above ~1000 ppm indoor air quality is poor (stuffiness, reduced concentration). Increase ventilation: open windows or raise the fresh-air rate."),
        (2000, "warning", "Above ~2000 ppm drowsiness and headaches are likely. Ventilate immediately and reduce the number of occupants."),
        (5000, "danger", "Above 5000 ppm exceeds the common 8-hour occupational limit. Leave the space, ventilate urgently and look for a CO2 source (leak, combustion, fermentation)."),
        (30000, "danger", "Around 3 % or more: short-term exposure limit exceeded, serious breathing effects. Evacuate and ventilate.")]),
    "H2O": dict(name="Water vapour", odour="odourless", tiers=[
        (16500, "caution", "High humidity (roughly >60 % RH at ~23 °C). Risk of condensation and mould: dehumidify or ventilate."),
        (22000, "warning", "Very high humidity (roughly >80 % RH). Condensation is likely; check for leaks or insufficient ventilation.")]),
    "CH4": dict(name="Methane", odour="odourless (utility gas is odorised separately)", tiers=[
        (1000, "caution", "Methane is far above background (~2 ppm): possible leak or biogas source. Investigate the source."),
        (5000, "warning", "Above ~10 % of the lower explosive limit (LEL = 5 % = 50 000 ppm). Remove ignition sources, ventilate, shut off the gas supply."),
        (25000, "danger", "Around or above 50 % LEL: explosion hazard. Evacuate, do not operate electrical switches, call the emergency service.")]),
    "CO": dict(name="Carbon monoxide", odour="odourless", tiers=[
        (9, "caution", "Above the WHO 8-hour indoor guideline (~9 ppm). Check combustion appliances and ventilate."),
        (35, "warning", "Above the NIOSH 8-hour exposure limit (35 ppm). Ventilate, leave if symptoms (headache, dizziness) occur, inspect heaters/engines."),
        (200, "danger", "Above 200 ppm: dangerous within hours. Evacuate and call emergency services."),
        (1200, "danger", "IDLH level (1200 ppm): immediately dangerous to life.")]),
    "H2S": dict(name="Hydrogen sulfide", odour="rotten eggs (smell fades at high levels)", tiers=[
        (0.5, "info", "Bad-smell level: rotten-egg odour is noticeable. Look for sewage / decomposition / drain sources."),
        (10, "warning", "Around the NIOSH ceiling (10 ppm): eye and airway irritation. Ventilate and leave the area."),
        (20, "danger", "Above the OSHA ceiling (20 ppm). Evacuate; do not rely on smell (olfactory fatigue)."),
        (100, "danger", "IDLH level (100 ppm): immediately dangerous to life.")]),
    "NH3": dict(name="Ammonia", odour="sharp, pungent", tiers=[
        (5, "caution", "Pungent odour range. Check cleaning products, animal waste or refrigeration lines and ventilate."),
        (25, "warning", "Above the NIOSH 8-hour limit (25 ppm): throat/eye irritation. Ventilate and limit exposure time."),
        (50, "danger", "Above the OSHA 8-hour limit (50 ppm). Leave the area; look for a leak."),
        (300, "danger", "IDLH level (300 ppm): immediately dangerous to life.")]),
    "HCN": dict(name="Hydrogen cyanide", odour="faint bitter almond (many people cannot smell it)", tiers=[
        (4.7, "warning", "Above the NIOSH short-term limit (4.7 ppm). Evacuate and ventilate."),
        (10, "danger", "Above the OSHA limit (10 ppm). Highly toxic: evacuate, call emergency services."),
        (50, "danger", "IDLH level (50 ppm).")]),
    "SO2": dict(name="Sulfur dioxide", odour="sharp, burning-sulfur", tiers=[
        (2, "caution", "Above the NIOSH limit (2 ppm): airway irritation, especially for asthmatics. Ventilate."),
        (5, "warning", "Above the OSHA limit (5 ppm). Leave the area; check combustion / process emissions."),
        (100, "danger", "IDLH level (100 ppm).")]),
    "HCl": dict(name="Hydrogen chloride", odour="sharp, acrid", tiers=[
        (1, "caution", "Irritant. Check acid handling / cleaning agents and ventilate."),
        (5, "warning", "Above the OSHA ceiling (5 ppm). Leave the area."),
        (50, "danger", "IDLH level (50 ppm).")]),
    "N2O": dict(name="Nitrous oxide", odour="slightly sweet", tiers=[
        (25, "caution", "Above the NIOSH limit used during anaesthetic administration (25 ppm). Check scavenging / ventilation.")]),
    "NO2": dict(name="Nitrogen dioxide", odour="sharp, bleach-like", tiers=[
        (1, "caution", "Irritant. Check combustion sources."),
        (5, "warning", "Above the OSHA ceiling (5 ppm). Leave the area."),
        (20, "danger", "IDLH level (20 ppm).")]),
}
GENERIC_KB = dict(name=None, odour="unknown", tiers=[])

# NOTE: this prompt was NOT present in the original notebook (the cell that defined it was missing).
# It implements the behaviour described in the notebook text: use only the given facts,
# never invent concentrations, state uncertainty, give actions.
SYSTEM_PROMPT = """You are a gas-safety assistant that explains the output of an FTIR gas-analysis model.
You receive a JSON report and an application context. Rules:
1. Use ONLY the facts in the JSON report. Never invent gases, concentrations, limits or sources.
2. Quote concentrations exactly as given (ppm) and always mention the model's confidence.
3. Gases flagged `below_detection_limit` or `borderline` are uncertain: say so clearly and do not raise an alarm.
4. Recommend ONLY actions that appear in a gas's `guidance` text or follow directly from the overall status
   (ventilate, leave the area, call emergency services). Do NOT name equipment, procedures, teams or products
   that are not in the report.
5. Do not use intensifiers such as "far", "well above" or "extremely" unless the report gives the ratio to the limit.
6. Start with one line on the overall status, then list each detected gas with what it means and the actions.
7. Be concise (max ~200 words), plain language, no markdown tables.
8. End by stating that this is a research prototype estimate, not a certified measurement."""


def kb_for(formula: str) -> dict:
    return GAS_KB.get(formula, GENERIC_KB)


def severity_for(formula: str, ppm: float):
    sev, msgs = "none", []
    for thr_ppm, s, msg in kb_for(formula)["tiers"]:
        if ppm >= thr_ppm:
            sev, msgs = s, [msg]
    return sev, msgs


def build_report(prob, logppm, thr, data: DataBundle, valid_mask=None, margin=0.15) -> dict:
    """prob / logppm: (G,) arrays for ONE spectrum. Returns a JSON-serialisable report."""
    detected = []
    for g in range(data.G):
        if prob[g] < thr[g]:
            continue
        gas = data.GAS[g]
        ppm = float(10 ** logppm[g])
        lod = float(data.LOD[g])
        unreliable = lod > 0 and ppm < lod
        borderline = bool(abs(prob[g] - thr[g]) < margin)
        uncertain = borderline and prob[g] < 0.5       # weak detection: report it, but do not raise an alarm
        sev, msgs = ("none", []) if (unreliable or uncertain) else severity_for(gas, ppm)
        detected.append(dict(
            gas=gas, name=kb_for(gas)["name"] or str(data.comps.at[data.GAS_IDS[g], "name"]),
            confidence=round(float(prob[g]), 3), estimated_ppm=round(ppm, 3 if ppm < 10 else 1),
            below_detection_limit=bool(unreliable), odour=kb_for(gas)["odour"], severity=sev,
            guidance=msgs, borderline=borderline))
    detected.sort(key=lambda d: (-SEV[d["severity"]], -d["estimated_ppm"]))
    overall = max([d["severity"] for d in detected], key=lambda s: SEV[s], default="none")
    notes = []
    if valid_mask is not None and valid_mask.sum() < 230:
        notes.append(f"Only {int(valid_mask.sum())}/{len(valid_mask)} spectral channels are valid "
                     "(band saturation, typically a very high CO2 level).")
    return dict(overall_status=overall, detected_gases=detected, notes=notes,
                disclaimer="Model estimates (research prototype), not a certified measurement.")


def rule_based_advisory(rep: dict, scenario: str = "") -> str:
    icon = {"none": "OK", "info": "INFO", "caution": "CAUTION", "warning": "WARNING", "danger": "DANGER"}
    lines = [f"[{icon[rep['overall_status']]}] Overall status: {rep['overall_status'].upper()}"
             + (f"  (context: {scenario})" if scenario else "")]
    if not rep["detected_gases"]:
        lines.append("No target gas detected above the detection threshold.")
    for d in rep["detected_gases"]:
        tag = " (below detection limit - unreliable estimate)" if d["below_detection_limit"] else ""
        bl = " [borderline detection]" if d["borderline"] else ""
        lines.append(f"- {d['name']} ({d['gas']}): ~{d['estimated_ppm']:g} ppm, confidence {d['confidence']:.0%}{tag}{bl}")
        for m in d["guidance"]:
            lines.append(f"    -> {m}")
    lines += [f"Note: {n}" for n in rep["notes"]]
    lines.append(rep["disclaimer"])
    return "\n".join(lines)


# ------------------------------------------------------------------ LLM (OpenAI-compatible API)
def get_llm_client(cfg: Config):
    key = os.environ.get(cfg.llm_key_env)
    if not cfg.use_llm or not key:
        return None
    from openai import OpenAI
    return OpenAI(api_key=key, base_url=cfg.llm_base_url)


def call_llm(report: dict, cfg: Config, scenario: str = ""):
    """Returns the LLM text, or None -> caller falls back to the offline template."""
    try:
        client = get_llm_client(cfg)
        if client is None:
            return None
        user_prompt = (f"Application context: {scenario}\nJSON report:\n"
                       f"{json.dumps(report, indent=2, ensure_ascii=False)}")
        for attempt in range(3):
            try:
                r = client.chat.completions.create(
                    model=cfg.llm_model, temperature=0.2, max_tokens=1500,
                    messages=[{"role": "system", "content": SYSTEM_PROMPT},
                              {"role": "user", "content": user_prompt}])
                ch = r.choices[0]
                text = (ch.message.content or "").strip()
                if ch.finish_reason == "length" or len(text) < 80:
                    print(f"  (reply incomplete [{ch.finish_reason}] -> offline template)")
                    return None
                return text
            except Exception as e:  # noqa: BLE001
                if "429" in str(e) and attempt < 2:
                    print("  (rate limit, waiting 15 seconds...)")
                    time.sleep(15)
                    continue
                print(f"  (LLM call failed -> {type(e).__name__}: {str(e)[:250]})")
                return None
        return None
    except Exception as e:  # noqa: BLE001
        print(f"  (LLM initialization failed: {type(e).__name__}: {str(e)[:250]})")
        return None


def advisory(report: dict, cfg: Config, scenario: str = "") -> str:
    return call_llm(report, cfg, scenario) or rule_based_advisory(report, scenario)


def llm_backend_name(cfg: Config) -> str:
    if cfg.use_llm and os.environ.get(cfg.llm_key_env):
        return f"{cfg.llm_base_url} / {cfg.llm_model}"
    return "offline rule-based template (no API key)"


# NOTE: also missing from the original notebook (it was called but never defined).
def analyze_spectrum(T_raw, M_raw, *, data: DataBundle, cfg: Config, model, thr, scenario: str = ""):
    """Raw transmission spectrum -> (JSON report, advisory text). Full pipeline for ONE spectrum."""
    Xn = data.pp(T_raw[None], M_raw[None])
    p, r, _ = predict_sfm(model, Xn, M_raw[None], data)
    rep = build_report(p[0], r[0], thr, data, M_raw)
    return rep, advisory(rep, cfg, scenario)
