"""Self-contained interactive HTML report (Plotly.js embedded, no external files).

Merges the notebook's two report cells (main report + LLM scenarios / per-gas / data-efficiency /
limitations) into one function.

``R`` is a ``types.SimpleNamespace`` filled by ``run_pipeline.py`` with:
  cfg, data, history, pick, recon, rep, sweep, bench, scorecard, clean_tabs, methods,
  curve (DataFrame or None), scenario_results, idx_eval
"""
from __future__ import annotations

import html as _html
import json
import re

import numpy as np
import pandas as pd
import plotly.io as pio
from plotly.subplots import make_subplots

from .benchmark import SCEN, SWEEPS

PAL = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e"]

CSS = """body{font-family:system-ui,Segoe UI,Arial,sans-serif;max-width:1200px;margin:24px auto;padding:0 16px;color:#1b1f24;background:#fff}
h1{margin-bottom:4px}h2{border-bottom:2px solid #e5e7eb;padding-bottom:4px;margin-top:40px}.desc{color:#555;margin-top:-4px}
table.cmp{border-collapse:collapse;width:100%;font-size:14px;margin:8px 0 24px}table.cmp th,table.cmp td{border:1px solid #e5e7eb;padding:5px 9px;text-align:right}
table.cmp th{background:#f3f4f6;cursor:pointer}table.cmp td:first-child,table.cmp td:nth-child(2),table.cmp th:first-child,table.cmp th:nth-child(2){text-align:left}
td.best{background:#dcfce7;font-weight:600}
.card{border:1px solid #e5e7eb;border-radius:8px;padding:8px 16px;margin:12px 0}
pre{white-space:pre-wrap;background:#f6f8fa;padding:10px;border-radius:6px}"""

JS = """document.querySelectorAll('table.sortable th').forEach((th,i)=>th.addEventListener('click',()=>{const tb=th.closest('table').tBodies[0];
const rows=[...tb.rows];const asc=th.dataset.asc!=='1';th.dataset.asc=asc?'1':'0';
rows.sort((a,b)=>{const x=a.cells[i].innerText,y=b.cells[i].innerText;const nx=parseFloat(x),ny=parseFloat(y);
return (isNaN(nx)||isNaN(ny)?x.localeCompare(y):nx-ny)*(asc?1:-1)});rows.forEach(r=>tb.appendChild(r))}));"""

LIMITATIONS = """<ul>
<li>Very high concentrations (near band saturation) are under-estimated, e.g. CH4 at ~100 000 ppm was predicted as ~20 000 ppm.</li>
<li>Weak or low-concentration gases (e.g. H2S, a few ppm) can be missed; the advisory layer can only report what the model detects.</li>
<li>Under heavy noise (SNR=40) and combined severe distortions, the physics NNLS baseline matches or exceeds the SFM in detection F1, since such distortions were not seen in training.</li>
<li>R² of the classical baselines is negative because many gases are absent in each mixture; MAE in log10(ppm) is the more informative comparison.</li>
<li>Safety thresholds in the advisory layer are illustrative; this is a research prototype, not a certified safety device.</li></ul>"""


def _html_table(df, best_high=("macro_F1", "mean_R2"), best_low=("mean_MAE_log10",)):
    cols = [c for c in ["scenario", "method", "macro_F1", "mean_R2", "mean_MAE_log10"] if c in df.columns]
    t = df[cols].copy()
    out = ['<table class="cmp sortable"><thead><tr>' + "".join(f"<th>{_html.escape(c)}</th>" for c in cols)
           + "</tr></thead><tbody>"]
    for _, g in t.groupby("scenario", sort=False, observed=True):
        best = {m: (g[m].max() if m in best_high else g[m].min()) for m in cols if m in best_high + best_low}
        for _, r in g.iterrows():
            tds = []
            for c in cols:
                v = r[c]
                if isinstance(v, (float, np.floating)):
                    cls = ' class="best"' if c in best and np.isclose(v, best[c]) else ""
                    tds.append(f"<td{cls}>{v:.3f}</td>")
                else:
                    tds.append(f"<td>{_html.escape(str(v))}</td>")
            out.append("<tr>" + "".join(tds) + "</tr>")
    return "".join(out) + "</tbody></table>"


def _md_to_html(t):
    t = _html.escape(str(t))
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"^\s*[\*\-]\s+", "• ", t, flags=re.M)
    return t.replace("\n", "<br>")


def build_html_report(R):
    cfg, data = R.cfg, R.data
    GAS, methods = data.GAS, R.methods
    figs = []   # (title, description, plotly figure)

    # 1. pre-training curves
    if R.history:
        h = pd.DataFrame(R.history)
        f = make_subplots(rows=1, cols=2, subplot_titles=("Masked-channel Huber loss", "Reconstruction R² (masked channels)"))
        f.add_scatter(x=h.epoch, y=h.train_huber, name="train", row=1, col=1)
        f.add_scatter(x=h.epoch, y=h.val_huber, name="validation", row=1, col=1)
        f.add_scatter(x=h.epoch, y=h.val_r2_masked, name="val R²", row=1, col=2)
        f.update_xaxes(title_text="epoch"); f.update_layout(height=380)
        figs.append(("Self-supervised pre-training", "Loss and R² on hidden channels (0 = predicting the channel mean).", f))

    # 2. reconstruction examples
    xs_, ps_, ms_, vs_ = R.recon
    pick, WN = R.pick, data.WN
    f = make_subplots(rows=len(pick), cols=1, shared_xaxes=True, vertical_spacing=0.06,
                      subplot_titles=[f"spectrum #{i} | N={data.NCOMP[i]} | "
                                      + (", ".join(GAS[g] for g in np.flatnonzero(data.PRES[i])) or "no gas") for i in pick])
    for r_, (x, p, m, v) in enumerate(zip(xs_, ps_, ms_, vs_), start=1):
        f.add_scatter(x=WN[v], y=x[v], mode="lines", line=dict(color="black", width=1.2), name="original",
                      legendgroup="o", showlegend=(r_ == 1), row=r_, col=1)
        f.add_scatter(x=WN[m], y=p[m], mode="markers", marker=dict(color="crimson", size=5),
                      name="reconstruction (masked channels)", legendgroup="r", showlegend=(r_ == 1), row=r_, col=1)
    f.update_xaxes(title_text="Wavenumber (cm⁻¹)", row=len(pick), col=1)
    f.update_layout(height=300 * len(pick) + 80)
    figs.append(("Reconstruction of masked channels",
                 "Held-out test spectra: original vs. model reconstruction of the hidden channels (zoom / hover).", f))

    # 3. latent embeddings
    co2_ = GAS.index("CO2") if "CO2" in GAS else 0
    h2o_ = GAS.index("H2O") if "H2O" in GAS else 1
    idx_emb = R.rep.idx_emb
    for ename, emb in R.rep.embs.items():
        f = make_subplots(rows=1, cols=3, subplot_titles=("Mixture size N (5 = N≥5)", f"{GAS[co2_]} log10 ppm", f"{GAS[h2o_]} log10 ppm"))
        nc_ = np.clip(data.NCOMP[idx_emb], 0, 5)
        txt = [f"spectrum #{i}<br>N={n}" for i, n in zip(idx_emb, data.NCOMP[idx_emb])]
        f.add_scatter(x=emb[:, 0], y=emb[:, 1], mode="markers",
                      marker=dict(size=3, color=nc_, colorscale="Viridis", showscale=False),
                      text=txt, hoverinfo="text", showlegend=False, row=1, col=1)
        for c_, g_ in [(2, co2_), (3, h2o_)]:
            v_ = data.LPPM[idx_emb, g_]
            ab = ~np.isfinite(v_)
            f.add_scatter(x=emb[ab, 0], y=emb[ab, 1], mode="markers", marker=dict(size=3, color="lightgrey"),
                          hoverinfo="skip", showlegend=False, row=1, col=c_)
            f.add_scatter(x=emb[~ab, 0], y=emb[~ab, 1], mode="markers",
                          marker=dict(size=3, color=v_[~ab], colorscale="Plasma", showscale=(c_ == 3), colorbar=dict(title="log10 ppm")),
                          text=[f"log10 ppm = {x:.2f}" for x in v_[~ab]], hoverinfo="text", showlegend=False, row=1, col=c_)
        f.update_xaxes(visible=False); f.update_yaxes(visible=False); f.update_layout(height=430)
        figs.append((f"Latent embeddings – {ename}",
                     "Self-supervised embeddings (no labels used to build the map; labels only colour the points).", f))

    # 4. robustness sweeps
    f = make_subplots(rows=2, cols=3, subplot_titles=[f"{s}" for s in SWEEPS] + [""] * 3, vertical_spacing=0.16)
    for c, sname in enumerate(SWEEPS, start=1):
        d = R.sweep[R.sweep.sweep == sname]
        for r_, met in enumerate(["macro_F1", "mean_R2"], start=1):
            for j, k in enumerate(methods):
                dd = d[d.method == k].sort_values("order")
                f.add_scatter(x=dd.level, y=dd[met], mode="lines+markers", name=k, legendgroup=k,
                              showlegend=(c == 1 and r_ == 1), line=dict(color=PAL[j % 4]), row=r_, col=c)
            f.update_yaxes(title_text="Detection macro-F1" if met == "macro_F1" else "Mean R² (log10 ppm)", row=r_, col=c)
            f.update_xaxes(type="category", title_text=sname if r_ == 2 else None, row=r_, col=c)
    f.update_layout(height=640)
    figs.append(("Robustness: SFM vs. classical baselines",
                 "Severity sweeps (baseline drift, noise SNR, x-shift). Noise panel = middle column; lower SNR = noisier.", f))

    # 5. scenario bars
    sub = R.bench[R.bench.subset == "all"]
    f = make_subplots(rows=1, cols=3, subplot_titles=("Detection macro-F1 ↑", "Mean R² log10 ppm ↑", "Mean MAE log10 ppm ↓"))
    for c, met in enumerate(["macro_F1", "mean_R2", "mean_MAE_log10"], start=1):
        for j, k in enumerate(methods):
            v = sub[sub.method == k].set_index("scenario").reindex(list(SCEN))[met]
            f.add_bar(x=v.index, y=v.values, name=k, legendgroup=k, showlegend=(c == 1), marker_color=PAL[j % 4], row=1, col=c)
    f.update_layout(barmode="group", height=430)
    figs.append(("Scenario benchmark", "All methods across clean and degraded test scenarios.", f))

    # 6. comparison tables
    tables_html = ""
    for subset_name, ttl in [("all", "All test spectra"), ("N>=4", "Overlap-heavy subset (N ≥ 4 gases)")]:
        b = R.bench[R.bench.subset == subset_name].copy()
        b["scenario"] = pd.Categorical(b.scenario, list(SCEN), ordered=True)
        b = b.sort_values(["scenario", "method"])
        tables_html += f"<h3>{ttl}</h3>" + _html_table(b)
    sc_html = R.scorecard.reset_index().round(3).to_html(index=False, classes="cmp", border=0)

    # ---- sections (plotly.js embedded once, in the first figure)
    js_done = False
    sections = []
    for ttl, desc, fg in figs:
        sections.append(f"<section><h2>{_html.escape(ttl)}</h2><p class='desc'>{_html.escape(desc)}</p>"
                        + pio.to_html(fg, full_html=False, include_plotlyjs=(not js_done),
                                      config=dict(displaylogo=False, responsive=True)) + "</section>")
        js_done = True

    # ---- extra sections: per-gas, data-efficiency, LLM scenarios, limitations
    extra = []
    f = make_subplots(rows=1, cols=2, subplot_titles=("Detection F1 per gas (clean test)", "R² of log10(ppm) per gas (clean test)"))
    for j, k in enumerate(methods):
        f.add_bar(x=GAS, y=R.clean_tabs[k].F1.values, name=k, legendgroup=k, marker_color=PAL[j % 4], row=1, col=1)
        f.add_bar(x=GAS, y=R.clean_tabs[k].R2_log.fillna(0).values, name=k, legendgroup=k, showlegend=False,
                  marker_color=PAL[j % 4], row=1, col=2)
    f.update_layout(barmode="group", height=430)
    extra.append(("Per-gas results", "Which gases each method detects and quantifies well.",
                  pio.to_html(f, full_html=False, include_plotlyjs=(not js_done))))
    js_done = True

    if R.curve is not None:
        f = make_subplots(rows=1, cols=2, subplot_titles=("Detection macro-F1", "Mean R² (log10 ppm)"))
        for j, (nm, d) in enumerate(R.curve.groupby("backbone")):
            f.add_scatter(x=d.fraction * 100, y=d.macro_F1, mode="lines+markers", name=nm, legendgroup=nm, line=dict(color=PAL[j]), row=1, col=1)
            f.add_scatter(x=d.fraction * 100, y=d.mean_R2, mode="lines+markers", name=nm, legendgroup=nm, showlegend=False, line=dict(color=PAL[j]), row=1, col=2)
        f.update_xaxes(type="log", title_text="% of train groups labelled"); f.update_layout(height=400)
        extra.append(("Data efficiency", "Pre-trained SFM vs. randomly initialised encoder as the label budget grows.",
                      pio.to_html(f, full_html=False, include_plotlyjs=False)))

    cards = "".join(
        f"<div class='card'><h3>{_html.escape(title)}</h3><p><b>Ground truth:</b> {_html.escape(truth or 'no gas')}</p>"
        f"<div class='llm'>{_md_to_html(text)}</div></div>"
        for title, _, truth, text in R.scenario_results)
    extra.append(("LLM advisory layer – application scenarios",
                  "Model output turned into plain-language warnings and recommendations.", cards))
    extra.append(("Limitations", "Known weaknesses observed in the evaluation.", LIMITATIONS))
    extra_html = "".join(f"<section><h2>{_html.escape(t)}</h2><p class='desc'>{_html.escape(d)}</p>{h}</section>"
                         for t, d, h in extra)

    n_info = f"{len(R.idx_eval):,} test spectra · {len(GAS)} gases · label budget {int(cfg.label_fraction*100)}% · seed {cfg.seed}"
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SFM multi-gas FTIR – interactive report</title><style>{CSS}</style></head><body>
<h1>Spectral Foundation Model – Multi-Gas FTIR Report</h1><p class="desc">{n_info}</p>
<h2>Multi-gas prediction accuracy under degradation</h2>
<p class="desc">Green = best method per scenario. Click a column header to sort. Degradation scenarios: {_html.escape(json.dumps(SCEN))}</p>
{tables_html}<h3>Scorecard (best method per scenario)</h3>{sc_html}
{"".join(sections)}{extra_html}<script>{JS}</script></body></html>"""
    path = cfg.out / "report.html"
    path.write_text(page, encoding="utf-8")
    print(f"Saved {path}  ({path.stat().st_size/1e6:.1f} MB, self-contained - no external resources)")
    return path
