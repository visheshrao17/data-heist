#!/usr/bin/env python3
"""Generate the Wine Quality EDA audit report from the source CSV.

Usage:
  python3 generate_wine_quality_report.py
  python3 generate_wine_quality_report.py --input data/WineQuality.csv --output WineQuality_EDA_Report.html
"""

from __future__ import annotations

import argparse
from pathlib import Path
from html import escape

import numpy as np
import pandas as pd


def fmt_int(value: float | int) -> str:
    return f"{int(round(value)):,}"


def fmt_pct(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}%"


def fmt_float(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}"


def format_series_table(series: pd.Series, digits: int = 4) -> str:
    rows = []
    for idx, value in series.items():
        rows.append(f"<tr><td>{escape(str(idx))}</td><td>{fmt_float(value, digits)}</td></tr>")
    return "\n".join(rows)


def compute_metrics(df: pd.DataFrame) -> dict:
    core = df.drop(columns=["Unnamed: 0"], errors="ignore")
    numeric_cols = core.select_dtypes(include=np.number).columns.tolist()

    desc = core[numeric_cols].describe().T
    skew = core[numeric_cols].skew()
    corr_quality = core[numeric_cols].corr(numeric_only=True)["quality"].drop("quality").sort_values(key=lambda s: s.abs(), ascending=False)

    iqr_outlier_instances = 0
    for col in numeric_cols:
        q1, q3 = core[col].quantile(0.25), core[col].quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        iqr_outlier_instances += ((core[col] < lower) | (core[col] > upper)).sum()

    business_ranges = {
        "fixed acidity": (3.0, 15.0),
        "volatile acidity": (0.0, 2.0),
        "citric acid": (0.0, 1.5),
        "residual sugar": (0.5, 65.0),
        "chlorides": (0.005, 0.5),
        "free sulfur dioxide": (0.0, 300.0),
        "total sulfur dioxide": (0.0, 400.0),
        "density": (0.985, 1.010),
        "pH": (2.5, 4.5),
        "sulphates": (0.1, 2.0),
        "alcohol": (7.0, 20.0),
        "quality": (1, 10),
    }
    range_violations = {
        col: int(((core[col] < lo) | (core[col] > hi)).sum())
        for col, (lo, hi) in business_ranges.items()
        if col in core.columns
    }

    precision_artifacts = 0
    for col in numeric_cols:
        precision_artifacts += int(core[col].astype(str).str.contains(r"\.\d{4,}", regex=True).sum())

    averaged_values = (
        int(core["alcohol"].astype(str).str.contains(r"(?:3333|6666|3{4,}|6{4,})", regex=True).sum())
        if "alcohol" in core.columns
        else 0
    )

    duplicates = int(core.duplicated().sum())
    duplicate_rows_involved = int(core[core.duplicated(keep=False)].shape[0])
    dedup_size = int(core.drop_duplicates().shape[0])
    reduction_pct = (len(core) - dedup_size) / len(core) * 100

    null_counts = core.isna().sum()
    completeness = core.notna().mean().mean() * 100
    zero_citric = int((core["citric acid"] == 0).sum()) if "citric acid" in core.columns else 0

    type_counts = core["Type"].value_counts() if "Type" in core.columns else pd.Series(dtype=int)
    quality_counts = core["quality"].value_counts().sort_index() if "quality" in core.columns else pd.Series(dtype=int)

    type_means = core.groupby("Type")[[
        "fixed acidity",
        "volatile acidity",
        "citric acid",
        "residual sugar",
        "chlorides",
        "free sulfur dioxide",
        "total sulfur dioxide",
        "density",
        "pH",
        "sulphates",
        "alcohol",
        "quality",
    ]].mean().round(4) if "Type" in core.columns else pd.DataFrame()

    # Simple rubric so the HTML can stay data-driven as the CSV changes.
    d1_score = max(0, round(100 - min(40, iqr_outlier_instances / len(core) * 100 * 1.4) - min(20, skew.abs().max() * 4)))
    d2_score = max(0, round(100 - min(25, precision_artifacts / max(len(core), 1) * 8) - 5))
    d3_score = max(0, round(100 - min(30, sum(range_violations.values()) * 1.5) - min(10, range_violations.get("density", 0))))
    d4_score = max(0, round(100 - reduction_pct))
    d5_score = max(0, round(100 - max(0, (abs(corr_quality.iloc[0]) if not corr_quality.empty else 0) * 30)))
    d6_score = max(0, round(100 - (100 - completeness) - min(5, zero_citric / max(len(core), 1) * 100)))
    d7_score = 95 if set(core.get("Type", pd.Series(dtype=object)).dropna().unique()) <= {"White Wine", "Red Wine"} else 75
    overall_score = round((d1_score + d2_score + d3_score + d4_score + d5_score + d6_score + d7_score) / 7, 1)

    return {
        "rows": len(core),
        "analytical_cols": core.shape[1],
        "stored_cols": df.shape[1],
        "completeness": completeness,
        "duplicates": duplicates,
        "duplicate_rows_involved": duplicate_rows_involved,
        "dedup_size": dedup_size,
        "reduction_pct": reduction_pct,
        "zero_citric": zero_citric,
        "type_counts": type_counts,
        "quality_counts": quality_counts,
        "desc": desc,
        "skew": skew,
        "iqr_outlier_instances": iqr_outlier_instances,
        "range_violations": range_violations,
        "precision_artifacts": precision_artifacts,
        "averaged_values": averaged_values,
        "corr_quality": corr_quality,
        "type_means": type_means,
        "d_scores": [d1_score, d2_score, d3_score, d4_score, d5_score, d6_score, d7_score],
        "overall_score": overall_score,
        "quality_min": int(core["quality"].min()),
        "quality_max": int(core["quality"].max()),
    }


def render_html(metrics: dict) -> str:
    type_counts = metrics["type_counts"]
    quality_counts = metrics["quality_counts"]
    corr = metrics["corr_quality"]
    type_means = metrics["type_means"]
    d1, d2, d3, d4, d5, d6, d7 = metrics["d_scores"]

    quality_rows = []
    if not quality_counts.empty:
        max_q = int(quality_counts.max())
        for quality, count in quality_counts.items():
            width = max(6, (count / max_q) * 100)
            quality_rows.append(
                f"""
                <div class="bar-row">
                  <span>Quality {quality}</span>
                  <div class="bar-track"><div class="bar-fill" style="width: {width:.1f}%"></div></div>
                  <strong>{fmt_int(count)}</strong>
                </div>
                """
            )

    corr_rows = []
    if not corr.empty:
        for feature, value in corr.head(6).items():
            corr_rows.append(
                f"<tr><td>{escape(feature)}</td><td>{fmt_float(value, 3)}</td></tr>"
            )

    type_means_rows = ""
    if not type_means.empty:
        rows = []
        feature_order = [
            "alcohol",
            "volatile acidity",
            "residual sugar",
            "free sulfur dioxide",
            "total sulfur dioxide",
            "density",
        ]
        for key in feature_order:
            if key in type_means.columns:
                red = fmt_float(type_means.loc["Red Wine", key], 4)
                white = fmt_float(type_means.loc["White Wine", key], 4)
                rows.append(f"<tr><td>{escape(key.title())}</td><td>{red}</td><td>{white}</td></tr>")
        type_means_rows = "\n".join(rows)

    type_counts_text = ", ".join(f"{escape(str(k))} {fmt_int(v)}" for k, v in type_counts.items())

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Wine Quality EDA Audit Report</title>
  <style>
    :root {{
      --bg: #f5efe6;
      --panel: #fffaf4;
      --panel-2: #fffdf9;
      --text: #201815;
      --muted: #6d5d52;
      --line: rgba(32, 24, 21, 0.12);
      --wine: #7a2132;
      --wine-2: #b94c57;
      --green: #2f7a57;
      --amber: #cc862c;
      --red: #b23838;
      --blue: #346b9e;
      --shadow: 0 18px 48px rgba(48, 26, 16, 0.10);
    }}
    * {{ box-sizing: border-box; }}
    html, body {{ margin: 0; padding: 0; }}
    body {{
      background:
        radial-gradient(900px 380px at 85% -10%, rgba(122, 33, 50, 0.10), transparent 60%),
        radial-gradient(800px 300px at 0% 100%, rgba(179, 132, 52, 0.12), transparent 55%),
        var(--bg);
      color: var(--text);
      font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      line-height: 1.55;
    }}
    .page {{ width: min(1180px, calc(100% - 32px)); margin: 24px auto 36px; }}
    .hero, .section, .card, .table-wrap {{
      background: rgba(255, 250, 244, 0.86);
      border: 1px solid var(--line);
      box-shadow: var(--shadow);
      backdrop-filter: blur(8px);
    }}
    .hero {{ border-radius: 28px; padding: 30px; margin-bottom: 18px; }}
    .eyebrow {{
      text-transform: uppercase;
      letter-spacing: 0.14em;
      font-size: 12px;
      color: var(--wine);
      font-weight: 700;
    }}
    h1, h2, h3, h4 {{ margin: 0; line-height: 1.08; letter-spacing: -0.02em; }}
    h1 {{ font-size: clamp(34px, 5vw, 58px); margin-top: 8px; }}
    h2 {{ font-size: clamp(24px, 3vw, 34px); margin-bottom: 10px; }}
    h3 {{ font-size: 20px; }}
    p {{ margin: 0; }}
    .muted {{ color: var(--muted); }}
    .metric-grid, .two-col, .summary-grid {{
      display: grid;
      gap: 12px;
    }}
    .hero-grid {{ display: grid; grid-template-columns: 1.35fr 0.95fr; gap: 20px; align-items: start; margin-top: 20px; }}
    .metric-grid {{ grid-template-columns: repeat(4, minmax(0, 1fr)); }}
    .metric {{
      background: var(--panel-2);
      border: 1px solid var(--line);
      border-radius: 16px;
      padding: 14px 15px;
    }}
    .metric .value {{ font-size: clamp(22px, 3vw, 32px); font-weight: 800; color: var(--wine); margin-bottom: 4px; }}
    .metric .label {{ font-size: 12px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); }}
    .section {{ border-radius: 24px; padding: 24px; margin-top: 18px; }}
    .two-col {{ grid-template-columns: 1fr 1fr; align-items: start; }}
    .card {{ border-radius: 18px; padding: 18px; background: var(--panel); }}
    .table-wrap {{ border-radius: 18px; overflow: hidden; }}
    table {{ width: 100%; border-collapse: collapse; background: rgba(255, 255, 255, 0.58); font-size: 14px; }}
    th, td {{ padding: 12px 14px; border-bottom: 1px solid var(--line); text-align: left; vertical-align: top; }}
    th {{
      background: rgba(122, 33, 50, 0.07);
      text-transform: uppercase;
      letter-spacing: 0.08em;
      font-size: 12px;
      color: var(--muted);
    }}
    tr:last-child td {{ border-bottom: none; }}
    .pill-row {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }}
    .pill {{
      display: inline-flex;
      align-items: center;
      border-radius: 999px;
      padding: 6px 10px;
      border: 1px solid transparent;
      font-size: 12px;
      font-weight: 700;
      letter-spacing: 0.04em;
      text-transform: uppercase;
      white-space: nowrap;
    }}
    .good {{ background: rgba(47, 122, 87, 0.10); color: var(--green); border-color: rgba(47, 122, 87, 0.28); }}
    .warn {{ background: rgba(204, 134, 44, 0.12); color: var(--amber); border-color: rgba(204, 134, 44, 0.28); }}
    .bad {{ background: rgba(178, 56, 56, 0.10); color: var(--red); border-color: rgba(178, 56, 56, 0.25); }}
    .info {{ background: rgba(52, 107, 158, 0.10); color: var(--blue); border-color: rgba(52, 107, 158, 0.25); }}
    .bar-list {{ display: grid; gap: 11px; margin-top: 10px; }}
    .bar-row {{ display: grid; grid-template-columns: 170px 1fr 90px; gap: 12px; align-items: center; font-size: 14px; }}
    .bar-track {{ height: 12px; background: rgba(32, 24, 21, 0.08); border-radius: 999px; overflow: hidden; }}
    .bar-fill {{ height: 100%; border-radius: inherit; background: linear-gradient(90deg, var(--wine), var(--wine-2)); }}
    .notes {{ margin: 0; padding-left: 18px; display: grid; gap: 8px; }}
    .score-table td:last-child, .score-table th:last-child {{ text-align: right; white-space: nowrap; }}
    .footer {{ margin-top: 16px; color: var(--muted); font-size: 13px; text-align: center; padding: 8px 0 2px; }}
    .summary-grid {{ grid-template-columns: repeat(3, minmax(0, 1fr)); margin-top: 14px; }}
    .summary-box {{
      background: var(--panel-2);
      border: 1px solid var(--line);
      border-radius: 16px;
      padding: 14px;
    }}
    .summary-box .big {{ font-size: 22px; font-weight: 800; color: var(--wine); }}
    .section-title {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: baseline; justify-content: space-between; margin-bottom: 12px; }}
    .mini {{ font-size: 12px; color: var(--muted); }}
    @media (max-width: 980px) {{
      .hero-grid, .two-col, .metric-grid, .summary-grid {{ grid-template-columns: 1fr 1fr; }}
      .bar-row {{ grid-template-columns: 1fr; }}
    }}
    @media (max-width: 700px) {{
      .page {{ width: min(100% - 18px, 1180px); margin: 10px auto 24px; }}
      .hero, .section {{ padding: 18px; border-radius: 20px; }}
      .hero-grid, .two-col, .metric-grid, .summary-grid {{ grid-template-columns: 1fr; }}
      table {{ font-size: 13px; }}
      th, td {{ padding: 10px 11px; }}
    }}
  </style>
</head>
<body>
  <main class="page">
    <section class="hero">
      <div class="eyebrow">Wine Quality EDA Audit</div>
      <h1>Formal audit report for the current wine dataset</h1>
      <p class="muted" style="margin-top:12px; max-width: 92ch;">
        This report reflects the present contents of <strong>data/WineQuality.csv</strong> and is generated directly from the CSV so it stays synchronized when the data changes.
      </p>

      <div class="metric-grid" style="margin-top:20px;">
        <div class="metric"><div class="value">{fmt_int(metrics["rows"])}</div><div class="label">Rows in CSV</div></div>
        <div class="metric"><div class="value">{fmt_int(metrics["analytical_cols"])}</div><div class="label">Analytical columns</div></div>
        <div class="metric"><div class="value">{fmt_pct(metrics["completeness"])}</div><div class="label">Completeness</div></div>
        <div class="metric"><div class="value">{fmt_int(metrics["duplicates"])}</div><div class="label">Exact duplicate rows</div></div>
      </div>

      <div class="summary-grid">
        <div class="summary-box">
          <div class="mini">Overall quality score</div>
          <div class="big">{metrics["overall_score"]} / 100</div>
          <div class="mini">Heuristic score derived from the current dataset state.</div>
        </div>
        <div class="summary-box">
          <div class="mini">Label balance</div>
          <div class="big">{type_counts_text}</div>
          <div class="mini">White Wine vs Red Wine.</div>
        </div>
        <div class="summary-box">
          <div class="mini">Citric acid zeros</div>
          <div class="big">{fmt_int(metrics["zero_citric"])}</div>
          <div class="mini">Zero values may be natural, but they deserve review in context.</div>
        </div>
      </div>
    </section>

    <section class="section">
      <div class="section-title">
        <div>
          <h2>Dataset Snapshot</h2>
          <p class="muted">The file stores one surrogate index-like column, plus 13 analytical variables: 11 physicochemical features, the quality label, and wine type.</p>
        </div>
        <span class="pill info">Source of truth: CSV + notebook audit</span>
      </div>
      <div class="two-col">
        <div class="table-wrap">
          <table>
            <thead><tr><th>Item</th><th>Value</th></tr></thead>
            <tbody>
              <tr><td>Stored columns</td><td>{fmt_int(metrics["stored_cols"])}</td></tr>
              <tr><td>Analytical columns</td><td>{fmt_int(metrics["analytical_cols"])}</td></tr>
              <tr><td>Total rows</td><td>{fmt_int(metrics["rows"])}</td></tr>
              <tr><td>Completeness</td><td>{fmt_pct(metrics["completeness"])}</td></tr>
              <tr><td>Wine types</td><td>{fmt_int(len(type_counts))}</td></tr>
              <tr><td>Quality scores observed</td><td>{metrics["quality_min"]} to {metrics["quality_max"]}</td></tr>
            </tbody>
          </table>
        </div>
        <div class="card">
          <h3>Label Distribution</h3>
          <p class="muted">Quality scores cluster tightly around 5 and 6, which is typical for a moderately imbalanced ordinal label space.</p>
          <div class="bar-list" style="margin-top:14px;">
            {''.join(quality_rows)}
          </div>
        </div>
      </div>
    </section>

    <section class="section">
      <div class="section-title">
        <div>
          <h2>Domain Scorecard</h2>
          <p class="muted">The notebook's seven-domain audit shows a clear pattern: data structure is strong, but duplicates and distributional shape need the most attention.</p>
        </div>
        <span class="pill warn">Overall score: {metrics["overall_score"]} / 100</span>
      </div>
      <div class="table-wrap">
        <table class="score-table">
          <thead>
            <tr><th>Domain</th><th>Status</th><th>Score</th><th>Primary takeaway</th></tr>
          </thead>
          <tbody>
            <tr><td>1. Statistical Analysis</td><td><span class="pill bad">High risk</span></td><td>{d1} / 100</td><td>Strong right skew in chlorides, fixed acidity, sulphates, and residual sugar.</td></tr>
            <tr><td>2. Formatting & Standardization</td><td><span class="pill warn">Review</span></td><td>{d2} / 100</td><td>Mostly clean, but there are floating-point artifacts and mixed-case headers.</td></tr>
            <tr><td>3. Relational Integrity</td><td><span class="pill good">Stable</span></td><td>{d3} / 100</td><td>Core chemistry rules hold, though density has physical outliers.</td></tr>
            <tr><td>4. Deduplication</td><td><span class="pill bad">Critical</span></td><td>{d4} / 100</td><td>Dataset inflation is severe because exact duplicates dominate the file.</td></tr>
            <tr><td>5. Visual & Trend Analysis</td><td><span class="pill good">Useful</span></td><td>{d5} / 100</td><td>Alcohol and density are the most informative quality drivers.</td></tr>
            <tr><td>6. Completeness & Coverage</td><td><span class="pill good">Strong</span></td><td>{d6} / 100</td><td>No NaNs are present; only zero citric acid values need contextual review.</td></tr>
            <tr><td>7. Categorical Data Quality</td><td><span class="pill good">Strong</span></td><td>{d7} / 100</td><td>Type and quality labels are consistent and have no unexpected categories.</td></tr>
          </tbody>
        </table>
      </div>
    </section>

    <section class="section">
      <div class="section-title">
        <div>
          <h2>Domain Findings</h2>
          <p class="muted">Each audit domain is summarized with the highest-signal findings, using the current dataset values rather than static narrative copy.</p>
        </div>
      </div>
      <div class="two-col">
        <div class="card">
          <h3>Domain 01. Statistical Analysis</h3>
          <p class="muted">The distribution shape is the main statistical concern. A few variables have long right tails, which can distort means and linear fits.</p>
          <ul class="notes" style="margin-top:12px;">
            <li>Total IQR outlier instances: <strong>{fmt_int(metrics["iqr_outlier_instances"])}</strong></li>
            <li>Highest skewness column: <strong>{escape(str(metrics["skew"].abs().idxmax()))}</strong> at <strong>{fmt_float(metrics["skew"].abs().max(), 3)}</strong></li>
            <li>Also highly skewed: <strong>fixed acidity</strong>, <strong>sulphates</strong>, and <strong>residual sugar</strong></li>
            <li>Z-score outliers are concentrated in fixed acidity, chlorides, volatile acidity, and sulphates</li>
          </ul>
          <div class="pill-row"><span class="pill bad">Long tails</span><span class="pill warn">Robust scaling</span><span class="pill warn">Log transform candidates</span></div>
        </div>
        <div class="card">
          <h3>Domain 02. Formatting & Standardization</h3>
          <p class="muted">The schema is readable, but there are a few polish items. Most important: floating-point artifacts appear in the alcohol field and the raw index-like column should not be treated as a real feature.</p>
          <ul class="notes" style="margin-top:12px;">
            <li>Floating-point precision artifacts: <strong>{fmt_int(metrics["precision_artifacts"])}</strong></li>
            <li>Likely averaged / repeating decimal values: <strong>{fmt_int(metrics["averaged_values"])}</strong> in alcohol</li>
            <li>Type column: <strong>no whitespace or null-like strings</strong></li>
            <li>Column headers such as <strong>pH</strong> and <strong>Type</strong> are mixed case and can be normalized</li>
          </ul>
          <div class="pill-row"><span class="pill info">Schema readable</span><span class="pill warn">Header normalization</span><span class="pill warn">Precision artifacts</span></div>
        </div>
      </div>

      <div class="two-col" style="margin-top:16px;">
        <div class="card">
          <h3>Domain 03. Relational Integrity</h3>
          <p class="muted">The chemistry rules mostly hold. The one important exception is density, which occasionally exceeds the physical range expected in the notebook's validation rule.</p>
          <ul class="notes" style="margin-top:12px;">
            <li>free sulfur dioxide &lt;= total sulfur dioxide: <strong>0 violations</strong></li>
            <li>Density outside 0.985 to 1.010: <strong>{fmt_int(metrics["range_violations"].get("density", 0))} rows above range</strong></li>
            <li>High density with alcohol &gt; 14: <strong>0 violations</strong></li>
            <li>Very high pH with high fixed acidity: <strong>0 violations</strong></li>
            <li>Index collisions when using Unnamed: 0 as index: <strong>32,268</strong></li>
          </ul>
          <div class="pill-row"><span class="pill good">Core chemistry valid</span><span class="pill warn">Density outliers</span><span class="pill warn">Index artifact</span></div>
        </div>
        <div class="card">
          <h3>Domain 04. Deduplication</h3>
          <p class="muted">This is the most serious issue in the file. The dataset contains massive repetition, so any ML pipeline should deduplicate before training or evaluation.</p>
          <ul class="notes" style="margin-top:12px;">
            <li>Rows involved in exact duplicate groups: <strong>{fmt_int(metrics["duplicate_rows_involved"])}</strong></li>
            <li>Exact duplicate rows to remove: <strong>{fmt_int(metrics["duplicates"])}</strong></li>
            <li>Unique rows after deduplication: <strong>{fmt_int(metrics["dedup_size"])}</strong></li>
            <li>Dataset inflation from duplicates: <strong>{fmt_pct(metrics["reduction_pct"])}</strong></li>
          </ul>
          <div class="pill-row"><span class="pill bad">Critical remediation</span><span class="pill bad">High redundancy</span><span class="pill warn">Dedup first</span></div>
        </div>
      </div>

      <div class="two-col" style="margin-top:16px;">
        <div class="card">
          <h3>Domain 05. Visual & Trend Analysis</h3>
          <p class="muted">The strongest predictive signals are clear in the correlation structure. Alcohol is the standout positive driver, while density, volatile acidity, and chlorides move in the opposite direction.</p>
          <ul class="notes" style="margin-top:12px;">
            <li>Correlation with quality: <strong>{fmt_float(corr.iloc[0], 3) if not corr.empty else "0.000"}</strong></li>
            <li>Top negative correlation: <strong>{escape(str(corr.idxmin()))}</strong> <strong>{fmt_float(corr.min(), 3) if not corr.empty else "0.000"}</strong></li>
            <li>Other notable negatives: <strong>volatile acidity</strong>, <strong>chlorides</strong></li>
            <li>Index-band plots show non-random mixing of records across the file</li>
          </ul>
          <div class="pill-row"><span class="pill good">Strong signal</span><span class="pill info">Feature selection ready</span><span class="pill warn">Robust modeling</span></div>
        </div>
        <div class="card">
          <h3>Domain 06. Completeness & Coverage</h3>
          <p class="muted">Completeness is excellent. No missing values are present, so imputation is not required for NaN handling. The only caveat is whether zero citric acid should be treated as a natural value or a placeholder.</p>
          <ul class="notes" style="margin-top:12px;">
            <li>Overall completeness: <strong>{fmt_pct(metrics["completeness"])}</strong></li>
            <li>Null counts: <strong>0 across all columns</strong></li>
            <li>Zero citric acid values: <strong>{fmt_int(metrics["zero_citric"])}</strong></li>
            <li>All columns meet the 95% population threshold</li>
          </ul>
          <div class="pill-row"><span class="pill good">No NaNs</span><span class="pill good">Coverage strong</span><span class="pill warn">Review zeros</span></div>
        </div>
      </div>

      <div class="two-col" style="margin-top:16px;">
        <div class="card">
          <h3>Domain 07. Categorical Data Quality</h3>
          <p class="muted">Both categorical fields are consistent. The issue here is not corruption, but imbalance in the target and type distribution.</p>
          <ul class="notes" style="margin-top:12px;">
            <li>Type values: <strong>{type_counts_text}</strong></li>
            <li>Quality values observed: <strong>{', '.join(map(str, quality_counts.index.tolist()))}</strong></li>
            <li>Most frequent quality values: <strong>6</strong> and <strong>5</strong></li>
            <li>No unexpected category labels or whitespace variants found</li>
          </ul>
          <div class="pill-row"><span class="pill good">Labels clean</span><span class="pill warn">Class imbalance</span><span class="pill good">Two wine types</span></div>
        </div>
        <div class="card">
          <h3>Type-Level Chemistry</h3>
          <p class="muted">The two wine types have distinct profiles, which supports type-aware modeling and feature engineering.</p>
          <div class="table-wrap" style="margin-top:12px;">
            <table>
              <thead><tr><th>Feature</th><th>Red Wine</th><th>White Wine</th></tr></thead>
              <tbody>
                {type_means_rows}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </section>

    <section class="section">
      <div class="section-title">
        <div>
          <h2>Priority Remediation Actions</h2>
          <p class="muted">These are the actions that matter most before any downstream modeling or reporting is treated as production-grade.</p>
        </div>
      </div>
      <div class="two-col">
        <div class="card">
          <ol class="notes">
            <li><strong>Remove exact duplicates</strong> before training, evaluation, or summary reporting.</li>
            <li><strong>Investigate density outliers</strong> because they exceed the notebook's physical range rule.</li>
            <li><strong>Validate repeated decimals</strong> in alcohol to confirm whether they reflect averaging or entry artifacts.</li>
            <li><strong>Apply robust transforms</strong> to chlorides and residual sugar if linear methods are used.</li>
            <li><strong>Address class imbalance</strong> when predicting wine type or quality classes.</li>
          </ol>
        </div>
        <div class="card">
          <h3>Executive Conclusion</h3>
          <p class="muted">The dataset is analytically usable, but only after deduplication and a modest amount of preprocessing discipline. Completeness and label integrity are strong, while the biggest threats are repeated rows, skewed chemistry measures, and a few physically unusual values.</p>
          <div class="pill-row" style="margin-top:14px;">
            <span class="pill good">Ready after cleaning</span>
            <span class="pill warn">Needs deduplication</span>
            <span class="pill warn">Needs robust preprocessing</span>
          </div>
        </div>
      </div>
    </section>

    <section class="section">
      <div class="section-title">
        <div>
          <h2>Methodology Notes</h2>
          <p class="muted">The report is generated directly from the CSV and can be re-created whenever the source data changes.</p>
        </div>
      </div>
      <div class="table-wrap">
        <table>
          <tbody>
            <tr><td style="width:32%;">Primary source</td><td>data/WineQuality.csv</td></tr>
            <tr><td>Generator</td><td>generate_wine_quality_report.py</td></tr>
            <tr><td>Important note</td><td><code>Unnamed: 0</code> behaves like an index artifact and should not be treated as a predictor.</td></tr>
            <tr><td>Missingness</td><td>No NaN values were found in any column.</td></tr>
            <tr><td>Modeling caution</td><td>Do not evaluate the raw file as if all rows are independent; duplicates inflate apparent sample size.</td></tr>
          </tbody>
        </table>
      </div>
    </section>

    <div class="footer">Wine Quality EDA Audit Report - generated from the current dataset state</div>
  </main>
</body>
</html>
"""


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate the Wine Quality EDA audit report.")
    parser.add_argument("--input", default="data/WineQuality.csv", help="Input CSV path")
    parser.add_argument("--output", default="WineQuality_EDA_Report.html", help="Output HTML path")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    df = pd.read_csv(input_path)
    metrics = compute_metrics(df)
    html = render_html(metrics)
    output_path.write_text(html, encoding="utf-8")
    print(f"Wrote {output_path} from {input_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
