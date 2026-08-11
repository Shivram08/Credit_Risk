"""
Phase 6, Part B — standalone interactive dashboard.

Builds dashboard.html at the repo root: a single self-contained file (Plotly
loaded from CDN, all chart data inlined as aggregated JSON — no loose loan-
level data, no server, opens by double-click). Reuses the same saved metrics
as models/visualizations.py so the static and interactive views agree.
"""
import json

import pandas as pd

METRICS_DIR = "e:/credit_risk/outputs/metrics"
OUT_PATH = "e:/credit_risk/dashboard.html"

with open(f"{METRICS_DIR}/champion_metrics.json") as f:
    champ_m = json.load(f)
with open(f"{METRICS_DIR}/challenger_metrics.json") as f:
    chal_m = json.load(f)

backtest = pd.read_csv(f"{METRICS_DIR}/vintage_backtest.csv")
champ_bt = backtest[backtest["model"] == "champion"].sort_values("issue_year")
chal_bt = backtest[backtest["model"] == "challenger"].sort_values("issue_year")

age_curve = pd.read_csv(f"{METRICS_DIR}/censoring_age_curve.csv")
age_by_year = {}
for year, g in age_curve.groupby("issue_year"):
    g = g.sort_values("age_band_months")
    age_by_year[str(int(year))] = {
        "age": g["age_band_months"].tolist(),
        "rate": g["default_rate_by_age"].tolist(),
    }

champ_cal = pd.read_csv(f"{METRICS_DIR}/champion_calibration.csv").sort_values("decile")
chal_cal = pd.read_csv(f"{METRICS_DIR}/challenger_calibration.csv").sort_values("decile")
champ_recal = pd.read_csv(f"{METRICS_DIR}/champion_recalibrated_calibration.csv").sort_values("decile")
chal_recal = pd.read_csv(f"{METRICS_DIR}/challenger_recalibrated_calibration.csv").sort_values("decile")

DATA = {
    "backtest": {
        "issue_years": champ_bt["issue_year"].tolist(),
        "actual": champ_bt["actual_default_rate"].tolist(),
        "champion_predicted": champ_bt["avg_predicted"].tolist(),
        "challenger_predicted": chal_bt["avg_predicted"].tolist(),
    },
    "age_curve": age_by_year,
    "recal": {
        "champion": {
            "decile": champ_cal["decile"].tolist(),
            "actual": champ_cal["actual_default_rate"].tolist(),
            "before": champ_cal["avg_predicted"].tolist(),
            "after": champ_recal["avg_predicted"].tolist(),
        },
        "challenger": {
            "decile": chal_cal["decile"].tolist(),
            "actual": chal_cal["actual_default_rate"].tolist(),
            "before": chal_cal["avg_predicted"].tolist(),
            "after": chal_recal["avg_predicted"].tolist(),
        },
    },
    "summary": {
        "champion_auc": champ_m["auc"],
        "champion_ks": champ_m["ks_statistic"],
        "challenger_auc": chal_m["auc"],
        "challenger_ks": chal_m["ks_statistic"],
        "total_loans": champ_m["n_train"] + champ_m["n_holdout"],
        "overall_default_rate": (
            champ_m["train_default_rate"] * champ_m["n_train"] + champ_m["holdout_default_rate"] * champ_m["n_holdout"]
        )
        / (champ_m["n_train"] + champ_m["n_holdout"]),
        "holdout_n": champ_m["n_holdout"],
        "holdout_default_rate": champ_m["holdout_default_rate"],
    },
}

DATA_JSON = json.dumps(DATA)

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Champion/Challenger Credit Loss Forecasting — Dashboard</title>
<script src="https://cdn.plot.ly/plotly-2.32.0.min.js"></script>
<style>
  :root {
    --surface-1: #fcfcfb; --page: #f9f9f7; --text-primary: #0b0b0b; --text-secondary: #52514e;
    --muted: #898781; --grid: #e1e0d9; --baseline: #c3c2b7; --blue: #2a78d6; --orange: #eb6834;
  }
  * { box-sizing: border-box; }
  body {
    font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
    background: var(--page); color: var(--text-primary); margin: 0; padding: 28px 32px 40px;
  }
  h1 { font-size: 22px; margin: 0 0 4px; }
  .subtitle { color: var(--text-secondary); margin-bottom: 22px; font-size: 14px; }
  .stats-row { display: flex; gap: 14px; flex-wrap: wrap; margin-bottom: 28px; }
  .stat-tile {
    background: var(--surface-1); border: 1px solid var(--baseline); border-radius: 10px;
    padding: 14px 20px; min-width: 148px; flex: 1 1 148px;
  }
  .stat-label { font-size: 11.5px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
  .stat-value { font-size: 23px; font-weight: 700; margin-top: 5px; }
  .stat-value.blue { color: var(--blue); }
  .stat-value.orange { color: var(--orange); }
  .stat-sub { font-size: 12px; color: var(--text-secondary); margin-top: 2px; }
  .chart-section {
    background: var(--surface-1); border: 1px solid var(--baseline); border-radius: 10px;
    padding: 18px 20px; margin-bottom: 22px;
  }
  .chart-section h2 { font-size: 16px; margin: 0 0 4px; }
  .chart-section p.note { color: var(--text-secondary); font-size: 13px; margin: 0 0 12px; }
  .chart-row { display: flex; gap: 16px; flex-wrap: wrap; }
  .chart-row > div { flex: 1 1 320px; min-width: 0; }
  footer { color: var(--muted); font-size: 12px; margin-top: 8px; }
  code { background: #eeece5; padding: 1px 5px; border-radius: 4px; font-size: 12px; }
</style>
</head>
<body>
  <h1>Champion/Challenger Credit Loss Forecasting</h1>
  <div class="subtitle">LendingClub 2007&ndash;2018 originations &middot; out-of-time vintage validation &middot; full write-up in <code>docs/model_governance.md</code></div>

  <div class="stats-row" id="stats-row"></div>

  <div class="chart-section">
    <h2>Predicted vs. Actual Default Rate by Vintage</h2>
    <p class="note">Click legend items to toggle a series. Shaded band = out-of-time holdout (2016&ndash;2018) &mdash; both models drift almost identically there.</p>
    <div id="chart-backtest" style="height:480px;"></div>
  </div>

  <div class="chart-section">
    <h2>Age-Matched Default Rate by Vintage &mdash; the Censoring Investigation</h2>
    <p class="note">Default rate at the same months-on-book for every vintage. Click a vintage in the legend to isolate it &mdash; 2018 (bold blue) is the lowest at every age, not just the youngest.</p>
    <div id="chart-age" style="height:520px;"></div>
  </div>

  <div class="chart-section">
    <h2>Recalibration Diagnostic &mdash; Before vs. After</h2>
    <p class="note">Diagnostic only &mdash; this rescales each vintage's predictions using that <em>same</em> vintage's realized outcome, so it is not a deployable forecasting method (see <code>docs/model_governance.md</code> &sect;6). It exists to test whether the drift above is fixable base-rate miscalibration &mdash; it is, for both models.</p>
    <div class="chart-row">
      <div id="chart-recal-champion" style="height:420px;"></div>
      <div id="chart-recal-challenger" style="height:420px;"></div>
    </div>
  </div>

  <footer>Generated from <code>outputs/metrics/*.csv</code> (aggregated vintage/decile-level data only &mdash; no loan-level records in this file). See <code>docs/model_governance.md</code> for full methodology and caveats.</footer>

<script>
const DATA = __DATA_JSON__;

const BLUE = "#2a78d6", ORANGE = "#eb6834", INK = "#0b0b0b", MUTED = "#a9a7a0", BASELINE = "#c3c2b7";
const GRID = "#e1e0d9";

const baseLayout = {
  paper_bgcolor: "#fcfcfb", plot_bgcolor: "#fcfcfb",
  font: { family: "system-ui, -apple-system, 'Segoe UI', sans-serif", color: "#0b0b0b" },
  margin: { t: 20, r: 20, b: 50, l: 60 },
  legend: { orientation: "h", y: -0.18 },
  yaxis: { tickformat: ".0%", gridcolor: GRID, zeroline: false },
  xaxis: { gridcolor: GRID, zeroline: false },
  hovermode: "x unified",
};
const config = { responsive: true, displaylogo: false, modeBarButtonsToRemove: ["lasso2d", "select2d"] };

// --- summary stat tiles ---
const s = DATA.summary;
const pct = (x, d = 2) => (x * 100).toFixed(d) + "%";
const tiles = [
  ["Total loans (2007-2018)", s.total_loans.toLocaleString(), ""],
  ["Overall default rate", pct(s.overall_default_rate), ""],
  ["Champion AUC / KS", s.champion_auc.toFixed(4) + " / " + s.champion_ks.toFixed(4), "blue"],
  ["Challenger AUC / KS", s.challenger_auc.toFixed(4) + " / " + s.challenger_ks.toFixed(4), "orange"],
  ["Holdout period", "2016-2018", ""],
  ["Holdout loans / default rate", s.holdout_n.toLocaleString() + " / " + pct(s.holdout_default_rate), ""],
];
document.getElementById("stats-row").innerHTML = tiles.map(
  ([label, value, cls]) => `<div class="stat-tile"><div class="stat-label">${label}</div><div class="stat-value ${cls}">${value}</div></div>`
).join("");

// --- 1. vintage backtest curve ---
const bt = DATA.backtest;
Plotly.newPlot("chart-backtest", [
  { x: bt.issue_years, y: bt.actual, name: "Actual (realized)", mode: "lines+markers", line: { color: INK, width: 3 }, marker: { size: 7 } },
  { x: bt.issue_years, y: bt.champion_predicted, name: "Champion — Predicted", mode: "lines+markers", line: { color: BLUE, width: 2, dash: "dash" }, marker: { size: 6, symbol: "triangle-up-open" } },
  { x: bt.issue_years, y: bt.challenger_predicted, name: "Challenger — Predicted", mode: "lines+markers", line: { color: ORANGE, width: 2, dash: "dash" }, marker: { size: 6, symbol: "square-open" } },
], {
  ...baseLayout,
  xaxis: { ...baseLayout.xaxis, title: "Issue year (vintage)", dtick: 1 },
  yaxis: { ...baseLayout.yaxis, title: "Default rate" },
  shapes: [{ type: "rect", x0: 2015.5, x1: 2018.5, y0: 0, y1: 1, yref: "paper", fillcolor: BASELINE, opacity: 0.18, line: { width: 0 } }],
  annotations: [{ x: 2017, y: 0.97, yref: "paper", text: "Out-of-time holdout", showarrow: false, font: { color: "#52514e", size: 12 } }],
}, config);

// --- 2. age-matched vintage curves (2018 highlighted, others togglable) ---
const years = Object.keys(DATA.age_curve).sort();
const ageTraces = years.map((y) => {
  const is2018 = y === "2018";
  return {
    x: DATA.age_curve[y].age, y: DATA.age_curve[y].rate, name: y,
    mode: "lines+markers",
    line: { color: is2018 ? BLUE : MUTED, width: is2018 ? 4 : 1.4 },
    marker: { size: is2018 ? 9 : 5 },
    opacity: is2018 ? 1 : 0.75,
  };
});
Plotly.newPlot("chart-age", ageTraces, {
  ...baseLayout,
  xaxis: { ...baseLayout.xaxis, title: "Months on book (fixed loan age)", tickvals: [6, 9, 12] },
  yaxis: { ...baseLayout.yaxis, title: "Cumulative default rate" },
  hovermode: "closest",
  legend: { ...baseLayout.legend, y: -0.22 },
}, config);

// --- 3. recalibration before/after, champion + challenger ---
function recalTraces(model, hue) {
  const d = DATA.recal[model];
  return [
    { x: d.decile, y: d.actual, name: "Actual", mode: "lines+markers", line: { color: INK, width: 2.5 }, marker: { size: 6 } },
    { x: d.decile, y: d.before, name: "Predicted (before)", mode: "lines+markers", line: { color: hue, width: 2, dash: "dash" }, opacity: 0.5, marker: { size: 5, symbol: "triangle-up-open" } },
    { x: d.decile, y: d.after, name: "Predicted (after)", mode: "lines+markers", line: { color: hue, width: 2.5 }, marker: { size: 6, symbol: "diamond" } },
  ];
}
const recalLayoutBase = {
  ...baseLayout,
  xaxis: { ...baseLayout.xaxis, title: "Predicted-risk decile", dtick: 1 },
  yaxis: { ...baseLayout.yaxis, title: "Default rate" },
};
Plotly.newPlot("chart-recal-champion", recalTraces("champion", BLUE), { ...recalLayoutBase, title: { text: "Champion", font: { size: 14 } } }, config);
Plotly.newPlot("chart-recal-challenger", recalTraces("challenger", ORANGE), { ...recalLayoutBase, title: { text: "Challenger", font: { size: 14 } } }, config);
</script>
</body>
</html>
"""

HTML = HTML.replace("__DATA_JSON__", DATA_JSON)

with open(OUT_PATH, "w", encoding="utf-8") as f:
    f.write(HTML)

import os

size_kb = os.path.getsize(OUT_PATH) / 1024
print(f"Saved: {OUT_PATH}")
print(f"File size: {size_kb:.1f} KB")
print(
    f"Embedded data points: backtest={len(DATA['backtest']['issue_years'])} years, "
    f"age_curve={len(DATA['age_curve'])} vintages x3 ages, "
    f"recal={sum(len(DATA['recal'][m]['decile']) for m in DATA['recal'])} decile rows"
)
