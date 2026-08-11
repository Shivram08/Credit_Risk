"""
Phase 6, Part A — presentation-quality static figures for README.md and
dashboard.html. Reuses saved metrics from Phases 2-4 (no re-scoring), so
these are guaranteed consistent with docs/model_governance.md.

Palette (validated via dataviz skill's validate_palette.js, all checks pass):
  Champion = blue #2a78d6, Challenger = orange #eb6834 — used consistently
  across every figure so "blue = champion, orange = challenger" only needs
  to be learned once.
"""
import json

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd

matplotlib.use("Agg")

METRICS_DIR = "e:/credit_risk/outputs/metrics"
FIGURES_DIR = "e:/credit_risk/outputs/figures"

# --- palette / chrome (dataviz skill reference palette, light mode) ---
BLUE = "#2a78d6"  # champion
ORANGE = "#eb6834"  # challenger
INK = "#0b0b0b"  # primary ink (ground truth / actual)
SECONDARY_INK = "#52514e"
MUTED = "#898781"  # de-emphasized series / muted labels
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"
SURFACE = "#fcfcfb"

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.family": "sans-serif",
        "text.color": INK,
        "axes.edgecolor": BASELINE,
        "axes.labelcolor": SECONDARY_INK,
        "axes.titlecolor": INK,
        "axes.titleweight": "bold",
        "axes.titlesize": 13,
        "axes.labelsize": 10.5,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "legend.frameon": False,
        "legend.fontsize": 9.5,
        "lines.linewidth": 2,
        "lines.markersize": 6,
    }
)


def style_axes(ax, y_as_pct=True, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(BASELINE)
    ax.grid(axis=grid_axis, alpha=1.0, zorder=0)
    ax.set_axisbelow(True)
    if y_as_pct:
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))


# =============================================================================
# 1. Calibration by decile — champion vs. challenger (2016-2018 holdout)
# =============================================================================
champ_cal = pd.read_csv(f"{METRICS_DIR}/champion_calibration.csv")
chal_cal = pd.read_csv(f"{METRICS_DIR}/challenger_calibration.csv")

fig, ax = plt.subplots(figsize=(9, 6))
ax.plot(champ_cal["decile"], champ_cal["actual_default_rate"], color=BLUE, linestyle="-", marker="o", label="Champion — Actual")
ax.plot(champ_cal["decile"], champ_cal["avg_predicted"], color=BLUE, linestyle="--", marker="^", markerfacecolor="white", label="Champion — Predicted")
ax.plot(chal_cal["decile"], chal_cal["actual_default_rate"], color=ORANGE, linestyle="-", marker="s", label="Challenger — Actual")
ax.plot(chal_cal["decile"], chal_cal["avg_predicted"], color=ORANGE, linestyle="--", marker="v", markerfacecolor="white", label="Challenger — Predicted")
style_axes(ax)
ax.set_xticks(range(1, 11))
ax.set_xlabel("Predicted-risk decile (1 = lowest risk)")
ax.set_ylabel("Default rate")
ax.set_title("Calibration by Decile — Champion vs. Challenger")
ax.text(0.01, 1.06, "2016-2018 holdout · both models under-predict at every decile", transform=ax.transAxes, fontsize=9.5, color=SECONDARY_INK)
ax.legend(loc="upper left")
fig.tight_layout()
fig.savefig(f"{FIGURES_DIR}/calibration_by_model.png", dpi=160)
plt.close(fig)

# =============================================================================
# 2. Vintage drift curve — predicted vs. actual by issue_year, both models
# =============================================================================
backtest = pd.read_csv(f"{METRICS_DIR}/vintage_backtest.csv")
champ_bt = backtest[backtest["model"] == "champion"].sort_values("issue_year")
chal_bt = backtest[backtest["model"] == "challenger"].sort_values("issue_year")

fig, ax = plt.subplots(figsize=(10.5, 6))
ax.axvspan(2015.5, 2018.5, color=BASELINE, alpha=0.18, zorder=0, lw=0)
ax.text(2017, ax.get_ylim()[1], "", alpha=0)  # placeholder to lock ylim before annotate below
ax.plot(champ_bt["issue_year"], champ_bt["actual_default_rate"], color=INK, linestyle="-", marker="o", linewidth=2.5, label="Actual (realized default rate)")
ax.plot(champ_bt["issue_year"], champ_bt["avg_predicted"], color=BLUE, linestyle="--", marker="^", markerfacecolor="white", label="Champion — Predicted")
ax.plot(chal_bt["issue_year"], chal_bt["avg_predicted"], color=ORANGE, linestyle="--", marker="s", markerfacecolor="white", label="Challenger — Predicted")
style_axes(ax)
ax.set_xticks(champ_bt["issue_year"])
ax.set_xlabel("Issue year (vintage)")
ax.set_ylabel("Default rate")
ax.set_title("Predicted vs. Actual Default Rate by Vintage")
ymax = max(champ_bt["actual_default_rate"].max(), chal_bt["actual_default_rate"].max()) * 1.18
ax.set_ylim(0, ymax)
ax.annotate(
    "Out-of-time holdout\n(2016-2018)", xy=(2017, ymax * 0.94), ha="center", va="top", fontsize=9.5, color=SECONDARY_INK,
)
ax.text(0.01, 1.06, "Both models track training vintages well, then drift almost identically out-of-sample", transform=ax.transAxes, fontsize=9.5, color=SECONDARY_INK)
ax.legend(loc="upper left")
fig.tight_layout()
fig.savefig(f"{FIGURES_DIR}/vintage_drift_curve.png", dpi=160)
plt.close(fig)

# =============================================================================
# 3. Age-matched vintage curves — censoring investigation centerpiece
# =============================================================================
age_curve = pd.read_csv(f"{METRICS_DIR}/censoring_age_curve.csv")

fig, ax = plt.subplots(figsize=(9, 6.5))
for year, g in age_curve.groupby("issue_year"):
    g = g.sort_values("age_band_months")
    if year == 2018:
        continue
    ax.plot(g["age_band_months"], g["default_rate_by_age"], color=MUTED, linewidth=1.2, alpha=0.75, zorder=2)
g2018 = age_curve[age_curve["issue_year"] == 2018].sort_values("age_band_months")
ax.plot(g2018["age_band_months"], g2018["default_rate_by_age"], color=BLUE, linewidth=3, marker="o", markersize=8, zorder=5, label="2018")
# proxy legend entry for the "other vintages" gray group
ax.plot([], [], color=MUTED, linewidth=1.5, alpha=0.75, label="2007-2017 (each line one vintage)")
style_axes(ax)
ax.set_xticks([6, 9, 12])
ax.set_xlabel("Months on book (fixed loan age)")
ax.set_ylabel("Cumulative default rate")
ax.set_title("Age-Matched Default Rate by Vintage")
ax.text(0.01, 1.08, "2018 is the lowest of all 12 vintages at every age — censoring alone doesn't explain this", transform=ax.transAxes, fontsize=9.5, color=SECONDARY_INK)
ax.legend(loc="upper left")
fig.tight_layout()
fig.savefig(f"{FIGURES_DIR}/age_matched_curves.png", dpi=160)
plt.close(fig)

# =============================================================================
# 4. Recalibration before/after — champion & challenger
# =============================================================================
champ_recal = pd.read_csv(f"{METRICS_DIR}/champion_recalibrated_calibration.csv")
chal_recal = pd.read_csv(f"{METRICS_DIR}/challenger_recalibrated_calibration.csv")

fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
for ax, name, hue, before, after in [
    (axes[0], "Champion", BLUE, champ_cal, champ_recal),
    (axes[1], "Challenger", ORANGE, chal_cal, chal_recal),
]:
    ax.plot(before["decile"], before["actual_default_rate"], color=INK, linestyle="-", marker="o", label="Actual")
    ax.plot(before["decile"], before["avg_predicted"], color=hue, linestyle="--", alpha=0.55, marker="^", markerfacecolor="white", label="Predicted (before)")
    ax.plot(after["decile"], after["avg_predicted"], color=hue, linestyle="-", marker="D", label="Predicted (after)")
    style_axes(ax)
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("Predicted-risk decile")
    ax.set_title(name)
    ax.legend(loc="upper left")
axes[0].set_ylabel("Default rate")
fig.suptitle("Recalibration Diagnostic — Before vs. After (2016-2018 Holdout)", fontweight="bold", fontsize=13, y=1.02)
fig.text(0.5, 0.965, "Diagnostic only — uses each vintage's realized rate as an input, not a deployable method (see docs/model_governance.md §6)", ha="center", fontsize=9, color=SECONDARY_INK)
fig.tight_layout()
fig.savefig(f"{FIGURES_DIR}/recalibration_comparison.png", dpi=160, bbox_inches="tight")
plt.close(fig)

# =============================================================================
# 5. Feature importance — challenger, top 15 by gain
# =============================================================================
importance = pd.read_csv(f"{METRICS_DIR}/challenger_feature_importance.csv").head(15).sort_values("gain_importance")

fig, ax = plt.subplots(figsize=(8.5, 7))
ax.barh(importance["feature"], importance["gain_importance"], color=ORANGE, height=0.62)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_visible(False)
ax.spines["bottom"].set_color(BASELINE)
ax.grid(axis="x", color=GRID, linewidth=0.7)
ax.set_axisbelow(True)
ax.tick_params(axis="y", colors=INK, labelsize=10)
ax.tick_params(axis="x", colors=MUTED)
ax.set_xlabel("Gain importance")
ax.set_title("Challenger Feature Importance — Top 15")
fig.tight_layout()
fig.savefig(f"{FIGURES_DIR}/feature_importance_top15.png", dpi=160)
plt.close(fig)

print("Saved 5 figures to", FIGURES_DIR)
for f in [
    "calibration_by_model.png",
    "vintage_drift_curve.png",
    "age_matched_curves.png",
    "recalibration_comparison.png",
    "feature_importance_top15.png",
]:
    print(" -", f)
