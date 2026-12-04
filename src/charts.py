"""Exhibits in a consulting style.

Conventions:
- The title states the finding, and a grey subtitle gives the measure and units.
- One accent colour for the recommended method; everything else is grey.
- Lines and bars are labelled directly instead of with legends where possible.
- No chart junk: no top or right borders, light gridlines only where they help reading values.
- Every exhibit carries a number and a source line.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NAVY = "#051C2C"       # text and actual values
ACCENT = "#2251FF"     # the recommended method
GREY_DARK = "#5B6770"
GREY = "#97A1AB"
GREY_LIGHT = "#C9CFD5"
GRID = "#E6E9ED"

LINE_COLORS = {"gbm": ACCENT, "ses": GREY_DARK, "ma4": GREY, "naive": GREY_LIGHT, "seasonal_naive": GREY_LIGHT}
SHORT_NAMES = {"gbm": "LightGBM", "ses": "Exponential smoothing", "ma4": "4-week moving average",
               "naive": "Last week's sales", "seasonal_naive": "Same week last year"}
SOURCE = ("Source: UCI Online Retail II (Chen, 2012), 200 best-selling products; "
          "backtest 5 Sep - 4 Dec 2011; analysis by Dev Kandala")

plt.rcParams.update({
    "font.family": ["Arial", "Helvetica", "Inter", "DejaVu Sans"],
    "font.size": 10,
    "text.color": NAVY, "axes.labelcolor": GREY_DARK, "xtick.color": GREY_DARK, "ytick.color": GREY_DARK,
    "axes.edgecolor": GREY_LIGHT, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.major.size": 0, "ytick.major.size": 0,
    "savefig.dpi": 200, "savefig.facecolor": "white",
})


def _frame(number, title, subtitle, figsize=(10, 5.6), source=SOURCE):
    fig = plt.figure(figsize=figsize)
    fig.text(0.04, 0.965, f"Exhibit {number}", fontsize=9, color=ACCENT, fontweight="bold", va="top")
    fig.text(0.04, 0.925, title, fontsize=14, fontweight="bold", color=NAVY, va="top")
    fig.text(0.04, 0.855, subtitle, fontsize=10, color=GREY_DARK, va="top")
    fig.text(0.04, 0.025, source, fontsize=7.5, color=GREY, va="bottom")
    return fig


def _hgrid(ax):
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)


def _label_line_ends(ax, items, x, min_gap):
    """Put each series name just right of its last point, nudging labels apart so they don't overlap."""
    items = sorted(items, key=lambda t: t[1])
    placed = []
    for name, y, color, weight in items:
        if placed and y - placed[-1] < min_gap:
            y = placed[-1] + min_gap
        placed.append(y)
        ax.text(x, y, name, color=color, fontsize=9, fontweight=weight, va="center")


def inventory_tradeoff(curves, path):
    fig = _frame(2, "At every service level, LightGBM forecasts need 16-22% less stock than a moving average",
                 "Fill rate achieved vs average stock held, as the reorder rule's service target rises from 80% to 99%")
    ax = fig.add_axes([0.08, 0.13, 0.88, 0.66])
    order = ["seasonal_naive", "naive", "ma4", "ses", "gbm"]
    for m in order[::-1]:
        g = curves[curves["model"] == m].sort_values("service_target")
        x, y = g["avg_stock_value_gbp"] / 1000, g["fill_rate"] * 100
        lw = 2.8 if m == "gbm" else 1.6
        ax.plot(x, y, color=LINE_COLORS[m], lw=lw, marker="o", ms=5 if m == "gbm" else 4,
                ls="--" if m == "seasonal_naive" else "-", zorder=3 if m == "gbm" else 2, label=SHORT_NAMES[m])
    leg = ax.legend(loc="upper left", frameon=False, fontsize=9, handlelength=1.8)
    leg.get_texts()[0].set_fontweight("bold")
    leg.get_texts()[0].set_color(ACCENT)

    # Highlight the gap at the moving average's 95%-target fill rate.
    ma = curves[(curves["model"] == "ma4") & (curves["service_target"] == 0.95)].iloc[0]
    g = curves[curves["model"] == "gbm"].sort_values("fill_rate")
    x_gbm = np.interp(ma["fill_rate"], g["fill_rate"], g["avg_stock_value_gbp"]) / 1000
    x_ma = ma["avg_stock_value_gbp"] / 1000
    yv = ma["fill_rate"] * 100
    ax.annotate("", xy=(x_gbm, yv), xytext=(x_ma, yv),
                arrowprops=dict(arrowstyle="<->", color=NAVY, lw=1.2, shrinkA=4, shrinkB=4))
    ax.text(x_ma + 6, yv - 0.15, f"{1 - x_gbm / x_ma:.0%} less stock (£{x_ma - x_gbm:.0f}k)\nat the same {yv:.1f}% fill rate",
            ha="left", va="top", fontsize=9, fontweight="bold", color=NAVY)

    _hgrid(ax)
    ax.set_xlabel("Average stock held (£ thousands)")
    ax.set_ylabel("Fill rate (% of demand met)")
    ax.set_xlim(left=75)
    fig.savefig(path)
    plt.close(fig)


def forecast_vs_actual(fc, path):
    fig = _frame(1, "Simple rules lag the holiday ramp, and last year's pattern overshoots it",
                 "Weekly units sold across 200 products: actual vs forecasts made one week earlier")
    ax = fig.add_axes([0.08, 0.13, 0.72, 0.66])
    h1 = fc[fc["h"] == 1].groupby(["model", "week"])[["forecast", "actual"]].sum().reset_index()
    act = h1[h1["model"] == "gbm"]
    styles = {"seasonal_naive": (GREY_LIGHT, 1.6, "--"), "ma4": (GREY, 1.8, "-"), "gbm": (ACCENT, 2.6, "-")}
    ends = []
    for m, (c, lw, ls) in styles.items():
        g = h1[h1["model"] == m]
        ax.plot(g["week"], g["forecast"] / 1000, color=c, lw=lw, ls=ls)
        ends.append((SHORT_NAMES[m] + " forecast", g["forecast"].iloc[-1] / 1000,
                     GREY if m == "seasonal_naive" else c, "bold" if m == "gbm" else "normal"))
    ax.plot(act["week"], act["actual"] / 1000, color=NAVY, lw=2.6)
    ends.append(("Actual", act["actual"].iloc[-1] / 1000, NAVY, "bold"))
    _label_line_ends(ax, ends, act["week"].iloc[-1] + np.timedelta64(3, "D"), min_gap=3.5)
    _hgrid(ax)
    ax.set_ylabel("Units per week (thousands)")
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d %b"))
    fig.savefig(path)
    plt.close(fig)


def accuracy_and_bias(by_model, path):
    fig = _frame(3, "LightGBM is only slightly more accurate, but far less biased",
                 "Forecast error and bias by method, all horizons (1-4 weeks ahead) combined")
    order = ["gbm", "ses", "ma4", "naive", "seasonal_naive"]
    d = by_model.set_index("model").loc[order[::-1]]
    names = [SHORT_NAMES[m] for m in d.index]
    colors = [ACCENT if m == "gbm" else GREY for m in d.index]

    ax1 = fig.add_axes([0.22, 0.10, 0.33, 0.58])
    ax1.barh(names, d["wape"] * 100, color=colors, height=0.6)
    for i, v in enumerate(d["wape"] * 100):
        ax1.text(v + 1.5, i, f"{v:.1f}%", va="center", fontsize=9,
                 fontweight="bold" if d.index[i] == "gbm" else "normal")
    ax1.set_title("Forecast error (WAPE)\nlower is better", fontsize=10, loc="left", color=NAVY)
    ax1.set_xlim(0, 115); ax1.set_xticks([]); ax1.spines["bottom"].set_visible(False)

    ax2 = fig.add_axes([0.62, 0.10, 0.33, 0.58])
    ax2.barh(range(len(d)), d["bias"] * 100, color=colors, height=0.6)
    ax2.axvline(0, color=GREY_DARK, lw=0.8)
    for i, v in enumerate(d["bias"] * 100):
        ax2.text(v + (1.5 if v >= 0 else -1.5), i, f"{v:+.1f}%", va="center", ha="left" if v >= 0 else "right",
                 fontsize=9, fontweight="bold" if d.index[i] == "gbm" else "normal")
    ax2.set_title("Bias\ncloser to zero is better; negative = under-forecast", fontsize=10, loc="left", color=NAVY)
    ax2.set_yticks([]); ax2.set_xlim(-30, 55); ax2.set_xticks([])
    for s in ("left", "bottom"):
        ax2.spines[s].set_visible(False)
    fig.savefig(path)
    plt.close(fig)


def accuracy_by_horizon(by_h, path):
    fig = _frame(4, "LightGBM's lead over simple methods widens the further ahead it forecasts",
                 "Forecast error (WAPE, %) by number of weeks ahead")
    ax = fig.add_axes([0.08, 0.13, 0.70, 0.66])
    ends = []
    for m in ["seasonal_naive", "naive", "ma4", "ses", "gbm"]:
        g = by_h[by_h["model"] == m].sort_values("h")
        c = LINE_COLORS[m]
        ax.plot(g["h"], g["wape"] * 100, color=c, lw=2.6 if m == "gbm" else 1.6, marker="o", ms=5 if m == "gbm" else 4)
        ends.append((SHORT_NAMES[m], g["wape"].iloc[-1] * 100, GREY if c == GREY_LIGHT else c,
                     "bold" if m == "gbm" else "normal"))
    _label_line_ends(ax, ends, 4.12, min_gap=2.6)
    _hgrid(ax)
    ax.set_xticks([1, 2, 3, 4]); ax.set_xticklabels(["1 week", "2 weeks", "3 weeks", "4 weeks"])
    ax.set_ylabel("WAPE (%)")
    ax.set_xlim(0.85, 4.1)
    fig.savefig(path)
    plt.close(fig)


FEATURE_LABELS = {
    "week_of_year": "Week of year", "ly_window": "Last year, same weeks", "ly_target": "Last year, same week",
    "ly_origin": "Last year, at forecast date", "mean4": "Average, last 4 weeks", "mean8": "Average, last 8 weeks",
    "mean26": "Average, last 26 weeks", "lag1": "Sales last week", "lag2": "Sales 2 weeks ago",
    "lag3": "Sales 3 weeks ago", "lag4": "Sales 4 weeks ago", "std13": "Volatility, last 13 weeks",
    "zero_share13": "Share of zero-sale weeks", "price_rel": "Price vs 26-week average",
    "price_change4": "Price change, last 4 weeks", "month": "Month", "h": "Weeks ahead",
}
SEASONAL = {"week_of_year", "ly_window", "ly_target", "ly_origin", "month"}


def feature_importance(imp, path):
    share = imp.assign(share=imp["importance"] / imp["importance"].sum() * 100)
    seasonal_share = share[share["feature"].isin(SEASONAL)]["share"].sum()
    fig = _frame(5, f"Seasonality drives the forecast: seasonal signals explain {seasonal_share:.0f}% of the model",
                 "Share of LightGBM's total gain by input, top 10 inputs (%)")
    ax = fig.add_axes([0.28, 0.09, 0.62, 0.64])
    top = share.sort_values("share").tail(10)
    colors = [ACCENT if f in SEASONAL else GREY for f in top["feature"]]
    ax.barh(top["feature"].map(FEATURE_LABELS), top["share"], color=colors, height=0.65)
    for i, v in enumerate(top["share"]):
        ax.text(v + 0.4, i, f"{v:.0f}%", va="center", fontsize=9)
    ax.set_xticks([]); ax.spines["bottom"].set_visible(False)
    fig.text(0.28, 0.77, "■ Seasonal signal", color=ACCENT, fontsize=9, fontweight="bold")
    fig.text(0.43, 0.77, "■ Recent sales and price", color=GREY, fontsize=9, fontweight="bold")
    fig.savefig(path)
    plt.close(fig)
