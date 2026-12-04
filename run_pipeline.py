"""Run the full project: data -> backtests -> accuracy -> inventory simulation -> charts.

Usage:  python run_pipeline.py
Outputs land in outputs/ (CSV tables and PNG charts).
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import data, backtest, inventory, models
from src.backtest import MODEL_NAMES

OUT = Path(__file__).parent / "outputs"
CHARTS = OUT / "charts"
N_PRODUCTS = 200
TEST_WEEKS = 13      # 5 Sep - 4 Dec 2011, the run-up to Christmas
VALID_WEEKS = 13     # quarter before that, used to size safety stock
FEATURE_LABELS = {
    "week_of_year": "Week of year", "ly_window": "Last year, same weeks", "ly_target": "Last year, same week",
    "ly_origin": "Last year, at forecast date", "mean4": "Avg last 4 weeks", "mean8": "Avg last 8 weeks",
    "mean26": "Avg last 26 weeks", "lag1": "Sales last week", "lag2": "Sales 2 weeks ago",
    "lag3": "Sales 3 weeks ago", "lag4": "Sales 4 weeks ago", "std13": "Volatility, last 13 weeks",
    "zero_share13": "Share of zero-sale weeks", "price_rel": "Price vs 26-week avg",
    "price_change4": "Price change, last 4 weeks", "month": "Month", "h": "Weeks ahead",
}
COLORS = {"naive": "#9CA3AF", "ma4": "#6B7280", "seasonal_naive": "#D97706",
          "ses": "#2563EB", "gbm": "#059669"}


def main():
    OUT.mkdir(exist_ok=True)
    CHARTS.mkdir(parents=True, exist_ok=True)

    print("Loading and cleaning transactions...")
    tx = data.load_transactions()
    sales = data.clean_transactions(tx)
    weekly = data.weekly_demand(sales)
    weeks = pd.DatetimeIndex(sorted(weekly["week"].unique()))
    n_weeks = len(weeks)
    test_start = n_weeks - TEST_WEEKS
    valid_start = test_start - VALID_WEEKS

    products = data.select_products(weekly, cutoff=weeks[valid_start], n=N_PRODUCTS)
    w = weekly[weekly["StockCode"].isin(products)]
    Y = w.pivot(index="StockCode", columns="week", values="units").loc[products].to_numpy(float)
    P = (w.pivot(index="StockCode", columns="week", values="price").loc[products]
         .ffill(axis=1).bfill(axis=1).to_numpy(float))
    print(f"{len(tx):,} transaction lines -> {len(sales):,} clean sales lines; "
          f"{n_weeks} weeks x {len(products)} products")

    print("Validation backtest (to size safety stock)...")
    fc_valid, _ = backtest.run_window(Y, P, weeks, valid_start, test_start)
    print("Test backtest...")
    fc_test, gbm = backtest.run_window(Y, P, weeks, test_start, n_weeks)

    for fc in (fc_valid, fc_test):
        fc["StockCode"] = np.array(products)[fc["product"]]
        fc["week"] = weeks[fc["target_week"]]
        fc["model_name"] = fc["model"].map(MODEL_NAMES)

    # ---- accuracy ----
    by_model = backtest.score(fc_test, "model").sort_values("wape")
    by_model["model_name"] = by_model["model"].map(MODEL_NAMES)
    by_h = backtest.score(fc_test, ["model", "h"])
    by_h["model_name"] = by_h["model"].map(MODEL_NAMES)
    by_model.to_csv(OUT / "accuracy_by_model.csv", index=False)
    by_h.to_csv(OUT / "accuracy_by_horizon.csv", index=False)
    print(by_model.to_string(index=False))

    # ---- inventory ----
    sigma = inventory.two_week_sigma(fc_valid)
    sim = inventory.simulate(fc_test, sigma, service_level=0.95)
    avg_price = pd.Series(np.nanmean(P[:, :test_start], axis=1), index=range(len(products)))
    inv = inventory.summarise(sim, avg_price)
    inv["model_name"] = inv["model"].map(MODEL_NAMES)
    inv.to_csv(OUT / "inventory_results.csv", index=False)
    print(inv.to_string(index=False))

    # Sweep the service target to trace each method's stock-vs-fill-rate curve.
    curves = []
    for sl in [0.80, 0.85, 0.90, 0.95, 0.975, 0.99]:
        c = inventory.summarise(inventory.simulate(fc_test, sigma, service_level=sl), avg_price)
        curves.append(c.assign(service_target=sl))
    curves = pd.concat(curves, ignore_index=True)
    curves["model_name"] = curves["model"].map(MODEL_NAMES)
    curves.to_csv(OUT / "inventory_curves.csv", index=False)

    # ---- files for the dashboard ----
    fc_test.to_csv(OUT / "test_forecasts.csv.gz", index=False)
    hist = w[["StockCode", "description", "week", "units", "revenue"]]
    hist.to_csv(OUT / "weekly_history.csv.gz", index=False)
    imp = pd.DataFrame({"feature": models.FEATURES, "importance": gbm.booster_.feature_importance("gain")})
    imp.sort_values("importance", ascending=False).to_csv(OUT / "feature_importance.csv", index=False)

    make_charts(fc_test, by_model, by_h, curves, imp)
    print("Done. See outputs/")


def make_charts(fc, by_model, by_h, curves, imp):
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

    # 1. Accuracy by model
    fig, ax = plt.subplots(figsize=(8, 4))
    s = by_model.sort_values("wape", ascending=False)
    ax.barh(s["model_name"], s["wape"] * 100, color=[COLORS[m] for m in s["model"]])
    for y, v in enumerate(s["wape"] * 100):
        ax.text(v + 0.5, y, f"{v:.1f}%", va="center")
    ax.set_xlabel("Forecast error (WAPE, %) - lower is better")
    ax.set_title("LightGBM is the most accurate method, narrowly ahead of exponential smoothing", fontsize=11, loc="left")
    fig.tight_layout(); fig.savefig(CHARTS / "accuracy_by_model.png", dpi=150); plt.close(fig)

    # 2. Error by horizon
    fig, ax = plt.subplots(figsize=(8, 4))
    for mname, g in by_h.groupby("model"):
        ax.plot(g["h"], g["wape"] * 100, marker="o", color=COLORS[mname], label=g["model_name"].iat[0])
    ax.set_xticks([1, 2, 3, 4]); ax.set_xlabel("Weeks ahead"); ax.set_ylabel("WAPE (%)")
    ax.set_title("LightGBM's lead over simple methods widens the further ahead we forecast", fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout(); fig.savefig(CHARTS / "accuracy_by_horizon.png", dpi=150); plt.close(fig)

    # 3. Total demand vs 1-week-ahead forecasts
    h1 = fc[fc["h"] == 1].groupby(["model", "week"])[["forecast", "actual"]].sum().reset_index()
    fig, ax = plt.subplots(figsize=(9, 4))
    act = h1[h1["model"] == "gbm"]
    ax.plot(act["week"], act["actual"], color="black", lw=2.5, label="Actual units sold")
    for mname in ["ma4", "seasonal_naive", "gbm"]:
        g = h1[h1["model"] == mname]
        ax.plot(g["week"], g["forecast"], color=COLORS[mname], lw=1.8, ls="--", label=backtest.MODEL_NAMES[mname])
    ax.set_ylabel("Units per week (200 products)")
    ax.set_title("The moving average lags the holiday ramp; last year's pattern overshoots it", fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9); fig.autofmt_xdate()
    fig.tight_layout(); fig.savefig(CHARTS / "forecast_vs_actual.png", dpi=150); plt.close(fig)

    # 4. Inventory trade-off: one curve per method as the service target goes from 80% to 99%
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for mname, g in curves.groupby("model"):
        g = g.sort_values("service_target")
        ax.plot(g["avg_stock_value_gbp"] / 1000, g["fill_rate"] * 100, marker="o",
                color=COLORS[mname], label=g["model_name"].iat[0])
    ax.set_xlabel("Average stock held (GBP thousands)")
    ax.set_ylabel("Fill rate (% of demand met)")
    ax.set_title("At every fill rate, LightGBM forecasts need 16-22% less stock than a moving average", fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout(); fig.savefig(CHARTS / "inventory_tradeoff.png", dpi=150); plt.close(fig)

    # 5. Feature importance
    fig, ax = plt.subplots(figsize=(7, 5))
    top = imp.sort_values("importance").tail(10)
    ax.barh(top["feature"].map(FEATURE_LABELS).fillna(top["feature"]), top["importance"] / top["importance"].sum() * 100, color=COLORS["gbm"])
    ax.set_xlabel("Share of model gain (%)"); ax.set_title("Seasonality drives the forecast: week of year and last year's sales\nexplain ~46% of the model", fontsize=11, loc="left")
    fig.tight_layout(); fig.savefig(CHARTS / "feature_importance.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
