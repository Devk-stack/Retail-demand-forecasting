"""Interactive dashboard for the forecasting results.

Run from the project folder after `python run_pipeline.py`:
    streamlit run app/dashboard.py
"""

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

OUT = Path(__file__).resolve().parents[1] / "outputs"
# Same palette as the static exhibits: one accent for the recommended method, greys for the rest.
COLORS = {"gbm": "#2251FF", "ses": "#5B6770", "ma4": "#97A1AB", "naive": "#C9CFD5", "seasonal_naive": "#C9CFD5"}
NAVY = "#051C2C"
LAYOUT = dict(template="simple_white", font=dict(family="Arial, Helvetica, sans-serif", color=NAVY, size=13),
              margin=dict(t=20, l=10, r=10), legend=dict(orientation="h", y=-0.2),
              xaxis=dict(showline=True, linecolor="#C9CFD5", ticks=""),
              yaxis=dict(showgrid=True, gridcolor="#E6E9ED", showline=False, ticks=""))

st.set_page_config(page_title="Retail demand forecasting", layout="wide")


@st.cache_data
def load():
    return (
        pd.read_csv(OUT / "test_forecasts.csv.gz", parse_dates=["week"], dtype={"StockCode": str}),
        pd.read_csv(OUT / "weekly_history.csv.gz", parse_dates=["week"], dtype={"StockCode": str}),
        pd.read_csv(OUT / "accuracy_by_model.csv"),
        pd.read_csv(OUT / "accuracy_by_horizon.csv"),
        pd.read_csv(OUT / "inventory_curves.csv"),
    )


if not (OUT / "test_forecasts.csv.gz").exists():
    st.error("No results yet. Run `python run_pipeline.py` first.")
    st.stop()

fc, hist, acc, acc_h, curves = load()
names = acc.set_index("model")["model_name"].to_dict()

st.title("Better demand forecasts could cut inventory by ~19% without hurting service")
st.caption("Weekly demand forecasting and inventory planning · 200 best-selling products of a UK online "
           "gift retailer · forecasts tested on 5 Sep - 4 Dec 2011 using only data available at the time")

st.info(
    "**Key takeaways**\n\n"
    "1. Simple forecasting rules under-forecast the holiday ramp by 11%, so the business holds extra safety stock.\n"
    "2. The machine-learning forecast removes most of that bias (-4%), so it needs 16-22% less stock at every fill rate.\n"
    "3. No method hit the 95% service target, because safety stock was sized on calmer summer demand. "
    "It should be sized by season."
)

# ---- headline numbers ----
best = acc.sort_values("wape").iloc[0]
ma = acc.set_index("model").loc["ma4"]
c95 = curves[curves["service_target"] == 0.95].set_index("model")
k1, k2, k3 = st.columns(3)
k1.metric("Best forecast error (WAPE)", f"{best['wape']:.1%}", f"{(best['wape'] - ma['wape']) * 100:+.1f} pts vs 4-week average",
          delta_color="inverse")
k2.metric("Forecast bias, LightGBM", f"{acc.set_index('model').loc['gbm', 'bias']:+.1%}",
          f"4-week average: {ma['bias']:+.1%}", delta_color="off")
k3.metric("Avg stock at 95% target, LightGBM", f"£{c95.loc['gbm', 'avg_stock_value_gbp'] / 1000:,.0f}k",
          f"{(c95.loc['gbm', 'avg_stock_value_gbp'] - c95.loc['ma4', 'avg_stock_value_gbp']) / 1000:+,.0f}k GBP vs 4-week average",
          delta_color="inverse")

tab3, tab2, tab1 = st.tabs(["Inventory impact", "Forecast accuracy", "Product drill-down"])

with tab1:
    st.subheader("Check any product: forecasts vs actual sales")
    labels = (hist.drop_duplicates("StockCode").set_index("StockCode")["description"].fillna("")
              .reindex(fc["StockCode"].unique()))
    options = [f"{code} - {desc.title()}" for code, desc in labels.items()]
    choice = st.selectbox("Product", options)
    code = choice.split(" - ")[0]
    c1, c2 = st.columns([1, 3])
    horizon = c1.radio("Weeks ahead", [1, 2, 3, 4], horizontal=True)
    picked = c2.multiselect("Methods", list(names), default=["gbm", "ma4"], format_func=names.get)

    h = hist[(hist["StockCode"] == code) & (hist["week"] >= fc["week"].min() - pd.Timedelta(weeks=39))]
    fig = go.Figure(go.Scatter(x=h["week"], y=h["units"], name="Actual units", line=dict(color=NAVY, width=2.5)))
    f = fc[(fc["StockCode"] == code) & (fc["h"] == horizon)]
    for m in picked:
        g = f[f["model"] == m]
        fig.add_scatter(x=g["week"], y=g["forecast"], name=names[m],
                        line=dict(color=COLORS[m], width=3 if m == "gbm" else 2, dash="solid" if m == "gbm" else "dot"))
    fig.update_layout(**LAYOUT, height=420, yaxis_title="Units per week")
    st.plotly_chart(fig, use_container_width=True)

    rows = []
    for m in picked:
        g = f[f["model"] == m]
        rows.append({"Method": names[m],
                     "WAPE": (g["forecast"] - g["actual"]).abs().sum() / max(g["actual"].sum(), 1),
                     "Bias": (g["forecast"] - g["actual"]).sum() / max(g["actual"].sum(), 1)})
    if rows:
        st.dataframe(pd.DataFrame(rows).style.format({"WAPE": "{:.1%}", "Bias": "{:+.1%}"}), hide_index=True)

with tab2:
    st.subheader("LightGBM is the most accurate method and the least biased")
    t = acc[["model_name", "wape", "bias"]].rename(columns={"model_name": "Method", "wape": "WAPE", "bias": "Bias"})
    st.dataframe(t.style.format({"WAPE": "{:.1%}", "Bias": "{:+.1%}"}), hide_index=True)
    fig = go.Figure()
    for m, g in acc_h.groupby("model"):
        fig.add_scatter(x=g["h"], y=g["wape"] * 100, name=names[m], mode="lines+markers",
                        line=dict(color=COLORS[m], width=3 if m == "gbm" else 2,
                                  dash="dash" if m == "seasonal_naive" else "solid"))
    fig.update_layout(**LAYOUT, height=380, xaxis_title="Weeks ahead", yaxis_title="WAPE (%)")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("WAPE = total absolute error / total units sold. Bias above zero means over-forecasting.")

with tab3:
    st.subheader("At every fill rate, LightGBM forecasts need 16-22% less stock than a moving average")
    st.write("Each method's forecasts drive the same weekly reorder rule. Moving along a line raises "
             "the service target from 80% to 99%. Lines further left reach the same fill rate with less stock.")
    fig = go.Figure()
    for m, g in curves.groupby("model"):
        g = g.sort_values("service_target")
        fig.add_scatter(x=g["avg_stock_value_gbp"] / 1000, y=g["fill_rate"] * 100, name=names[m],
                        mode="lines+markers", line=dict(color=COLORS[m], width=3 if m == "gbm" else 2,
                                                        dash="dash" if m == "seasonal_naive" else "solid"),
                        text=[f"target {s:.1%}" for s in g["service_target"]])
    fig.update_layout(**LAYOUT, height=420, xaxis_title="Average stock held (£ thousands)", yaxis_title="Fill rate (%)")
    st.plotly_chart(fig, use_container_width=True)
