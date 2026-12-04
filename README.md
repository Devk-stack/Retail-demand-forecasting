# Better demand forecasts could cut inventory by ~19% without hurting customer service

**Weekly demand forecasting and inventory planning** · 200 best-selling products of a UK online gift retailer · tested on the run-up to Christmas 2011

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-02569B?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)

[![View live dashboard](https://img.shields.io/badge/View%20live%20dashboard-2251FF?style=for-the-badge&logo=streamlit&logoColor=white)](https://retail-demand-forecasting-x8vcy875ekpzzkqop9mptp.streamlit.app)

---

## Executive summary

**Replacing the retailer's simple forecasting rules with a machine-learning forecast would let it hold about 19% less stock (£32k across these 200 products) at the same fill rate.**

1. **Simple forecasts under-forecast the holiday ramp by 11%.** Methods that extrapolate recent sales, like the moving average, always lag a rising season, so the business has to hold extra safety stock to cover the gap.
2. **The saving comes from removing that bias, not from better accuracy.** The machine-learning model is only slightly more accurate (52.4% vs 52.9% error), but it is far less biased (-4% vs -11%). At every service level tested, it needs 16-22% less stock than a 4-week moving average.
3. **No method hit the 95% service target, because safety stock was sized on calmer summer demand.** Any rollout has to size safety stock by season.

**Recommendation:** pilot the model on the top 200 products for the next peak season, size safety stock on recent forecast errors, and track forecast bias weekly next to accuracy.

---

## 1. The question

**Situation.** The retailer reorders every week and waits about a week for delivery.

**Complication.** Demand climbs steeply before Christmas. Order too little and customers buy elsewhere. Order too much and cash sits in the warehouse.

**Question.** How much inventory could a better forecast free up while keeping the same share of customer demand met?

## 2. What we found

### 2.1 Simple forecasting rules under-forecast the holiday ramp by 11%, and last year's pattern overshoots it by 42%

![Forecast vs actual](outputs/charts/forecast_vs_actual.png)

| Method | Forecast error (WAPE) | Bias |
|---|---|---|
| **LightGBM (machine learning)** | **52.4%** | **-4.2%** |
| Exponential smoothing | 52.9% | -11.1% |
| 4-week moving average | 55.3% | -11.1% |
| Last week's sales | 66.6% | -7.2% |
| Same week last year | 91.3% | +41.9% |

- Weekly sales of individual products are lumpy here because many customers are wholesalers. Roughly 50% error is normal at this level of detail.
- Methods based on recent sales trail a rising season. Copying last year assumes the 2010 peak repeats, and it didn't.
- The machine-learning model combines both: recent trend, plus the seasonal lift seen last year. Seasonal signals (week of year and last year's sales) explain about 56% of the model (Exhibit 5).

### 2.2 Removing that bias lets the business hold 16-22% less stock for the same service

![Stock needed for each fill rate](outputs/charts/inventory_tradeoff.png)

- Every forecast drives the same weekly reorder rule: order up to two weeks of forecast demand plus safety stock.
- Each line shows one method as the service target moves from 80% to 99%. Further left means the same service with less stock.

| Fill rate matched to | Stock with simple method | Stock with LightGBM | Saving |
|---|---|---|---|
| 4-week moving average (89.5%) | £170k | £138k | **19% (£32k)** |
| Exponential smoothing (89.5%) | £163k | £139k | **15% (£24k)** |

The saving holds at every service level tested: 16-22% against the moving average and 11-21% against exponential smoothing.

### 2.3 No method hit the 95% service target, because safety stock was sized on summer demand

- The reorder rule aimed for 95% of demand met. The best method reached 90.2%.
- Safety stock was set from forecast errors in Jun-Sep, and errors were larger in the holiday quarter.
- This is a policy problem, not a forecasting one, and it affects every method equally.

## 3. Recommendations

1. **Pilot the machine-learning forecast on the top 200 products for one peak season,** alongside the current method, and compare stock held and lost sales each week.
2. **Size safety stock on recent errors and by season,** for example a rolling 8-week error window or a separate holiday-season buffer, so the service target is actually met.
3. **Track forecast bias as a weekly KPI next to accuracy.** In this analysis, bias drove the inventory cost more than accuracy did.
4. **Feed in planned promotions and price changes.** The model doesn't see them today, and they would sharpen forecasts around peaks.

---

## Appendix

<details>
<summary><b>A. Data and cleaning</b></summary>

- **Source:** [Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii), UCI Machine Learning Repository, CC BY 4.0. It has 1,067,371 transaction lines from a UK online gift-ware seller, Dec 2009 to Dec 2011.
- **Cancellations:** removed together with the original order they cancel. This drops mistaken bulk orders, such as one for 80,995 units cancelled the same day.
- **Products only:** dropped postage, fees, manual adjustments and vouchers.
- **Weekly series:** aggregated to units per product per week, filled weeks with no sales as zero, and dropped the final partial week.
- **Product selection:** the 200 top-revenue products that sold in at least 60% of weeks, chosen using only data from before the validation period.

</details>

<details>
<summary><b>B. Forecasting methods and backtest</b></summary>

Five methods each forecast 1 to 4 weeks ahead (`src/models.py`):
1. Last week's sales
2. 4-week moving average
3. Same week last year
4. Simple exponential smoothing, with a smoothing weight fitted per product
5. LightGBM, one model across all 200 products:
   - Inputs: recent sales, last year's sales around the same week, week of year and price changes.
   - Inputs are scaled by each product's recent average, so slow and fast sellers share patterns.
   - Huber loss limits the pull of one-off wholesale orders.

The backtest is rolling-origin (`src/backtest.py`). Models train only on data before the window, then forecast each week as if live.
- **Validation window:** Jun to Sep 2011, used to choose the loss function and size safety stock.
- **Test window:** 5 Sep to 4 Dec 2011, looked at once, at the end.

![Accuracy by model](outputs/charts/accuracy_by_model.png)
![Accuracy by horizon](outputs/charts/accuracy_by_horizon.png)
![Feature importance](outputs/charts/feature_importance.png)

</details>

<details>
<summary><b>C. Inventory simulation</b></summary>

The simulation is in `src/inventory.py`.
- **Weekly order:** order up to forecast demand for the next two weeks (one week of lead time plus one week until the next order), plus safety stock.
- **Safety stock:** z × each method's two-week forecast error in the validation window.
- **Lost sales:** unmet demand is lost, not backordered.
- **Valuation:** stock is valued at each product's average selling price.
- **Service levels:** the target is swept from 80% to 99% to trace each method's curve.

</details>

<details>
<summary><b>D. Limitations</b></summary>

- **One holiday season:** two years of history gives a single peak to learn from.
- **No outside data:** promotions, marketing spend and competing prices aren't included.
- **Simplified supply side:** lead time is fixed at one week, and minimum order sizes and case packs are ignored.
- **Valuation:** stock is valued at selling price, not cost, so the £ figures overstate the cash tied up. The percentages are unaffected.

</details>

<details>
<summary><b>E. Run it yourself</b></summary>

The dashboard is also live at https://retail-demand-forecasting-x8vcy875ekpzzkqop9mptp.streamlit.app

```bash
pip install -r requirements.txt
python run_pipeline.py          # downloads the data, runs everything, writes outputs/ (under a minute)
streamlit run app/dashboard.py  # interactive dashboard
```

```
├── run_pipeline.py        # runs everything end to end
├── src/
│   ├── data.py            # download, clean, weekly aggregation, product selection
│   ├── models.py          # baselines, exponential smoothing, LightGBM
│   ├── backtest.py        # rolling-origin backtest and error metrics
│   └── inventory.py       # reorder policy simulation
├── app/dashboard.py       # Streamlit dashboard
└── outputs/               # result tables, forecasts and charts
```

![Dashboard](outputs/charts/dashboard_product.png)

</details>

---

**Dev Kandala** · [GitHub](https://github.com/devk-stack) · devnathkandala10@gmail.com
