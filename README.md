# Retail demand forecasting and inventory planning

Weekly demand forecasts for the 200 best-selling products of a UK online gift retailer, tested on the run-up to Christmas 2011, and turned into reorder decisions to measure what better forecasts are worth in stock held.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-02569B?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)

## Results

Forecasts were tested over 13 weeks (5 Sep to 4 Dec 2011) as if made live each week, using only data available at the time.

| Method | Forecast error (WAPE) | Bias | Avg stock at 95% target | Fill rate achieved |
|---|---|---|---|---|
| **LightGBM (global model)** | **52.4%** | **-4.2%** | **£147k** | **90.2%** |
| Exponential smoothing | 52.9% | -11.1% | £163k | 89.5% |
| 4-week moving average | 55.3% | -11.1% | £170k | 89.5% |
| Last week (naive) | 66.6% | -7.2% | £312k | 93.5% |
| Same week last year | 91.3% | +41.9% | £314k | 96.8% |

**Main finding:** with the same reorder rule, the LightGBM forecasts reach the 4-week moving average's fill rate (89.5%) with about **19% less stock**, roughly £32k less held on average across these 200 products. Against exponential smoothing the saving is about 15%.

The gain comes more from bias than from raw accuracy. LightGBM's error is only slightly lower than exponential smoothing's, but the simple methods under-forecast by 11% as demand climbed into the holiday season, so they need more safety stock to cover the gap.

![Stock needed for each fill rate](outputs/charts/inventory_tradeoff.png)

![Forecast vs actual](outputs/charts/forecast_vs_actual.png)

<details>
<summary>More charts</summary>

![Accuracy by model](outputs/charts/accuracy_by_model.png)
![Accuracy by horizon](outputs/charts/accuracy_by_horizon.png)
![Feature importance](outputs/charts/feature_importance.png)

</details>

## The problem

An online retailer reorders stock every week and waits about a week for it to arrive. Order too little and customers buy elsewhere. Order too much and cash sits in the warehouse. The question: **how much does a better forecast reduce the stock needed to keep customers served?**

## Data

[Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) (UCI Machine Learning Repository, CC BY 4.0): 1,067,371 transaction lines from a UK online gift-ware seller, Dec 2009 to Dec 2011. Many customers are wholesalers, so demand is lumpy.

Cleaning (`src/data.py`):
- Removed cancelled orders together with the original order they cancel. This drops mistaken bulk orders such as one for 80,995 units cancelled the same day.
- Kept only real products (dropped postage, fees, manual adjustments, vouchers).
- Aggregated to units per product per week, filling weeks with no sales as zero, and dropped the final partial week.
- Picked the 200 top-revenue products that sold in at least 60% of weeks, using only data from before the validation period.

## Approach

**Forecasting methods** (`src/models.py`), each forecasting 1 to 4 weeks ahead:
1. Last week's sales
2. 4-week moving average
3. Same week last year
4. Simple exponential smoothing, with a smoothing weight fitted per product
5. LightGBM: one model trained across all 200 products on recent sales, last year's sales around the same week, week of year and price changes. Inputs are scaled by each product's recent average so slow and fast sellers can share patterns. Huber loss limits the pull of one-off wholesale orders.

**Backtest** (`src/backtest.py`): a rolling-origin test. Models are trained only on data before the test window, then forecast each week in turn.
- Validation window: Jun to Sep 2011. Used to choose LightGBM's loss function and to size safety stock.
- Test window: Sep to Dec 2011. Looked at once, at the end.

**Inventory simulation** (`src/inventory.py`):
- Each week, the rule orders up to *forecast for the next two weeks + safety stock*.
- Safety stock is *z × each method's two-week forecast error* from the validation window.
- Unmet demand is lost. The service target is swept from 80% to 99% to trace each method's stock-versus-fill-rate curve.

## Limitations

- Every method falls short of the 95% service target. Demand in the test quarter was more volatile than in the summer validation quarter, so safety stock sized on summer errors was too small. A production version would size safety stock on recent errors or by season.
- Only two years of history means a single holiday season to learn from. The model learns the 2010 peak through week of year and last year's sales.
- No outside data such as promotions, marketing spend or prices of competing products.
- Lead time is fixed at one week, and supplier constraints (minimum order sizes, case packs) are ignored.

## Run it

```bash
pip install -r requirements.txt
python run_pipeline.py          # downloads the data, runs everything, writes outputs/ (under a minute)
streamlit run app/dashboard.py  # interactive dashboard
```

The dashboard has three tabs. Product view shows forecasts against actuals for any of the 200 products. Accuracy compares methods by forecast horizon. Inventory shows the stock-versus-fill-rate curves.

![Dashboard](outputs/charts/dashboard_product.png)

## Project structure

```
├── run_pipeline.py        # runs everything end to end
├── src/
│   ├── data.py            # download, clean, weekly aggregation, product selection
│   ├── models.py          # baselines, exponential smoothing, LightGBM features and model
│   ├── backtest.py        # rolling-origin backtest and error metrics
│   └── inventory.py       # reorder policy simulation
├── app/dashboard.py       # Streamlit dashboard
└── outputs/               # result tables, forecasts and charts
```

## Author

Dev Kandala · [GitHub](https://github.com/devk-stack) · devnathkandala10@gmail.com
