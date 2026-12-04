"""Load the Online Retail II transactions and turn them into weekly demand per product."""

from pathlib import Path
import urllib.request

import pandas as pd
import pyreadr

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
RAW_FILE = DATA_DIR / "onlineretail2.rda"
# Same data as UCI's Online Retail II (CC BY 4.0), packaged as an R data file on GitHub.
RAW_URL = "https://raw.githubusercontent.com/allanvc/onlineretail2/master/data/onlineretail2.rda"


def download_raw(force: bool = False) -> Path:
    """Download the raw transactions file if it isn't already in data/."""
    DATA_DIR.mkdir(exist_ok=True)
    if force or not RAW_FILE.exists():
        print(f"Downloading {RAW_URL}")
        urllib.request.urlretrieve(RAW_URL, RAW_FILE)
    return RAW_FILE


def load_transactions() -> pd.DataFrame:
    path = download_raw()
    df = list(pyreadr.read_r(str(path)).values())[0]
    df["Invoice"] = df["Invoice"].astype(str)
    df["StockCode"] = df["StockCode"].astype(str).str.upper()
    return df


def clean_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """Keep real product sales and remove orders that were later cancelled.

    - Cancellations have invoices starting with "C". When a cancellation matches an
      earlier order line (same customer, product and quantity), both are dropped.
      This removes a handful of huge mistaken orders, such as the 80,995-unit order
      cancelled the same day.
    - Postage, fees, manual adjustments and gift vouchers are not products, so only
      stock codes that start with five digits are kept.
    """
    is_cancel = df["Invoice"].str.startswith("C")
    cancels = df[is_cancel].copy()
    cancels["Quantity"] = -cancels["Quantity"]
    key = ["CustomerID", "StockCode", "Quantity"]
    cancelled_keys = cancels.dropna(subset=["CustomerID"])[key].drop_duplicates()

    sales = df[~is_cancel & (df["Quantity"] > 0) & (df["Price"] > 0)].copy()
    sales = sales[sales["StockCode"].str.match(r"^\d{5}")]

    merged = sales.merge(cancelled_keys.assign(_cancelled=True), on=key, how="left")
    sales = merged[merged["_cancelled"].isna()].drop(columns="_cancelled")
    sales["Revenue"] = sales["Quantity"] * sales["Price"]
    return sales


def weekly_demand(sales: pd.DataFrame) -> pd.DataFrame:
    """Units sold per product per week (weeks start Monday), with zero-sale weeks filled in.

    The last week in the data is partial (the file ends on Friday 9 Dec 2011), so it is dropped.
    """
    sales = sales.copy()
    sales["week"] = sales["InvoiceDate"].dt.to_period("W-SUN").dt.start_time
    last_week = sales["week"].max()
    sales = sales[sales["week"] < last_week]

    agg = (
        sales.groupby(["StockCode", "week"])
        .agg(units=("Quantity", "sum"), revenue=("Revenue", "sum"))
        .reset_index()
    )
    weeks = pd.date_range(agg["week"].min(), agg["week"].max(), freq="W-MON")
    full = pd.MultiIndex.from_product([agg["StockCode"].unique(), weeks], names=["StockCode", "week"])
    agg = agg.set_index(["StockCode", "week"]).reindex(full, fill_value=0).reset_index()
    agg["price"] = (agg["revenue"] / agg["units"]).where(agg["units"] > 0)

    names = sales.groupby("StockCode")["Description"].agg(lambda s: s.mode().iat[0] if len(s.mode()) else "")
    agg["description"] = agg["StockCode"].map(names)
    return agg


def select_products(weekly: pd.DataFrame, cutoff: pd.Timestamp, n: int = 200, min_active_share: float = 0.6) -> list:
    """Pick the top-n products by revenue that sold in most weeks, using only data before `cutoff`."""
    hist = weekly[weekly["week"] < cutoff]
    stats = hist.groupby("StockCode").agg(
        revenue=("revenue", "sum"),
        active_share=("units", lambda u: (u > 0).mean()),
    )
    eligible = stats[stats["active_share"] >= min_active_share]
    return eligible.sort_values("revenue", ascending=False).head(n).index.tolist()
