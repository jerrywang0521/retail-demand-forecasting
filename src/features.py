"""Feature engineering for 28-day-ahead daily demand forecasts.

Two versions, kept side by side because the comparison is part of the project's story:

v1 - lag features (`build_features`)
    Every sales feature is a fixed lag of 28+ days. Safe from leakage, but stale: even
    for the first forecast day the newest sale it sees is 28 days old.

v2 - forecast-origin features (`make_origin_rows`)
    Stand on a forecast date (the "origin"), compute everything from sales up to that
    date, then create one row for each of the next 28 days. This mirrors how the
    forecast is actually made: recent level + each product's weekly shape + the target
    day's calendar and planned price.

Leakage rule (both versions): no feature may use a sale after the forecast origin.
Calendar (weekday, events, SNAP) and planned prices are known in advance, so they are safe.
"""
import numpy as np
import pandas as pd

HORIZON = 28

# ---------------------------------------------------------------- v1: lag features
MIN_LAG = 28                     # = forecast horizon
LAGS = (28, 35, 42, 49)          # all multiples of 7 -> each lag is the SAME weekday
WINDOWS = (7, 28, 91)            # rolling-average lengths (days)

LAG_FEATURES = [f"lag_{l}" for l in LAGS] + ["same_weekday_avg"] + \
               [f"rmean_{w}" for w in WINDOWS] + ["zero_share_91"]
CALENDAR_FEATURES = ["wday", "month", "day_of_month", "snap_CA",
                     "is_event", "event_tomorrow", "is_christmas"]
PRICE_FEATURES = ["sell_price", "price_rel", "price_change_4w"]
CATEGORY_FEATURES = ["dept_code", "event_type_code"]
FEATURES = LAG_FEATURES + CALENDAR_FEATURES + PRICE_FEATURES + CATEGORY_FEATURES


def add_lag_features(df):
    """Past sales of the same product: lags, rolling means, share of zero days."""
    df = df.sort_values(["item_id", "date"]).copy()
    units = df.groupby("item_id", observed=True)["units"]

    for lag in LAGS:
        df[f"lag_{lag}"] = units.shift(lag)
    df["same_weekday_avg"] = df[[f"lag_{l}" for l in LAGS]].mean(axis=1)

    past = units.shift(MIN_LAG)                       # sales 28+ days ago
    past_by_item = past.groupby(df["item_id"], observed=True)
    for w in WINDOWS:
        df[f"rmean_{w}"] = past_by_item.transform(lambda s: s.rolling(w, min_periods=1).mean())

    was_zero = past.eq(0).astype(float).where(past.notna())
    df["zero_share_91"] = was_zero.groupby(df["item_id"], observed=True).transform(
        lambda s: s.rolling(91, min_periods=1).mean())
    return df


def add_calendar_features(df):
    """Things known in advance from the calendar."""
    df = df.copy()
    df["day_of_month"] = df["date"].dt.day
    df["is_event"] = df["event_name_1"].notna().astype(int)
    event_dates = set(df.loc[df["is_event"] == 1, "date"])
    df["event_tomorrow"] = (df["date"] + pd.Timedelta(days=1)).isin(event_dates).astype(int)
    df["is_christmas"] = ((df["date"].dt.month == 12) & (df["date"].dt.day == 25)).astype(int)
    df["event_type_code"] = df["event_type_1"].cat.codes        # -1 = no event
    df["dept_code"] = df["dept_id"].cat.codes
    return df


def add_price_features(df, cutoff):
    """Price level and recent price changes (prices are planned, so known in advance)."""
    df = df.sort_values(["item_id", "date"]).copy()
    typical = df[df["date"] <= cutoff].groupby("item_id", observed=True)["sell_price"].median()
    df["price_rel"] = df["sell_price"] / df["item_id"].map(typical).astype(float)
    price_4w_ago = df.groupby("item_id", observed=True)["sell_price"].shift(28)
    df["price_change_4w"] = (df["sell_price"] / price_4w_ago - 1).fillna(0)
    return df


def build_features(df, cutoff):
    """v1: all lag-based features in one call. `cutoff` = last day of training data."""
    out = add_lag_features(df)
    out = add_calendar_features(out)
    out = add_price_features(out, cutoff)
    return out


# ------------------------------------------------------- v2: forecast-origin features
ORIGIN_FEATURES = [
    "level_7", "level_28", "level_91", "level_364", "zero_share_91", "days_on_shelf",
    "wday_avg_364", "wday_ratio_364", "same_wday_last4", "last_week_same_wday",
    "store_wday_ratio", "horizon",
    "dow", "month", "day_of_month", "snap_CA", "is_event", "event_tomorrow", "is_christmas",
    "event_type_code", "dept_code",
    "sell_price", "price_rel", "price_vs_origin",
]
ORIGIN_CATEGORICAL = ["dow", "dept_code", "event_type_code"]


class SalesMatrix:
    """The long table reshaped into NumPy arrays: one row per product, one column per day.
    Days before a product's launch are NaN, so every calculation can skip them."""

    def __init__(self, df):
        cal_df = add_calendar_features(df)
        self.units = df.pivot(index="item_id", columns="date", values="units")
        self.items = self.units.index.to_numpy()
        self.dates = self.units.columns
        self.U = self.units.to_numpy(dtype=float, copy=True)     # own copy, so it can be edited safely
        self.P = df.pivot(index="item_id", columns="date", values="sell_price").to_numpy(dtype=float)
        cal = cal_df.drop_duplicates("date").set_index("date").reindex(self.dates)
        self.cal = cal[["month", "day_of_month", "snap_CA", "is_event", "event_tomorrow",
                        "is_christmas", "event_type_code"]]
        self.dow = self.dates.day_of_week.to_numpy()                       # 0 = Monday
        self.dept = cal_df.drop_duplicates("item_id").set_index("item_id").reindex(self.items)["dept_code"].to_numpy()

    def index_of(self, date):
        return self.dates.get_loc(pd.Timestamp(date))


def _nanmean(a, axis=1):
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            return np.nanmean(a, axis=axis)


def make_origin_rows(m, origin_idx, horizon=HORIZON, min_history=28):
    """Stand on day `origin_idx`, use only sales up to and including it, and build one row
    per product for each of the next `horizon` days (with the actual units as the target)."""
    hist = m.U[:, : origin_idx + 1]                  # <- the only sales data used
    dow_hist = m.dow[: origin_idx + 1]

    levels = {w: _nanmean(hist[:, -w:]) for w in (7, 28, 91, 364)}
    recent91 = hist[:, -91:]
    zero_share_91 = _nanmean(np.where(np.isnan(recent91), np.nan, (recent91 == 0).astype(float)))
    days_on_shelf = np.sum(~np.isnan(hist), axis=1)

    last364, dow364 = hist[:, -364:], dow_hist[-364:]
    wday_avg = np.column_stack([_nanmean(last364[:, dow364 == k]) for k in range(7)])
    last28, dow28 = hist[:, -28:], dow_hist[-28:]
    same_wday4 = np.column_stack([_nanmean(last28[:, dow28 == k]) for k in range(7)])
    last7, dow7 = hist[:, -7:], dow_hist[-7:]
    last_week = np.column_stack([last7[:, dow7 == k][:, 0] for k in range(7)])

    store_daily = np.nansum(last364, axis=0)
    store_wday = np.array([store_daily[dow364 == k].mean() for k in range(7)])
    store_wday_ratio = store_wday / store_wday.mean()

    price_hist = m.P[:, max(0, origin_idx - 363): origin_idx + 1]
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            typical_price = np.nanmedian(price_hist, axis=1)
    price_at_origin = m.P[:, origin_idx]

    # Each product's weekday shape: its average on that weekday / its overall average (1.0 if it sold nothing)
    level364 = levels[364][:, None]
    wday_ratio = np.divide(wday_avg, level364, out=np.ones_like(wday_avg), where=level364 > 0)

    blocks = []
    for h in range(1, horizon + 1):
        d = origin_idx + h
        if d >= m.U.shape[1]:
            break
        k = m.dow[d]
        cal = m.cal.iloc[d]
        block = pd.DataFrame({
            "item_id": m.items,
            "date": m.dates[d],
            "units": m.U[:, d],
            "level_7": levels[7], "level_28": levels[28], "level_91": levels[91], "level_364": levels[364],
            "zero_share_91": zero_share_91, "days_on_shelf": days_on_shelf,
            "wday_avg_364": wday_avg[:, k],
            "wday_ratio_364": wday_ratio[:, k],
            "same_wday_last4": same_wday4[:, k],
            "last_week_same_wday": last_week[:, k],
            "store_wday_ratio": store_wday_ratio[k],
            "horizon": h,
            "dow": k,
            "month": cal["month"], "day_of_month": cal["day_of_month"], "snap_CA": cal["snap_CA"],
            "is_event": cal["is_event"], "event_tomorrow": cal["event_tomorrow"],
            "is_christmas": cal["is_christmas"], "event_type_code": cal["event_type_code"],
            "dept_code": m.dept,
            "sell_price": m.P[:, d],
            "price_rel": m.P[:, d] / typical_price,
            "price_vs_origin": m.P[:, d] / price_at_origin - 1,
        })
        keep = (~np.isnan(m.U[:, d])) & (days_on_shelf >= min_history)
        blocks.append(block[keep])
    out = pd.concat(blocks, ignore_index=True)
    out["price_vs_origin"] = out["price_vs_origin"].fillna(0.0)
    return out


def demand_scale(frame):
    """Each row's typical recent daily sales (as of the origin), plus 0.5 so it's never zero.
    Models predict units / scale, which puts a 2-a-day product and a 50-a-day product on the
    same footing; multiply the prediction by the scale to get units back."""
    return (frame["level_7"] + frame["level_28"] + frame["level_91"]) / 3 + 0.5


def make_training_rows(m, last_origin_idx, n_origins, step=14):
    """Many past forecast origins stacked together, each with its own 28-day targets.
    Every target day is on or before the final cutoff, so the test window is never touched."""
    origins = [last_origin_idx - i * step for i in range(n_origins)]
    return pd.concat([make_origin_rows(m, o).assign(origin=m.dates[o]) for o in origins], ignore_index=True)
