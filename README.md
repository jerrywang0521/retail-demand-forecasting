# Retail Demand Forecasting & Inventory Optimization

**Business question:** how many units of each product should a store keep on hand so it rarely runs out, without wasting money on excess stock?

I forecast 28 days of daily sales for 1,437 food products at one Walmart store, then used those forecasts to set reorder points and simulated the store's shelves to compare stocking policies.

## Results at a glance
- **Forecasting:** a gradient boosting model cut forecast error (MAE) **18.6%** vs a seasonal-naive baseline and **5.7%** vs a 28-day moving average, with the biggest gains on fast sellers (−11%).
- **Inventory:** reordering from the forecast at a 95% service level kept the **same stockout rate as a rule of thumb with 18% less stock and 12% lower cost** (1,000 Monte Carlo runs × 18 products).
- **Reality check:** replayed on what customers actually bought in the test month, the best forecast policy had **4× fewer stockout days and 24% lower cost** than the rule of thumb.

![Cost vs service level](figures/10_cost_vs_service.png)

## Data
[M5 Forecasting – Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) (Kaggle): daily unit sales for ~3,000 Walmart products across 10 stores, 2011–2016, plus weekly prices and an events calendar. Scope: store `CA_1`, category `FOODS` → 2.26M product-day rows after cleaning.

The data is not committed. To run this project, download it from Kaggle and unzip it into `data/raw/`.

## 1. Cleaning ([notebook](notebooks/01_cleaning.ipynb))
Reshaped wide daily sales to one row per product per day, merged in the calendar and prices, dropped rows from before each product launched, and fixed data types (memory 542 → 122 MB). Row counts were checked after every step.

## 2. Exploratory analysis ([notebook](notebooks/02_eda.ipynb))
| Finding | Number |
|---|---|
| Weekend effect | Sundays sell **+56%** vs Wednesdays |
| SNAP (food stamp) days | **+12%** sales (+23% for FOODS_2) |
| Holidays | Day before Thanksgiving **+42%**, Thanksgiving itself −22%; store closed on Christmas |
| Concentration | Top 20% of products = **60%** of revenue |
| Intermittent demand | The median product sells **zero on 51%** of days |

![Sales by weekday](figures/02_weekday.png)

## 3. Forecasting ([notebook](notebooks/03_forecasting.ipynb))
Time-based split: the last 28 days are the test set. Every feature is computed only from data available on the day the forecast is made (checked with a scramble test).

| Model | MAE | RMSE | Bias |
|---|---|---|---|
| Naive (yesterday) | 2.039 | 3.662 | +0.563 |
| Seasonal naive (same day last week) | 1.763 | 3.256 | −0.163 |
| 28-day moving average | 1.522 | 2.886 | −0.153 |
| Weekday-adjusted moving average | 1.462 | 2.723 | −0.153 |
| Linear regression | 1.461 | 2.680 | −0.194 |
| **Gradient boosting, scale-free target (final)** | **1.434** | **2.636** | **−0.148** |

The final model is scikit-learn's `HistGradientBoostingRegressor` with Poisson loss, predicting sales relative to each product's usual level so that one model fits both big and small sellers. Most important features: same-weekday average over the past year, recent share of zero-sale days, and 7- and 28-day sales levels.

![Forecasts vs actuals](figures/08_forecasts.png)

## 4. Inventory simulation ([notebook](notebooks/04_inventory.ipynb))
- **Forecast error (σ)** per product comes from a backtest on three earlier 28-day windows the model never saw.
- **Safety stock** = z × σ × √(lead time), with a 3-day lead time. The √L rule held within 4% on real errors.
- **Simulator** ([`src/inventory.py`](src/inventory.py)): day by day, deliveries arrive, customers buy, unmet demand is lost, and orders are placed when stock plus stock on order falls to the reorder point. It runs 1,000 demand scenarios at once with NumPy, drawing demand from real past forecast errors (bootstrap).

| Policy | Fill rate | Days with a stockout | Avg units on shelf | Cost vs rule |
|---|---|---|---|---|
| Rule of thumb (reorder at 7 days of avg sales) | 98.8% | 0.5% | 520 | — |
| Forecast, 90% service | 99.0% | 0.9% | 409 | −9% |
| **Forecast, 95% service** | **99.4%** | **0.5%** | **429** | **−12%** |
| Forecast, 95% from real error percentiles | 99.6% | 0.4% | 441 | −12% |

Total cost is lowest at a 95% service target. Pushing to 99.9% needs ~18% more stock to cut stockout days from 0.56% to 0.18%.

**Assumptions and limitations:** holding cost 0.1% of price per unit per day, lost sale 25% of price; fixed 3-day lead time; one store and one 28-day test window; no shelf-space limits or expiry dates.

## Project structure
```
data/raw/         Kaggle CSVs (not committed)
data/processed/   cleaned tables and forecasts (not committed)
notebooks/        01_cleaning, 02_eda, 03_forecasting, 04_inventory
src/              features, model, metrics, inventory simulator, plotting
figures/          charts used in this README
```

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
Then run the notebooks in order (01 → 04).

**Tools:** Python, pandas, NumPy, scikit-learn, matplotlib, Jupyter.
