# Retail Demand Forecasting & Inventory Optimization

**Business question:** how many units of each product should a store keep on hand so it rarely runs out, without wasting money on excess stock?

This project forecasts daily product demand for a Walmart store and uses those forecasts to compare stocking policies by stockout rate and holding cost.

## Data
[M5 Forecasting – Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) (Kaggle): daily unit sales for ~3,000 Walmart products across 10 stores (CA, TX, WI), 2011–2016, plus weekly prices and an events calendar. Scope: store `CA_1`, category `FOODS`.

The data is not committed. To run this project, download it from Kaggle and unzip into `data/raw/`.

## Project structure
```
data/raw/         Kaggle CSVs (not committed)
data/processed/   cleaned tables (not committed)
notebooks/        01_cleaning, 02_eda, 03_forecasting, 04_inventory
src/              reusable functions
figures/          charts used in this README
```

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Status
- [x] Phase 0 – Setup
- [x] Phase 1 – Cleaning (one long-format table)
- [x] Phase 2 – Exploratory analysis
- [ ] Phase 3 – Forecasting vs baselines
- [ ] Phase 4 – Inventory simulation
