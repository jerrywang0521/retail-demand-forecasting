"""The final forecasting model from Phase 3, packaged so later phases can reuse it.

Gradient boosting (Poisson loss) on forecast-origin features, predicting a scale-free
target: units / the product's typical recent sales. Predictions are converted back to units.
"""
from sklearn.ensemble import HistGradientBoostingRegressor

from src.features import ORIGIN_CATEGORICAL, ORIGIN_FEATURES, demand_scale

PARAMS = dict(
    loss="poisson",
    learning_rate=0.05,
    max_iter=500,
    max_leaf_nodes=63,
    categorical_features=ORIGIN_CATEGORICAL,
    random_state=0,
)


def fit(train_rows):
    """Train on rows from `make_training_rows`."""
    model = HistGradientBoostingRegressor(**PARAMS)
    model.fit(train_rows[ORIGIN_FEATURES], train_rows["units"] / demand_scale(train_rows))
    return model


def predict(model, rows):
    """Forecast units for rows from `make_origin_rows`."""
    return model.predict(rows[ORIGIN_FEATURES]) * demand_scale(rows)
