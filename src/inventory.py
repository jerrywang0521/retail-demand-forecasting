"""Day-by-day inventory simulation for one product, vectorized over many demand scenarios.

Policy: continuous review (s, Q). Every evening, if inventory position (stock on hand +
units already ordered) is at or below the reorder point s, order enough batches of Q to get
back above s. An order placed on day t is on the shelf at the start of day t + lead_time.
Demand that can't be met from the shelf is lost (the customer buys elsewhere).
"""
from statistics import NormalDist

import numpy as np

# Cost assumptions (stated, not measured): see the notebook for the reasoning
HOLDING_COST_PER_DAY = 0.001     # 0.1% of the item's price per unit per day (~36%/year: capital, shelf space, spoilage)
LOST_SALE_COST = 0.25            # 25% of price per unit not sold (lost gross margin)


def z_for(service_level):
    """Standard-normal z for a service level, e.g. 0.95 -> 1.64."""
    return NormalDist().inv_cdf(service_level)


def lead_time_demand(forecast, lead_time):
    """Expected demand over the next `lead_time` days, for each day (rolling sum of future forecasts).
    The forecast is extended by repeating its last week, so the final days still have a look-ahead."""
    f = np.asarray(forecast, dtype=float)
    extended = np.concatenate([f, np.resize(f[-7:], lead_time)])
    return np.array([extended[t + 1: t + 1 + lead_time].sum() for t in range(len(f))])


def simulate(demand, reorder_point, order_qty, lead_time=3, start_stock=0.0):
    """Run the (s, Q) policy against every demand scenario at once.

    demand:        array (n_sims, n_days) of units customers want each day
    reorder_point: scalar or array (n_days,): the s used on each day
    order_qty:     Q, units per order batch
    Returns per-day arrays shaped (n_sims, n_days): sold, lost, end_stock, ordered.
    """
    demand = np.asarray(demand, dtype=float)
    n_sims, n_days = demand.shape
    s = np.broadcast_to(np.asarray(reorder_point, dtype=float), (n_days,))
    Q = max(1.0, float(np.ceil(order_qty)))

    on_hand = np.full(n_sims, float(start_stock))
    arriving = np.zeros((n_sims, n_days + lead_time + 1))      # units arriving at the start of each day
    sold = np.zeros((n_sims, n_days))
    end_stock = np.zeros((n_sims, n_days))
    ordered = np.zeros((n_sims, n_days))

    for t in range(n_days):
        on_hand += arriving[:, t]                               # 1. delivery arrives in the morning
        sold[:, t] = np.minimum(on_hand, demand[:, t])          # 2. sell what we can
        on_hand -= sold[:, t]
        end_stock[:, t] = on_hand
        position = on_hand + arriving[:, t + 1:].sum(axis=1)    # 3. evening: stock + already on order
        batches = np.where(position <= s[t], np.floor((s[t] - position) / Q) + 1, 0)
        ordered[:, t] = batches * Q
        arriving[:, t + lead_time] += ordered[:, t]             # 4. arrives lead_time days later

    return {"sold": sold, "lost": demand - sold, "end_stock": end_stock, "ordered": ordered}


def summarize(result, demand, price):
    """Per-scenario business metrics, then averaged over scenarios."""
    demand = np.asarray(demand, dtype=float)
    total_demand = demand.sum(axis=1)
    lost = result["lost"].sum(axis=1)
    holding = result["end_stock"].sum(axis=1) * price * HOLDING_COST_PER_DAY
    lost_cost = lost * price * LOST_SALE_COST
    return {
        "fill_rate": np.mean(1 - lost / np.maximum(total_demand, 1e-9)),
        "stockout_days": np.mean((result["lost"] > 0).mean(axis=1)),
        "avg_stock_units": np.mean(result["end_stock"].mean(axis=1)),
        "orders": np.mean((result["ordered"] > 0).sum(axis=1)),
        "holding_cost": np.mean(holding),
        "lost_sales_cost": np.mean(lost_cost),
        "total_cost": np.mean(holding + lost_cost),
    }
