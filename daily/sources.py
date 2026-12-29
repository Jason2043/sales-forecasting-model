"""Two distinct sources. Never join simulated features onto observed orders."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KEYS = ['location', 'category']
CONTEXT = ['holiday', 'promotion', 'temperature_forecast']


def bike():
    orders = pd.read_csv(ROOT / 'data/sales_data.csv', parse_dates=['Date'])
    # Use only the period with all three departments. Freeze locations before validation.
    orders = orders[orders.Date.between('2015-07-01', '2016-06-30')]
    locations = orders.loc[orders.Date < '2016-01-01', 'State'].value_counts().head(10).index
    index = pd.MultiIndex.from_product(
        [locations, sorted(orders.Product_Category.unique()),
         pd.date_range('2015-07-01', '2016-07-01')], names=KEYS + ['date'])
    sums = orders.groupby(['State', 'Product_Category', 'Date']).Order_Quantity.sum()
    # On dates with coverage, no transaction means zero recorded units.
    result = sums.reindex(index, fill_value=0).rename('units').reset_index()
    result.loc[~result.date.isin(orders.Date), 'units'] = np.nan
    return result


def simulation():
    rng = np.random.default_rng(42)
    dates = pd.date_range('2014-01-01', '2017-01-01')
    grid = pd.MultiIndex.from_product(
        [range(1, 11), range(1, 51), dates], names=KEYS + ['date']).to_frame(index=False)
    day = grid.date.dt
    grid['holiday'] = (100*day.month + day.day).isin([101,704,1225]).astype(int)
    grid['promotion'] = rng.binomial(1, 0.14, len(grid))
    seasonal = -np.cos(2*np.pi*(dates.dayofyear.to_numpy()-15)/365.25)
    weather = 17 + 11*seasonal + rng.normal(0, 4, (10, len(dates)))
    grid['temperature_forecast'] = np.repeat(weather, 50, axis=0).ravel().round(1)
    base = rng.uniform(5, 45, 50)[grid.category-1] * rng.uniform(.7, 1.4, 10)[grid.location-1]
    demand = base * (1 + .28*(day.weekday >= 5) + .5*grid.promotion
                     + .35*grid.holiday + .009*(grid.temperature_forecast-17)
                     + .04*(day.year-2014))
    grid['units'] = rng.poisson(demand).astype(float)
    grid.loc[rng.random(len(grid)) < .003, 'units'] = np.nan
    grid.loc[grid.date == dates[-1], 'units'] = np.nan
    return grid


def custom(path):
    """One row per pair per day. Final date contains known inputs only."""
    df = pd.read_csv(path, parse_dates=['date'])
    required = KEYS + ['date', 'units']
    if not set(required).issubset(df) or df[KEYS + ['date']].isna().any().any():
        raise ValueError('Expected location,category,date,units with nonempty keys')
    if df.duplicated(KEYS + ['date']).any() or (df.units < 0).any():
        raise ValueError('Duplicate daily keys or negative units')
    n = (df.date.max() - df.date.min()).days + 1
    if n < 120 or not df.groupby(KEYS).size().eq(n).all():
        raise ValueError('Provide a complete daily grid with at least 120 dates')
    if df.loc[df.date == df.date.max(), 'units'].notna().any():
        raise ValueError('Leave the forecast date units empty')
    return df
