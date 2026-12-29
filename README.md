# Sales Forecasting Model

Predict next-day units for each location and category. Compare a seven-day moving average with linear regression and random forest using chronological validation.

| Data | Selected using validation | Test RMSE | Seven-day mean RMSE | Reduction |
| --- | --- | ---: | ---: | ---: |
| [Bike orders](outputs/bike/dashboard.png) | Linear regression | 47.65 | 48.79 | 2.3% |
| [Simulation](outputs/simulation/dashboard.png) | Random forest | 5.63 | 8.37 | 32.7% |

The simulation demonstrates the pipeline on generated data. The two datasets have different scales and cannot be compared by absolute error.

![Bike sales test results](outputs/bike/dashboard.png)

## Quick start

Use Python 3.11–3.13. The simulation works without a download and regenerates its inputs with a fixed random seed.

```sh
python -m pip install -r requirements.txt
python daily/run.py simulation
python daily/test_model.py
```

For the observed run, place the original bike sales CSV at `data/sales_data.csv`. Required columns are Date, State, Product_Category and Order_Quantity. The optional weekly script also uses Revenue. Raw customer records and notebooks are excluded from Git. Use the custom importer below for other datasets.

## Run in VS Code

Open **Bike Sales.code-workspace**. In **Run and Debug**, select **Daily sales | Bike orders** or the simulation and press F5. Select a Python interpreter with the dependencies installed or run from the project root.

```sh
python daily/run.py bike
python daily/run.py simulation
python daily/test_model.py
```

Each run writes a dashboard, next-day forecast, fold metrics, row-level backtest, missing observations and outlier flags under **outputs/bike** or **outputs/simulation**.

## What the data represents

- **Bike orders** use Order_Quantity from July 2015 to June 2016. Select the ten busiest regions by transaction count in July–December 2015 and forecast three actual categories in each. These are regions, not store IDs. Zero means no orders recorded on an otherwise observed date. February 29 has no coverage. July 1, 2016 is a historical projection because the July data lacks Bikes. The model smooths over several large June spikes.
- **Simulation** creates 548,000 daily slots over 2014–2016 plus 500 next-day inputs. The generator uses a fixed seed, a simplified holiday calendar, planned promotions and simulated temperature forecasts. The resulting CSV is stored in data/simulated_daily.csv.gz. Synthetic results demonstrate the workflow only.

## Evaluation

A shared model learns from lagged units at 1, 7, 14 and 28 days, trailing 7- and 28-day means, weekday and annual cycles, weekends and time. Additional context enters only when supplied. Missing historical units use a prior 28-day mean for features only, with zero as a fallback. Missing targets are excluded from training and scoring. The audit flags deviations over three trailing standard deviations with a floor of one unit on the standard deviation. Flagged values stay in the data because peaks may be genuine.

After a 28-day warm-up, train on expanding history and validate over three consecutive 14-day blocks. Select the lowest pooled RMSE including the baseline. Evaluate separately on the last 28 days. Each day uses prior actuals with model weights fixed within the block. These are one-day predictions. The test does not represent a single 28-day forecast. Dashboard totals cover scored rows only. Refit on all available history for the next day.

## Import store data

Run `python daily/run.py custom --csv path/to/daily.csv`. Include location, category, date (YYYY-MM-DD) and units. Use one row per pair per calendar day for at least 120 days. Leave missing measurements and the final day's units blank. Use zero for confirmed zero sales. Optional numeric holiday, promotion and temperature_forecast columns must be available before that day's sales. Missing context carries forward within each pair, then defaults to zero. Results go to outputs/custom.

## Weekly revenue baseline

Run `python forecast.py` with the local bike CSV for an optional four-week revenue projection. This separate model uses weekly totals through June 26, 2016, before bike records disappear in July.
