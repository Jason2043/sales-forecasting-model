"""Walk-forward evaluation. Only lagged observations enter demand features."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

from sources import KEYS, CONTEXT

BASE = '7-day mean'
LINEAR = 'Linear regression'
FOREST = 'Random forest'


def features(data):
    df = data.sort_values(KEYS + ['date']).reset_index(drop=True)
    groups = df.groupby(KEYS, sort=False)
    previous = groups.units.shift(1)
    rolling = previous.groupby([df[k] for k in KEYS], sort=False).rolling(28, min_periods=7)
    avg = rolling.mean().to_numpy()
    std = rolling.std().to_numpy()
    df['outlier'] = (df.units - avg).abs() > 3 * np.maximum(1, std)
    # Missing labels are never scored or fitted. Fill feature history only.
    history = previous.fillna(pd.Series(avg)).groupby([df[k] for k in KEYS], sort=False)
    x = pd.DataFrame(index=df.index)
    for lag in (1, 7, 14, 28):
        x[f'lag_{lag}'] = history.shift(lag-1)
    for days in (7, 28):
        x[f'mean_{days}'] = history.rolling(days, min_periods=1).mean().to_numpy()
    for name in ('weekday', 'dayofyear'):
        angle = 2*np.pi*getattr(df.date.dt, name)/(7 if name == 'weekday' else 365.25)
        x[name+'_sin'], x[name+'_cos'] = np.sin(angle), np.cos(angle)
    x['weekend'] = (df.date.dt.weekday >= 5).astype(int)
    x['time'] = (df.date-df.date.min()).dt.days
    for col in CONTEXT:
        if col in df:
            x[col] = groups[col].ffill()
            x[col+'_missing'] = df[col].isna().astype(int)
    return df, x.fillna(0).astype('float32')


def compare(data, out):
    df, x = features(data)
    last = df.date.max()
    records = []
    # Models stay fixed within each fold. Yesterday's actuals are available each morning.
    for fold, offset, length in [('CV 1',70,14), ('CV 2',56,14), ('CV 3',42,14),
                                 ('Test',28,28), ('Next day',0,1)]:
        start = last - pd.Timedelta(days=offset)
        train = (df.date < start) & (x.time >= 28) & df.units.notna()
        valid = (df.date >= start) & (df.date < start + pd.Timedelta(days=length))
        if fold != 'Next day':
            valid &= df.units.notna()
        if not valid.any() or not train.any():
            raise ValueError(f'Insufficient observations for {fold}')
        block = df.loc[valid, KEYS + ['date','units']].copy()
        block['fold'] = fold
        block[BASE] = x.loc[valid,'mean_7']
        models = {LINEAR: LinearRegression(), FOREST: RandomForestRegressor(
            n_estimators=40, max_depth=12, min_samples_leaf=12, max_samples=.35,
            random_state=42, n_jobs=4)}
        for name, model in models.items():
            model.fit(x.loc[train], df.loc[train,'units'])
            block[name] = model.predict(x.loc[valid]).clip(min=0)
        records.append(block)
        print(f'{fold} | {train.sum():,} training rows | {len(block):,} predictions', flush=True)
    backtest = pd.concat(records[:-1])
    scores = []
    for part in ['CV 1','CV 2','CV 3','CV pooled','Test']:
        b = backtest[backtest.fold.str.startswith('CV') if part == 'CV pooled' else backtest.fold.eq(part)]
        for name in (BASE,LINEAR,FOREST):
            error = b[name] - b.units
            scores.append([part,name,np.sqrt((error**2).mean()),error.abs().mean(),len(b)])
    metrics = pd.DataFrame(scores,columns=['period','model','RMSE','MAE','rows'])
    cv = metrics[metrics.period == 'CV pooled']
    winner = cv.loc[cv.RMSE.idxmin(),'model']
    future = records[-1][KEYS + ['date',winner]].rename(columns={winner:'predicted_units'})
    future['model'] = winner
    out.mkdir(exist_ok=True, parents=True)
    for name, table in [('metrics',metrics), ('backtest',backtest), ('forecast',future),
                        ('outliers',df[df.outlier]), ('missing',df[df.units.isna() & (df.date < last)])]:
        table.to_csv(out / f'{name}.csv',index=False,float_format='%.5f')
    return metrics, winner, backtest, future
