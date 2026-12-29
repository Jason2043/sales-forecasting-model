"""Forecast four weeks of total store revenue from daily transactions."""
import csv
from collections import defaultdict
from datetime import date, timedelta
from statistics import mean
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WEEK = timedelta(days=7)
CATEGORIES = {'Bikes', 'Accessories', 'Clothing'}


def load(path):
    periods = defaultdict(lambda: [0, set(), set()])
    count = 0
    with path.open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            day = date.fromisoformat(row['Date'])
            end = day + timedelta(days=6-day.weekday())
            record = periods[end]
            record[0] += int(row['Revenue'])
            record[1].add(day)
            record[2].add(row['Product_Category'])
            count += 1
    if not count:
        raise ValueError('No transactions')
    history = []
    end = min(periods)
    last = max(periods)
    while end <= last:
        revenue, days, categories = periods[end]
        missing = ', '.join(sorted(CATEGORIES - categories))
        history.append((end, revenue if days else None, len(days), missing))
        end += WEEK
    return count, history


def predict(y):
    level = mean(y[-4:])
    slope = (level - mean(y[-8:-4])) / 4
    return {
        'Last week': [y[-1]] * 4,
        'Four-week mean': [level] * 4,
        'Local trend': [max(0, level + slope * (i + 2.5)) for i in range(4)]
    }


def evaluate(y):
    # Eight overlapping four-week windows for selection, then four untouched weeks for evaluation.
    scores = defaultdict(list)
    for start in range(len(y)-15, len(y)-7):
        for name, estimates in predict(y[:start]).items():
            scores[name].extend(abs(a-b) for a,b in zip(y[start:start+4], estimates))
    mae = {name: mean(errors) for name, errors in scores.items()}
    winner = min(mae, key=mae.get)
    test = predict(y[:-4])[winner]
    return winner, mae, test


def write(folder, filename, headers, rows):
    with (folder / filename).open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)


def run(path=ROOT/'data/sales_data.csv', folder=ROOT/'outputs'):
    count, history = load(path)
    folder.mkdir(exist_ok=True, parents=True)
    write(folder, 'history.csv', ['week_ending','revenue','days_seen','missing_categories'], history)
    # Require every day and all three departments in the week.
    # Exclude the week crossing July 1, 2016, when bike coverage stops.
    series = []
    for end, total, days, missing in reversed(history):
        if end == date(2016, 3, 6) and days == 6:
            total = total * 7 / 6  # Leap day absent. Estimate from the six observed days.
        elif days != 7 or missing or end == date(2016, 7, 3):
            if series:
                break
            continue
        series.append((end, total))
    series.reverse()
    if len(series) < 24:
        raise ValueError('Need 24 consecutive complete weeks. Check outputs/history.csv.')
    dates, y = zip(*series)
    winner, scores, test = evaluate(y)
    actual = y[-4:]
    errors = [abs(a-b) for a,b in zip(actual, test)]
    write(folder, 'validation.csv', ['model','mean_absolute_error'],
          [(k,round(v,2)) for k,v in scores.items()])
    write(folder, 'holdout.csv', ['week_ending','actual','predicted','absolute_error'],
          [(d,a,round(p,2),round(e,2)) for d,a,p,e in zip(dates[-4:],actual,test,errors)])
    future = [(dates[-1]+i*WEEK,round(v,2)) for i,v in enumerate(predict(y)[winner],1)]
    write(folder, 'forecast.csv', ['week_ending','predicted_revenue'], future)
    print(f'{count:,} rows | {len(y)} weeks from {dates[0]} through {dates[-1]}')
    print(f'{winner} | holdout MAE {mean(errors):,.0f} per week')
    if sum(actual):
        print(f'Holdout WAPE {sum(errors)/sum(actual):.1%}')
    for d,v in future:
        print(f'{d}   {v:12,.2f}')
    print(f'Four-week total {sum(v for d,v in future):,.2f}')
    return series, future, test


if __name__ == '__main__':
    run()
