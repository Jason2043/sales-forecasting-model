import unittest

import pandas as pd

from model import features
from sources import simulation


def sample():
    dates = pd.date_range("2016-01-01", "2016-07-01")
    df = pd.MultiIndex.from_product([range(10),range(3),dates],
                                     names=["location","category","date"]).to_frame(index=False)
    df["units"] = (df.date.dt.day + df.category + df.location).astype(float)
    df.loc[df.date.isin(pd.to_datetime(["2016-02-29","2016-07-01"])), "units"] = float("nan")
    return df


class ForecastTests(unittest.TestCase):
    def test_future_values_do_not_leak(self):
        df = sample()
        _, before = features(df)
        cutoff = pd.Timestamp('2016-06-01')
        df.loc[df.date >= cutoff,'units'] = 1000000
        ordered, after = features(df)
        mask = ordered.date <= cutoff
        pd.testing.assert_frame_equal(before[mask], after[mask])

    def test_lags_and_missing_history(self):
        ordered, x = features(sample())
        expected = ordered.groupby(['location','category']).units.shift(7)
        valid = expected.notna()
        self.assertTrue((x.loc[valid,'lag_7'] == expected[valid]).all())
        self.assertFalse(x.isna().any().any())
        self.assertEqual(ordered.units.isna().sum(),60)

    def test_simulation(self):
        df = simulation()
        self.assertEqual(df.groupby(['location','category']).ngroups,500)
        self.assertEqual(len(df), 1097*500)
        self.assertTrue(df.loc[df.date == df.date.max(),'units'].isna().all())


if __name__ == '__main__':
    unittest.main()
