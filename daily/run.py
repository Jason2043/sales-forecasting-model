"""Launch from VS Code or run python daily/run.py [bike|simulation|custom]"""
import argparse
from sources import ROOT, bike, simulation, custom
from model import compare
from report import dashboard

TITLES = {'bike':'BIKE SALES    /    OBSERVED ORDERS BY REGION AND CATEGORY',
          'simulation':'SIMULATION    /    10 STORES × 50 CATEGORIES    /    SYNTHETIC DATA',
          'custom':'DAILY SALES    /    IMPORTED DATA'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', choices=TITLES, nargs='?', default='bike')
    parser.add_argument('--csv')
    args = parser.parse_args()
    if args.source == 'custom' and not args.csv:
        parser.error('Supply --csv for custom data')
    out = ROOT/'outputs'/args.source
    data = {'bike':bike, 'simulation':simulation, 'custom':lambda: custom(args.csv)}[args.source]()
    if args.source == 'simulation':
        data.to_csv(ROOT/'data/simulated_daily.csv.gz',index=False,compression={'method':'gzip','compresslevel':1})
    compare(data, out)
    dashboard(out, TITLES[args.source])
    print('Results saved to',out)


if __name__ == '__main__':
    main()
