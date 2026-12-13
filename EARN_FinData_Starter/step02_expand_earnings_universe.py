import argparse
from pathlib import Path
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description='Select an exploratory earnings-event universe (not verified training data).')
    parser.add_argument('--earnings', default='data/earnings_latest.csv')
    parser.add_argument('--out', default='outputs/step02')
    parser.add_argument('--stocks', type=int, default=40)
    parser.add_argument('--minimum-known', type=int, default=20)
    parser.add_argument('--keep', default='AAPL,NFLX,NVDA,TSLA')
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.earnings, low_memory=False)
    required = {'symbol', 'date', 'eps', 'eps_est', 'release_time'}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f'Missing source columns: {sorted(missing)}; found: {list(df.columns)}')
    df = df.copy()
    original_total = len(df)
    df['symbol'] = df['symbol'].astype('string').str.strip().str.upper()
    df['event_date'] = pd.to_datetime(df['date'], errors='coerce').dt.normalize()
    df['actual_eps'] = pd.to_numeric(df['eps'], errors='coerce')
    df['expected_eps'] = pd.to_numeric(df['eps_est'], errors='coerce')
    df['release_time'] = df['release_time'].astype('string').str.strip().str.lower().fillna('unknown')
    df.loc[~df['release_time'].isin(['pre','post']), 'release_time'] = 'unknown'
    df = df.dropna(subset=['symbol','event_date','actual_eps','expected_eps']).copy()
    # Quarantine ALL conflicting/duplicated company-date rows; never arbitrarily pick one.
    is_dup = df.duplicated(['symbol','event_date'], keep=False)
    duplicates = df.loc[is_dup].copy()
    duplicates.to_csv(out/'quarantined_duplicate_events.csv', index=False)
    df = df.loc[~is_dup].copy()
    df['has_known_release_time'] = df['release_time'].isin(['pre','post'])
    df['eps_surprise_abs'] = df['actual_eps'] - df['expected_eps']
    df['point_in_time_verified'] = False
    df['eps_basis_verified'] = False
    df['research_ready'] = False
    coverage = (df.groupby('symbol', as_index=False)
        .agg(total_events=('event_date','size'), known_timing=('has_known_release_time','sum'),
             first_event=('event_date','min'), last_event=('event_date','max')))
    coverage['unknown_timing'] = coverage['total_events'] - coverage['known_timing']
    coverage['known_timing_pct'] = (100*coverage['known_timing']/coverage['total_events']).round(1)
    coverage = coverage.sort_values(['known_timing','total_events','symbol'], ascending=[False,False,True])
    coverage.to_csv(out/'all_company_coverage.csv', index=False)
    eligible = coverage.loc[coverage['known_timing'] >= args.minimum_known].copy()
    mandatory = {s.strip().upper() for s in args.keep.split(',') if s.strip()}
    selected = [s for s in ['AAPL','NFLX','NVDA','TSLA'] if s in mandatory and s in set(eligible['symbol'])]
    for symbol in sorted(mandatory):
        if symbol in set(eligible['symbol']) and symbol not in selected:
            selected.append(symbol)
    for symbol in eligible['symbol']:
        if len(selected) >= args.stocks:
            break
        if symbol not in selected:
            selected.append(symbol)
    selected = selected[:args.stocks]
    events = df.loc[df['symbol'].isin(selected)].copy().sort_values(['symbol','event_date'])
    events.to_csv(out/'expanded_earnings_PRELIMINARY.csv', index=False)
    selected_cov = coverage.loc[coverage['symbol'].isin(selected)].copy()
    selected_cov['priority_order'] = selected_cov['symbol'].map({x:i+1 for i,x in enumerate(selected)})
    selected_cov.sort_values('priority_order').to_csv(out/'selected_company_coverage.csv', index=False)
    print('=== STEP 02 — DATASET EXPANSION ===')
    print('Original source rows:', original_total)
    print('Numerically usable, unique events (all symbols):', len(df))
    print('Quarantined duplicate-key rows:', len(duplicates))
    print('Companies meeting minimum known-timing threshold:',len(eligible))
    print('Selected companies:',len(selected))
    print('Selected company symbols:', ', '.join(selected))
    print('All selected earnings events:',len(events))
    print('Known pre/post timing:',int(events['has_known_release_time'].sum()))
    print('Unknown timing:',int((~events['has_known_release_time']).sum()))
    print('Research-ready rows:',int(events['research_ready'].sum()))
    print('\nSelected company breakdown:')
    print(selected_cov.sort_values('priority_order')[['symbol','total_events','known_timing','known_timing_pct']].to_string(index=False))
    print('\nFiles saved in:',out.resolve())
    print('NOTE: This is a source-coverage audit only, not validated model-training data.')

if __name__ == '__main__':
    main()
