"""Amazon revisits at +45 and +135 days, on the frozen 2018 catalog.

The second half of each 90-day interval is a prediction window. Its target
differs from the earlier annual and quarterly first-target tasks, but accounts,
timelines and prefix interactions can overlap. This is a conditional backtest.
Run from the FedCDR-Compare root.
"""
from pathlib import Path
import json
import numpy as np
import rank_quarters as rq

ANNUAL = Path('private/renew/frames/2018')
FRAMES = rq.DEST/'amazon'
REPORT = Path('private/reliable/amazon.json')
HALF = 45


def date(n):
    return str(np.datetime64('1970-01-01') + np.timedelta64(int(n), 'D'))


def build(d):
    with np.load(ANNUAL/d/'data.npz') as f:
        annual = dict(f)
    with np.load(FRAMES/f'{d}6.npz') as f:
        second = dict(f)
    assert np.array_equal(annual['uid'], second['uid'])
    assert int(annual['n']) == int(second['n'])
    assert int(annual['cut']) + 2*HALF == int(second['cut'])
    # Reuse the tie rule, including out-of-catalog first daily items.
    r, day, item, rep, last = rq.amazon(d, annual)
    records = []
    for j, base in [(21, annual), (22, second)]:
        start = int(base['cut'])
        cut, end = start + HALF, start + 2*HALF
        first = (day >= start) & (day < cut)
        # Supply exactly the first 45 days to the shared prefix builder.
        # Its normal advance is 90 days. Re-date to our actual cutoff.
        prefix = rq.extend(base, r[first], day[first], item[first], rep[first])
        prefix['cut'] = cut
        ready = np.zeros(len(base['uid']), bool)
        ready[r[first & (rep > 0)]] = True
        candidate = (day >= cut) & (day < end) & ready[r]
        z = rq.targets(prefix, r[candidate], day[candidate], item[candidate], rep[candidate])
        q = z['row']
        ok = z['y'] >= 0
        # The old first target in both tasks must predate this forecast.
        # An out-of-catalog target is still identified by its representative day.
        quarter = rq.targets(base, r, day, item, rep)
        pos = np.searchsorted(quarter['row'], q)
        assert np.array_equal(quarter['row'][pos], q)
        # cover_roll restricted 2018 targets to users with activity in 2017.
        # Check the intersection without using that restriction for eligibility.
        for old in (annual, base, quarter):
            _, k, i = np.intersect1d(old['row'], q, return_indices=True)
            assert np.all(old['target_day'][k] < cut)
            assert not np.any(ok[i] & (old['y'][k] == z['y'][i]))
        assert int(z['target_day'].max()) < end <= last + 1
        old_covered = quarter['y'][pos] >= 0
        in_prefix = (z['t'][q] >= start).any(1)
        records.append(dict(data='amazon', domain=d, period=j, cut=cut, date=date(cut),
                            end_exclusive=date(end), eligibility_start=date(start),
                            users=len(base['uid']), items=int(base['n']),
                            prefix_events=len(z['item']), eligible=int(ready.sum()),
                            queries=len(q), covered=int(ok.sum()), coverage=float(ok.mean()),
                            prior_uncovered=int((~old_covered).sum()),
                            covered_with_prior_uncovered=int((ok & ~old_covered).sum()),
                            covered_with_visible_first_half=int((ok & in_prefix).sum()),
                            annual_target_overlap=0, quarter_target_overlap=0))
        dest = FRAMES/f'{d}{j}.npz'
        if not dest.exists():
            with dest.open('xb') as f:
                np.savez(f, **z)
        print(j, d, date(cut), date(end), len(q), int(ok.sum()), flush=True)
    return records


if __name__ == '__main__':
    summary = [entry for d in ('CDs_and_Vinyl', 'Movies_and_TV', 'Books') for entry in build(d)]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    if not REPORT.exists():
        with REPORT.open('x', encoding='utf-8') as f:
            json.dump(summary, f, indent=2)
