"""Douban 45-day revisit panels, paired with archived quarters 7, 8 and 9.

Run from FedCDR-Compare with the same environment as rel_cache. All encoders
and local blend weights stay fixed. A user qualifies when the first half has
a daily representative, even if it was outside the training catalog. Never
substitute a different item when the first second-half target is unknown.
Use development cutoffs 5-6 for 30/31, and 5-8 for 32. Movie's final period
has incomplete observation. Account histories overlap the original quarters,
but targets are distinct. This is a conditional backtest.
"""
import gc
import json
from pathlib import Path

import numpy as np

import rank_quarters as rq
import rel_douban as db

PERIODS = {30: 7, 31: 8, 32: 9}
REPORT = Path('private/evidence/douban_revisit.json')


def date(day):
    return str(np.datetime64('1970-01-01') + np.timedelta64(int(day), 'D'))


def frames(domain):
    with np.load(db.OUT / f'{domain}7.npz') as f:
        (r, day, item, rep), last = db.stream(domain, f)
    for j, original in PERIODS.items():
        with np.load(db.OUT / f'{domain}{original}.npz') as f:
            base = dict(f)
        start = int(base['cut'])
        cut, end = start + 45, start + 90
        first = (day >= start) & (day < cut)
        # Advance by exactly the supplied events, then use the midpoint date.
        pref = rq.extend(base, r[first], day[first], item[first], rep[first])
        pref['cut'] = cut
        ready = np.zeros(len(pref['uid']), bool)
        ready[r[first & rep]] = True
        second = (day >= cut) & (day < end) & ready[r]
        z = rq.targets(pref, r[second], day[second], item[second], rep[second])
        q = z['row']
        ok = z['y'] >= 0
        prior = np.searchsorted(base['row'], q)
        assert np.array_equal(base['row'][prior], q)
        assert (base['target_day'][prior] < cut).all() and (z['target_day'] < end).all()
        assert not np.any(ok & (base['y'][prior] == z['y']))
        path = db.OUT / f'{domain}{j}.npz'
        if not path.exists():
            with path.open('xb') as out:
                np.savez(out, **z)
        else:
            with np.load(path) as old:
                assert all(np.array_equal(old[k], v) for k, v in z.items())
        print(j, domain, date(cut), date(end), len(q), int(ok.sum()), flush=True)
        yield dict(data='douban', domain=domain, period=j, original=original,
                   cut=cut, date=date(cut), eligibility_start=date(start),
                   end_exclusive=date(end), last_observed=date(last),
                   observed_days=min(45, max(0, last+1-cut)), users=len(ready),
                   items=int(z['n']), prefix_events=len(z['day']),
                   eligible=int(ready.sum()), queries=len(q), covered=int(ok.sum()),
                   coverage=float(ok.mean()), quarter_target_overlap=0,
                   covered_with_prior_uncovered=int((ok & (base['y'][prior] < 0)).sum()),
                   covered_with_visible_first_half=int((ok & (z['t'][q] >= start).any(1)).sum()))


def main():
    if not REPORT.exists():
        info = [record for name in rq.DOMAINS for record in frames(name)]
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        with REPORT.open('x', encoding='utf8') as f:
            json.dump(info, f, indent=2)
    import rel_cache as rc
    old = rc.available
    periods = rc.future['douban']
    try:
        rc.future['douban'] = periods + list(PERIODS)
        rc.available = lambda t, d, j: (t == 'douban' and j in PERIODS) or old(t, d, j)
        for j in PERIODS:
            for d in rq.DOMAINS:
                rc.round_cooling.cool()
                rc.assemble('douban', d, j)
                gc.collect()
                rc.torch.cuda.empty_cache()
    finally:
        rc.available = old
        rc.future['douban'] = periods


if __name__ == '__main__':
    main()
