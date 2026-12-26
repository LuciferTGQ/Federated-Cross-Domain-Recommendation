"""Hold the Q8 catalog and rows fixed and advance Douban by three 90-day blocks.

From the FedCDR-Compare root, with Q8 produced by rank_pool.py. Keep the
original daily representative stream through 2016-12-31. New simultaneous
events use stable per-event keys so extending the time range cannot change a
previous selection. Movie has prefix data only in periods 10 and 11.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
from rank_quarters import DEST, DOUBAN, DOMAINS, SPAN, extend, targets

OUT = DEST / 'douban'
SUMMARY = Path('private/reliable/douban.json')
JAN17 = 17167
PERIODS = (9, 10, 11)


def stream(domain, prev):
    base = DOUBAN / domain
    users = [int(line.split()[0]) for line in (base/'train_data.txt').read_bytes().splitlines()]
    catalog = np.load(base/'items.npy')
    assert len(users) == len(prev['uid']) and len(catalog) == int(prev['n'])
    events = np.load(Path('../FedHCDR-Douban/private') / (domain+'.npy'), mmap_mode='r')
    events = events[events[:, 2] >= 3]
    events[:, 3] = events[:, 3] // 86400 + 1
    events = events[np.lexsort((events[:, 3], events[:, 1], events[:, 0]))]
    events = events[np.r_[True, (np.diff(events[:, :2], axis=0) != 0).any(1)]]
    count = np.bincount(events[events[:, 3] < 16071, 1], minlength=events[:, 1].max()+1)
    assert (count[catalog] >= 10).all()
    uid = np.full(max(max(users), events[:, 0].max())+1, -1, 'i')
    uid[users] = np.arange(len(users))
    item = np.full(max(catalog.max(), events[:, 1].max())+1, -1, 'i')
    item[catalog] = np.arange(len(catalog))

    z = events[(count[events[:, 1]] >= 10) & (events[:, 3] >= 16436)]
    del events
    start = int(prev['cut'])
    # Count the whole original stream before selecting active training accounts.
    old = z[:, 3] < JAN17
    tie = np.random.default_rng(4200+10*DOMAINS.index(domain)+2).random(old.sum())
    visible = (uid[z[:, 0]] >= 0) & (z[:, 3] >= start)
    last = int(z[visible, 3].max())
    old_events = z[old & visible]
    old_keys = tie[visible[old]]
    future = z[~old & visible & (z[:, 3] < start+(len(PERIODS)+1)*SPAN)]
    future_keys = np.fromiter((
        int.from_bytes(hashlib.sha256(f'42/{domain}/{int(u)}/{int(i)}/{int(day)}'.encode()).digest()[:8],
                       'big') for u, i, _, day in future), dtype='uint64', count=len(future))
    batches = []
    for events, keys in [(old_events, old_keys), (future, future_keys)]:
        a = events[np.lexsort((keys, events[:, 3], events[:, 0]))]
        rep = np.r_[True, (np.diff(a[:, [0, 3]], axis=0) != 0).any(1)]
        batches.append((uid[a[:, 0]], a[:, 3], item[a[:, 1]], rep))
    # Two streams are individually sorted by account and date. Their day ranges
    # do not intersect. Keep all simultaneous positives for the seen-item mask.
    return tuple(np.concatenate(x) for x in zip(*batches)), last


def attach(prefix, batch):
    if len(batch[0]):
        return targets(prefix, *batch)
    return dict(prefix, **{k: np.empty(0, dtype='i') for k in ('row', 'y', 'target_day')})


def describe(domain, j, frame, last):
    cut = int(frame['cut'])
    date = lambda d: str(np.datetime64('1970-01-01') + np.timedelta64(d, 'D'))
    n = len(frame['y'])
    known = int((frame['y'] >= 0).sum())
    return dict(data='douban', domain=domain, period=j, date=date(cut), cut=cut,
                end_exclusive=date(cut+SPAN), last_observed=date(last),
                days_to_last_event=max(0, min(SPAN, last+1-cut)),
                users=len(frame['uid']), items=int(frame['n']), prefix_events=len(frame['day']),
                queries=n, covered=known, coverage=known/n if n else None,
                history_only=n == 0)


def build(domain):
    with np.load(OUT/f'{domain}8.npz') as f:
        prev = dict(f)
    batch, last = stream(domain, prev)
    def slice90(start):
        mask = (batch[1] >= start) & (batch[1] < start+SPAN)
        return tuple(v[mask] for v in batch)
    # The old quarter's targets must reproduce exactly, including uncovered rows.
    back = attach(prev, slice90(int(prev['cut'])))
    for key in ('row', 'y', 'target_day'):
        assert np.array_equal(back[key], prev[key])
    records = []
    for j in PERIODS:
        start = int(prev['cut'])
        pref = extend(prev, *slice90(start))
        assert int(pref['cut']) == start+SPAN and (prev['target_day'] < start+SPAN).all()
        fresh = attach(pref, slice90(start+SPAN))
        assert (len(fresh['row']) == 0) == (domain == 'Movie' and j >= 10)
        assert fresh['day'].max() < int(fresh['cut'])
        path = OUT/f'{domain}{j}.npz'
        if path.exists():
            with np.load(path) as saved:
                assert all(np.array_equal(saved[key], val) for key, val in fresh.items())
        else:
            np.savez(path, **fresh)
        info = describe(domain, j, fresh, last)
        records.append(info)
        print(domain, j, info['date'], info['queries'], info['covered'], info['days_to_last_event'], flush=True)
        prev = fresh
    return records


if __name__ == '__main__':
    if not SUMMARY.exists() or len(json.loads(SUMMARY.read_text())) < len(DOMAINS)*len(PERIODS):
        records = [row for domain in DOMAINS for row in build(domain)]
        SUMMARY.parent.mkdir(parents=True, exist_ok=True)
        SUMMARY.write_text(json.dumps(records, indent=2, allow_nan=False)+'\n', encoding='utf8')
