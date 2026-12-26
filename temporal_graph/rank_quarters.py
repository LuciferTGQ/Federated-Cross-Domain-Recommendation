"""Two disjoint 90-day target intervals on the original training accounts.
Reuse bridge_forward's complete first prefix. The older, restricted evaluation
rows do not determine which accounts can have targets in either new window.
"""
from pathlib import Path
import hashlib
import json

import numpy as np

from bridge_forward import ROOT as PRIOR, AMAZON, DOUBAN, DOMAINS

DEST = Path('private/rank/frames')
SPAN = 90


def amazon(d, prev):
    # Same eligible first user-item occurrences and pre-catalog tie rule as renew_data.
    cat = (Path('private/renew/frames/2018') / d / 'catalog').read_bytes().splitlines()
    item = {v: i for i, v in enumerate(cat)}
    assert len(item) == int(prev['n'])
    users = (AMAZON/'uids').read_bytes().splitlines()
    account = {users[v]: i for i, v in enumerate(prev['uid'])}
    start = int(prev['cut'])
    batch = []
    last = 0
    with (AMAZON / d / 'eligible.tsv').open('rb') as f:
        for line in f:
            u, seq = line.rstrip().split(b'\t')
            row = account.get(u)
            if row is None:
                continue
            events = []
            for token in seq.split():
                code, day = token.rsplit(b':', 1)
                day = int(day)
                if day < start:
                    continue
                last = max(last, day)
                if day < start + 2*SPAN:
                    tie = hashlib.sha256(b'42/'+u+b'/'+code).digest()
                    events.append((day, tie, code))
            before = -1
            for day, _, code in sorted(events):
                batch.append((row, day, item.get(code, -1), day != before))
                before = day
    return (*np.asarray(batch, dtype='i').T, last)


def douban(d, prev):
    # Fixed source stream reproduces the daily representatives of pt_later.
    start = int(prev['cut'])
    people = [int(l.split()[0]) for l in (DOUBAN/d/'train_data.txt').read_bytes().splitlines()]
    cat = np.load(DOUBAN/d/'items.npy')
    assert len(people) == len(prev['uid']) and len(cat) == int(prev['n'])
    a = np.load(Path('../FedHCDR-Douban/private')/(d+'.npy'), mmap_mode='r')
    a = a[a[:, 2] >= 3]
    a[:, 3] = a[:, 3]//86400 + 1
    a = a[a[:, 3] < 17167]
    a = a[np.lexsort((a[:, 3], a[:, 1], a[:, 0]))]
    a = a[np.r_[True, (np.diff(a[:, :2], axis=0) != 0).any(1)]]
    count = np.bincount(a[a[:, 3] < 16071, 1], minlength=a[:, 1].max()+1)
    assert (count[cat] >= 10).all()
    user = np.full(max(max(people), a[:, 0].max())+1, -1, 'i')
    user[people] = np.arange(len(people))
    item = np.full(max(cat.max(), a[:, 1].max())+1, -1, 'i')
    item[cat] = np.arange(len(cat))
    z = a[(count[a[:, 1]] >= 10) & (a[:, 3] >= 16436)]
    del a
    tie = np.random.default_rng(4200+10*DOMAINS.index(d)+2).random(len(z))
    z = z[np.lexsort((tie, z[:, 3], z[:, 0]))]
    rep = np.r_[True, (np.diff(z[:, [0, 3]], axis=0) != 0).any(1)]
    active = user[z[:, 0]] >= 0
    last = int(z[active, 3].max())
    use = active & (z[:, 3] >= start) & (z[:, 3] < start+2*SPAN)
    return user[z[use, 0]], z[use, 3], item[z[use, 1]], rep[use], last


def extend(p, r, day, val, representative):
    cut = int(p['cut']) + SPAN
    n = int(p['n'])
    u = p['uid']
    # Include simultaneous in-catalog positives in the graph and seen mask.
    # Only the original daily representative can enter the sequence.
    take = (day < cut) & (val >= 0)
    ro = np.r_[np.repeat(np.arange(len(u), dtype='i'), np.diff(p['offset'])), r[take]]
    dates = np.r_[p['day'], day[take]]
    items = np.r_[p['item'], val[take]]
    reps = np.r_[p['representative'], representative[take].astype(bool)]
    # Rows from p and the new events are each time-ordered within user.
    idx = np.argsort(ro, kind='stable')
    dates, items, reps = dates[idx], items[idx], reps[idx]
    offset = np.r_[0, np.cumsum(np.bincount(ro, minlength=len(u)), dtype='int64')]
    daily = np.flatnonzero(reps)
    ptr = np.searchsorted(daily, offset)
    width = p['x'].shape[1]
    length = np.minimum(width, np.diff(ptr)).astype('i')
    x = np.full_like(p['x'], n)
    t = np.zeros_like(p['t'])
    rows, cols = np.where(np.arange(width) < length[:, None])
    loc = daily[ptr[rows+1]-length[rows]+cols]
    x[rows, cols] = items[loc]
    t[rows, cols] = dates[loc]
    assert np.all(np.diff(t, axis=1)[t[:, 1:] > 0] > 0)
    return dict(uid=u, offset=offset, day=dates, item=items, representative=reps, x=x,
                t=t, n=n, length=length, cut=cut)


def targets(prefix, r, day, val, rep):
    cut = int(prefix['cut'])
    ok = (day >= cut) & (day < cut + SPAN) & (rep > 0)
    row, first = np.unique(r[ok], return_index=True)
    y = val[ok][first]
    td = day[ok][first]
    assert prefix['day'].max() < cut <= td.min() and td.max() < cut + SPAN
    ix = np.full(len(prefix['uid']), -1, 'i')
    ix[row] = y
    assert not np.any(np.repeat(ix, np.diff(prefix['offset'])) == prefix['item'])
    return dict(prefix, row=row.astype('i'), y=y.astype('i'), target_day=td.astype('i'))


def summarize(t, d, j, z, last):
    cut = int(z['cut'])
    date = lambda k: str(np.datetime64('1970-01-01') + np.timedelta64(k, 'D'))
    covered = (z['y'] >= 0)
    return dict(data=t, domain=d, period=j, date=date(cut), cut=cut,
                end_exclusive=date(cut+SPAN), last_observed=date(last),
                days_to_last_event=min(SPAN, last+1-cut), users=len(z['uid']),
                items=int(z['n']), prefix_events=len(z['day']), queries=len(covered),
                covered=int(covered.sum()), coverage=float(covered.mean()))


def build(t, d):
    dest = DEST/t
    dest.mkdir(parents=True, exist_ok=True)
    if all((dest/f'{d}{j}.json').exists() for j in (6, 7)):
        return [json.loads((dest/f'{d}{j}.json').read_text()) for j in (6, 7)]
    with np.load(PRIOR/t/f'{d}.npz') as f:
        prev = dict(f)
    *batch, last = (amazon if t == 'amazon' else douban)(d, prev)
    summary = []
    for j in (6, 7):
        z = targets(prev if j == 6 else extend(prev, *batch), *batch)
        if j == 6:
            # Check only old responses in this interval. All new accounts remain eligible.
            old = prev['target_day'] < int(z['cut']) + SPAN
            same = np.searchsorted(z['row'], prev['row'][old])
            for k in ('row', 'y', 'target_day'):
                assert np.array_equal(prev[k][old], z[k][same])
        info = summarize(t, d, j, z, last)
        path = dest/f'{d}{j}.npz'
        if not path.exists():
            tmp = path.with_suffix('.part.npz')
            np.savez(tmp, **z)
            tmp.replace(path)
        path.with_suffix('.json').write_text(json.dumps(info, indent=2))
        print(t, d, j, 'queries, covered, days', info['queries'], info['covered'],
              info['days_to_last_event'], flush=True)
        summary.append(info)
    return summary


if __name__ == '__main__':
    records = []
    for tag, ds in [('amazon', ('CDs_and_Vinyl', 'Movies_and_TV', 'Books')), ('douban', DOMAINS)]:
        for domain in ds:
            records.extend(build(tag, domain))
    (DEST/'summary.json').write_text(json.dumps(records, indent=2))
