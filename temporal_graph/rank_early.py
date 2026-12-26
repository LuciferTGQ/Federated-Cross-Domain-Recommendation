"""Backtest three 90-day intervals with the January 2017 Amazon catalog.
Only the original prefix, row and catalog maps, and events dated within the
first 360 days of 2017 are used. No requirement on activity before a query.
"""
from pathlib import Path
import hashlib
import json

import numpy as np

from rank_quarters import AMAZON, DEST, SPAN, extend, summarize, targets

BASE = Path('private/renew/frames/2017')
DOMAINS = ('CDs_and_Vinyl', 'Movies_and_TV', 'Books')
PERIODS = (41, 42, 43)


def events(domain, prefix):
    start = int(prefix['cut'])
    assert start == 17167
    catalog = (BASE/domain/'catalog').read_bytes().splitlines()
    assert len(catalog) == int(prefix['n'])
    items = {v:k for k, v in enumerate(catalog)}
    users = (AMAZON/'uids').read_bytes().splitlines()
    idx = {users[v]:k for k, v in enumerate(prefix['uid'])}
    batch = []
    with (AMAZON/domain/'eligible.tsv').open('rb') as f:
        for line in f:
            user, seq = line.rstrip().split(b'\t')
            row = idx.get(user)
            if row is None:
                continue
            selected = []
            for token in seq.split():
                code, day = token.rsplit(b':', 1)
                day = int(day)
                if start <= day < start+4*SPAN:
                    tie = hashlib.sha256(b'42/'+user+b'/'+code).digest()
                    selected.append((day, tie, code))
            last = -1
            for day, _, code in sorted(selected):
                batch.append((row, day, items.get(code, -1), day != last))
                last = day
    return np.asarray(batch, dtype='i').T


def build(domain):
    dest = DEST/'amazon'
    dest.mkdir(parents=True, exist_ok=True)
    with np.load(BASE/domain/'data.npz') as f:
        prev = {k:f[k] for k in ('uid', 'offset', 'item', 'day', 'representative',
                                  'cut', 'n', 'x', 't', 'length')}
    batch = events(domain, prev)
    records = []
    for period in PERIODS:
        path = dest/f'{domain}{period}.npz'
        if path.exists():
            with np.load(path) as f:
                prev = dict(f)
        else:
            # extend() appends prefix rows, so pass only this new 90-day segment.
            start = int(prev['cut'])
            add = (batch[1] >= start) & (batch[1] < start+SPAN)
            prev = targets(extend(prev, *batch[:, add]), *batch)
            tmp = path.with_suffix('.part.npz')
            np.savez(tmp, **prev)
            tmp.replace(path)
        end = int(prev['cut']) + SPAN
        last = int(batch[1, batch[1] < end].max())
        rec = summarize('amazon', domain, period, prev, last)
        records.append(rec)
        print(domain, period, rec['date'], rec['covered'], rec['queries'], flush=True)
    return records


if __name__ == '__main__':
    summary = [entry for domain in DOMAINS for entry in build(domain)]
    (DEST/'early.json').write_text(json.dumps(summary, indent=2))
