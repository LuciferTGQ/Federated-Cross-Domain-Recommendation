"""One frozen-catalog roll at +90 days. Run from FedCDR-Compare, CPU only.

Keep the original training rows and aligned IDs. A query requires an observed,
covered previous target strictly before the roll and another eligible event on
or after it. Keep the first new target even if the catalog misses it.
"""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT = Path('private/bridge/forward')
AMAZON = Path('private/amazon-expanded')
DOUBAN = Path('private/douban-seq')
DOMAINS = ('Book', 'Movie', 'Music')  # fixed pt_later.py tie streams
SHIFT = 90


def save(tag, d, start, uid, n, times, items, rows, flags, old_rows, old_positive,
         old_days, new, width):
    cut = start + SHIFT
    order = np.lexsort((times, rows))
    day, item, rep = times[order], items[order], flags[order]
    offset = np.r_[0, np.cumsum(np.bincount(rows, minlength=len(uid)), dtype='int64')]
    assert day.max() < cut and (item >= 0).all() and (item < n).all()
    daily = np.flatnonzero(rep)
    ptr = np.searchsorted(daily, offset)
    length = np.minimum(width, np.diff(ptr)).astype('i')
    assert length.min() >= 1
    x = np.full((len(uid), width), n, dtype='i')
    t = np.zeros_like(x)
    r, c = np.where(np.arange(width) < length[:, None])
    take = daily[ptr[r+1]-length[r]+c]
    x[r, c] = item[take]
    t[r, c] = day[take]
    assert (np.diff(t, axis=1)[t[:, 1:] > 0] > 0).all()
    resolved = old_days < cut
    assert np.all(old_days >= start)
    # Verify the old covered outcome was actually incorporated into the prefix.
    prior = np.full(len(uid), -1, dtype='i')
    prior[old_rows[resolved]] = old_positive[resolved]
    assert (prior[rows] == items).sum() == resolved.sum()
    row = np.array(sorted(new), dtype='i')
    target_day, y = np.asarray([new[int(i)] for i in row], dtype='i').T
    assert (target_day >= cut).all() and (prior[row] >= 0).all()
    held = np.full(len(uid), -1, dtype='i')
    held[row] = y
    assert not np.any(held[rows] == items)
    data = dict(uid=uid, offset=offset, item=item, day=day, representative=rep,
                x=x, t=t, length=length, n=n, cut=cut, row=row, y=y, target_day=target_day)
    dest = ROOT / tag
    dest.mkdir(parents=True, exist_ok=True)
    tmp = dest / (d+'.part.npz')
    np.savez(tmp, **data)
    tmp.replace(dest / (d+'.npz'))
    info = dict(data=tag, domain=d, origin=start, cut=cut, date=str(np.datetime64('1970-01-01')+np.timedelta64(cut,'D')),
                users=len(uid), items=n, prefix_events=len(item), daily_retained=len(take),
                previous_covered=len(old_rows), resolved_before_cut=int(resolved.sum()),
                no_new_action=int(resolved.sum()-len(row)), queries=len(row), covered=int((y>=0).sum()),
                uncovered=int((y<0).sum()), coverage=float((y>=0).mean()), max_target_day=int(target_day.max()))
    (dest / (d+'.json')).write_text(json.dumps(info, indent=2))
    print(tag,d,'previous/resolved/new/covered', len(old_rows), int(resolved.sum()), len(y), info['covered'],flush=True)
    return info


def amazon(d):
    home = Path('private/renew/frames/2018') / d
    with np.load(home/'data.npz') as a:
        uid = a['uid']
        start = int(a['cut'])
        old = a['y'] >= 0
        q, pos, td = a['row'][old], a['y'][old], a['target_day'][old]
        rows = np.repeat(np.arange(len(uid), dtype='i'), np.diff(a['offset']))
        events, days, rep = a['item'], a['day'], a['representative']
    cut = start + SHIFT
    cat = {v:i for i,v in enumerate((home/'catalog').read_bytes().splitlines())}
    users = (AMAZON/'uids').read_bytes().splitlines()
    index = {users[g]:i for i,g in enumerate(uid)}
    ready = set(q[td < cut])
    prefix = []
    new = {}
    with (AMAZON/d/'eligible.tsv').open('rb') as src:
        for raw in src:
            user, seq = raw.rstrip().split(b'\t')
            r = index.get(user)
            if r is None:
                continue
            # eligible.tsv already retains first user-item occurrences only.
            # Select the representative before applying the frozen catalog.
            left = []
            next_event = None
            for token in seq.split():
                code, stamp = token.rsplit(b':', 1)
                when = int(stamp)
                if when < start or (when >= cut and r not in ready):
                    continue
                e = (when, hashlib.sha256(b'42/'+user+b'/'+code).digest(), code)
                if when < cut:
                    left.append(e)
                elif next_event is None or e < next_event:
                    next_event = e
            prev = -1
            for when, _, code in sorted(left):
                if code in cat:
                    prefix.append((r,when,cat[code],when != prev))
                prev = when
            if next_event is not None:
                new[r] = (next_event[0], cat.get(next_event[2], -1))
    r, day, item, flag = np.asarray(prefix, dtype='i').T
    return save('amazon',d,start,uid,len(cat),np.r_[days,day],np.r_[events,item],
                np.r_[rows,r],np.r_[rep,flag.astype(bool)],q,pos,td,new,32)


def douban(d):
    start, stop = 16801, 17167
    cut = start + SHIFT
    h = Path('private/personal/douban')/(d+'5')/'hist.npz'
    with np.load(h) as a:
        uid, q, pos = a['uid'], a['q'], a['c'][:,0]
        xx, tt = a['item'], a['date']
    people = np.array([int(line.split()[0]) for line in (DOUBAN/d/'train_data.txt').read_bytes().splitlines()])
    catalog = np.load(DOUBAN/d/'items.npy')
    n = len(catalog)
    assert len(people) == len(uid)
    # Match pt_later's implicit labels, day convention, pre-2014 support and
    # tie ordering. Assign random ties to the same full eligible event stream.
    a = np.load(Path('../FedHCDR-Douban/private')/(d+'.npy'), mmap_mode='r')
    a = a[a[:,2] >= 3]
    a[:,3] = a[:,3]//86400 + 1
    a = a[a[:,3] < stop]
    a = a[np.lexsort((a[:,3], a[:,1], a[:,0]))]
    a = a[np.r_[True,(np.diff(a[:,:2],axis=0)!=0).any(1)]]
    counts = np.bincount(a[a[:,3] < 16071,1], minlength=a[:,1].max()+1)
    assert (counts[catalog] >= 10).all()
    user = np.full(max(people.max(),a[:,0].max())+1,-1,'i')
    user[people] = np.arange(len(uid))
    item = np.full(max(catalog.max(),a[:,1].max())+1,-1,'i')
    item[catalog] = np.arange(n)
    # Full in-catalog prefix, including simultaneous events, for seen masking.
    old = a[(a[:,3] < cut)&(user[a[:,0]] >= 0)&(item[a[:,1]] >= 0)]
    rows, days, items = user[old[:,0]], old[:,3], item[old[:,1]]
    del old
    z = a[(counts[a[:,1]] >= 10)&(a[:,3] >= 16436)]
    del a
    tie = np.random.default_rng(4200+10*DOMAINS.index(d)+2).random(len(z))
    z = z[np.lexsort((tie,z[:,3],z[:,0]))]
    z = z[np.r_[True,(np.diff(z[:,[0,3]],axis=0)!=0).any(1)]]
    z = z[(user[z[:,0]] >= 0)&(z[:,3] >= start)]
    r, v, date = user[z[:,0]], item[z[:,1]], z[:,3]
    # Verify the old event against the original cache before looking at followups.
    ix = np.flatnonzero(np.r_[True, np.diff(r)!=0])
    previous = np.full(len(uid),-1,'i')
    previous[r[ix]] = ix
    assert (previous[q]>=0).all() and np.array_equal(v[previous[q]],pos)
    td = date[previous[q]]
    # Keep the exact old last-16 daily representatives. Graph edges also
    # include older events that never enter this bounded sequence.
    rr, cc = np.where(xx<n)
    assert (tt[rr,cc] < start).all()
    extra = (date<cut)&(v>=0)
    codes = np.r_[rr*n+xx[rr,cc],r[extra].astype('int64')*n+v[extra]]
    flags = np.isin(rows.astype('int64')*n+items,codes)
    assert int(flags.sum()) == len(codes)
    ready = np.zeros(len(uid),bool)
    ready[q[td<cut]] = True
    new = {}
    for k in np.flatnonzero(ready[r]&(date>=cut)):
        new.setdefault(int(r[k]),(int(date[k]),int(v[k])))
    return save('douban',d,start,uid,n,days,items,rows,flags,q,pos,td,new,16)


def main():
    report = [amazon(d) for d in ('CDs_and_Vinyl','Movies_and_TV','Books')]
    report.extend(douban(d) for d in DOMAINS)
    (ROOT/'summary.json').write_text(json.dumps(report,indent=2))

if __name__ == '__main__':
    main()
