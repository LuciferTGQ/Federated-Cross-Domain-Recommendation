"""Export the two existing chronological snapshots onto each t0 item index.

Run after bridge_forward.py. Only its pre-cut in-catalog CSR is read to recover
the complete Douban histories. j4 Amazon is an input feature frame for training,
not an evaluation with a catalog known at j4. Targets stay in original order.
"""
import json
from pathlib import Path
import numpy as np

BASE = Path('private/bridge/base')
FRAMES = Path('private/renew/frames')
PERSONAL = Path('private/personal/douban')
DOUBAN = Path('private/douban-seq')


def clipped(src, cut):
    before = src['day'] < cut
    offset = np.r_[0, np.cumsum(before,dtype='int64')][src['offset']]
    return dict(uid=src['uid'], offset=offset, day=src['day'][before], item=src['item'][before],
                cut=cut, n=int(src['n'])), before


def write(dest, z):
    cut = int(z['cut'])
    row, y, td = z['row'], z['y'], z['target_day']
    assert len(row) == len(np.unique(row)) and len(row) == len(y) == len(td)
    assert z['day'].max() < cut <= td.min()
    assert ((z['x'] < z['n']).sum(1) == z['length']).all()
    assert z['t'].max() < cut and z['length'].min() > 0
    target = np.full(len(z['uid']), -1, 'i')
    target[row] = y
    assert not np.any(np.repeat(target, np.diff(z['offset'])) == z['item'])
    tmp = dest.with_suffix('.part.npz')
    np.savez(tmp, **z)
    tmp.replace(dest)
    print(dest.name, 'users/events/queries/covered', len(z['uid']),len(z['item']),len(y),int((y>=0).sum()),flush=True)


def amazon(d):
    folder = BASE/'amazon'
    folder.mkdir(exist_ok=True, parents=True)
    out4, out5 = [folder/f'{d}{j}.npz' for j in (4,5)]
    if out4.exists() and out5.exists():
        return
    with np.load(FRAMES/'2018'/d/'data.npz') as f:
        t0 = dict(f)
    if not out5.exists():
        write(out5,t0)
    if out4.exists():
        return
    with np.load(FRAMES/'2017'/d/'data.npz') as old:
        assert np.array_equal(old['uid'],t0['uid'])
        frame, use = clipped(t0,int(old['cut']))
        frame.update(row=old['row'],target_day=old['target_day'],n0=t0['n0'])
        orig = old['y']
    cat = {key:k for k,key in enumerate((FRAMES/'2018'/d/'catalog').read_bytes().splitlines())}
    previous = (FRAMES/'2017'/d/'catalog').read_bytes().splitlines()
    mapping = np.asarray([cat[v] for v in previous],dtype='i')
    # Never turn an originally uncovered query into a positive by looking ahead.
    y = np.where(orig>=0,mapping[orig.clip(min=0)],-1)
    rep = t0['representative'][use]
    pos = np.flatnonzero(rep)
    ptr = np.searchsorted(pos,frame['offset'])
    length = np.minimum(np.diff(ptr),32).astype('i')
    r,c = np.nonzero(np.arange(32) < length[:,None])
    ix = pos[ptr[r+1]-length[r]+c]
    x = np.full((len(length),32),frame['n'],dtype='i')
    t = np.zeros_like(x)
    x[r,c] = frame['item'][ix]
    t[r,c] = frame['day'][ix]
    frame.update(representative=rep,x=x,t=t,length=length,y=y)
    write(out4,frame)


def target_dates(d,q,y):
    users = np.array([int(row.split()[0]) for row in (DOUBAN/d/'train_data.txt').read_bytes().splitlines()])
    items = np.load(DOUBAN/d/'items.npy')
    # Resolve the date of the original saved j5 label, never reselect the item.
    raw = np.load(Path('../FedHCDR-Douban/private')/(d+'.npy'),mmap_mode='r')
    table = np.full(max(raw[:,0].max(),users.max())+1,-1,dtype='i')
    table[users[q]] = np.arange(len(q))
    wanted = items[y]
    best = np.full(len(q),np.iinfo(np.int32).max,dtype='i')
    for start in range(0,len(raw),500000):
        a = raw[start:start+500000]
        ix = table[a[:,0]]
        ok = (ix>=0)&(a[:,1]==wanted[ix])&(a[:,2]>=3)
        np.minimum.at(best,ix[ok],a[ok,3]//86400+1)
    assert (best<17167).all()
    return best


def douban(d):
    folder = BASE/'douban'
    folder.mkdir(exist_ok=True, parents=True)
    with np.load(BASE.parent/'forward'/'douban'/f'{d}.npz') as f:
        src = {k:f[k] for k in ('uid','offset','day','item','n')}
    for j,cut in [(4,16436),(5,16801)]:
        dest = folder/f'{d}{j}.npz'
        if dest.exists():
            continue
        z,_ = clipped(src,cut)
        with np.load(PERSONAL/f'{d}{j}'/'q.npz') as f:
            row, y, query = f['ids'], f['c'][:,0], f['x']
        if j == 5:
            with np.load(PERSONAL/f'{d}5'/'hist.npz') as f:
                assert np.array_equal(z['uid'],f['uid'])
                assert np.array_equal(row,f['q'])
                x,t = f['item'],f['date']
                t[x==z['n']] = 0
            td = target_dates(d,row,y)
        else:
            prefix = json.loads((Path('private/temporal_graph/route')/f'{d}_rolling.json').read_text())
            x = np.full((len(z['uid']),16),z['n'],dtype='i')
            t = np.zeros_like(x)
            for i,uid in enumerate(z['uid']):
                events = prefix[str(int(uid))]
                x[i,:len(events)],t[i,:len(events)] = zip(*events)
            dates = json.loads((DOUBAN/d/'test_days.json').read_text())
            td = np.asarray([r[-1] for r in dates],dtype='i')
            assert all(len(r)-1==int((x[k]<z['n']).sum()) and
                       np.array_equal(r[:-1],t[k,:len(r)-1]) for r,k in zip(dates,row))
        assert np.array_equal(x[row],query)
        r,c = np.where(x<z['n'])
        length = (x<z['n']).sum(1).astype('i')
        allrows = np.repeat(np.arange(len(x)),np.diff(z['offset']))
        # Douban marks representatives retained in the 16-day sequence.
        flags = np.isin(allrows*z['n']+z['item'],r*z['n']+x[r,c])
        assert np.array_equal(z['item'][flags],x[r,c])
        assert np.array_equal(z['day'][flags],t[r,c])
        z.update(x=x,t=t,length=length,representative=flags,row=row,y=y,target_day=td)
        write(dest,z)


if __name__ == '__main__':
    for d in ('Book','Movie','Music'):
        douban(d)
    for d in ('CDs_and_Vinyl','Movies_and_TV','Books'):
        amazon(d)
