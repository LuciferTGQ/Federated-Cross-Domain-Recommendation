"""Build independent as-of Amazon frames. Run from FedCDR-Compare.

2016 fits calibration only. 2017 and 2018 preserve cover_roll's target order.
x is padded on the right with n; t with zero. Complete prefix CSR includes
simultaneous events, which have no order within a day. Only representatives
chosen before catalog filtering may be used for sequence transitions.
"""
from pathlib import Path
from collections import Counter
import hashlib
import json
import sys
import numpy as np

base=Path('private/amazon-expanded')
roll=Path('private/coverage/rolling')
out=Path('private/renew/frames')
ds=('CDs_and_Vinyl','Books','Movies_and_TV')
cuts={2016:16801,2017:17167,2018:17532}

def build_valid(d):
    # Original account ordering and original leading item IDs, known at end of 2015.
    users=(base/'uids').read_bytes().splitlines()
    uid=np.array([int(line.split(b'\t',1)[0]) for line in (base/d/'train_data.txt').read_bytes().splitlines()],'i')
    old=(base/d/'catalog').read_bytes().splitlines()
    active={users[g]:i for i,g in enumerate(uid)}
    cut=cuts[2016]
    history=[None]*len(uid)
    cnt=Counter()
    first=[]
    with (base/d/'eligible.tsv').open('rb') as f:
        for row in f:
            user,seq=row.rstrip().split(b'\t')
            if user not in active:continue
            rid=active[user];events=[];target=None
            for v in seq.split():
                item,t=v.rsplit(b':',1)
                t=int(t)
                if t>=cuts[2017]:continue
                # Same tie break and original first occurrence as cover_roll.
                e=(t,hashlib.sha256(b'42/'+user+b'/'+item).digest(),item)
                if t<cut:
                    events.append(e);cnt[item]+=1
                elif target is None or e<target:
                    target=e
            history[rid]=sorted(events)
            if target is not None:first.append((rid,target[0],target[2]))
    keep={i for i,v in cnt.items() if v>=3}
    assert set(old)<=keep
    catalog=old+sorted(keep.difference(old))
    lut={a:i for i,a in enumerate(catalog)}
    offsets=[0];days=[];items=[];flags=[]
    for events in history:
        prev=-1
        for t,_,a in events:
            if a in lut:
                days.append(t);items.append(lut[a]);flags.append(t!=prev)
            prev=t
        offsets.append(len(items))
    row,td,asin=zip(*sorted(first))
    meta=dict(uid=uid,offset=np.asarray(offsets,'int64'),item=np.array(items,'i'),
              day=np.array(days,'i'),representative=np.array(flags,bool),row=np.array(row,'i'),
              target_day=np.array(td,'i'),y=np.array([lut.get(a,-1) for a in asin],'i'))
    # Calibration targets already in the old catalog must be unchanged.
    old_y={int(line.split()[0]):int(line.split()[-1]) for line in (base/d/'valid_data.txt').read_bytes().splitlines()}
    same={int(uid[i]):int(y) for i,y in zip(row,meta['y']) if 0<=y<len(old)}
    assert old_y==same,(d,len(old_y),len(same))
    return catalog,len(old),meta

def load_test(d,year):
    home=roll/str(year)/d
    src=json.loads((home/'manifest.json').read_text())
    with np.load(home/'prefix.npz') as h,np.load(home/'targets.npz') as q:
        data=dict(h)
        data.update(row=q['row'],target_day=q['target_day'],y=q['item'])
        assert np.array_equal(data['uid'][data['row']],q['uid'])
    catalog=(home/'catalog').read_bytes().splitlines()
    return catalog,src['old_catalog'],data

def save(d,year):
    home=out/str(year)/d
    home.mkdir(parents=True,exist_ok=True)
    dest=home/'data.npz'
    if dest.is_file():return
    cat,n0,z=build_valid(d) if year==2016 else load_test(d,year)
    n=len(cat);cut=cuts[year];uid=z['uid']
    days=z['day'];items=z['item'];rep=z['representative'];ptr=z['offset']
    assert days.max()<cut<=z['target_day'].min()
    assert np.bincount(items,minlength=n).min()>=3
    # Find each account's last 32 representative days in linear time.
    daily=np.flatnonzero(rep)
    pos=np.searchsorted(daily,ptr)
    length=np.minimum(32,np.diff(pos)).astype('i')
    assert length.min()>=3
    x=np.full((len(uid),32),n,'i')
    t=np.zeros_like(x)
    r,c=np.where(np.arange(32)<length[:,None])
    pick=daily[pos[r+1]-length[r]+c]
    x[r,c]=items[pick];t[r,c]=days[pick]
    assert (np.diff(t,axis=1)[t[:,1:]>0]>0).all()
    q=z['row'];y=z['y'];valid=y>=0
    # Protect first-target evaluation, including items invisible in the abbreviated sequence.
    truth=np.full(len(uid),-1,'i');truth[q]=y
    assert not np.any(np.repeat(truth,np.diff(ptr))==items)
    trained=np.bincount(items[pick],minlength=n)
    meta=dict(year=year,cut=cut,domain=d,n=n,n0=n0,users=len(uid),prefix_pairs=len(items),
        daily32=len(pick),queries=len(q),covered=int(valid.sum()),old=int(((y<n0)&valid).sum()),
        missing_in_x=int((trained==0).sum()),covered_missing_in_x=int((trained[y[valid]]==0).sum()))
    z.update(x=x,t=t,length=length,n=n,n0=n0,cut=cut)
    (home/'catalog').write_bytes(b'\n'.join(cat))
    tmp=home/'data.tmp.npz'
    np.savez(tmp,**z)
    meta['sha256']=hashlib.sha256(tmp.read_bytes()).hexdigest()
    (home/'manifest.json').write_text(json.dumps(meta,indent=2))
    tmp.replace(dest)
    print(year,d,len(uid),n,len(q),valid.sum(),meta['covered_missing_in_x'],flush=True)

if __name__=='__main__':
    for year in (list(map(int,sys.argv[1:])) or [2017,2018,2016]):
        for d in ds:save(d,year)
