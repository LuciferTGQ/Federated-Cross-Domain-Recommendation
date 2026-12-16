"""Read the unified DGRec release. Keep identifiers under private/ only."""
import hashlib, json, tarfile, urllib.request
from pathlib import Path
import numpy as np
from itertools import combinations

P = Path("private")
DOM = ("Book","Movie","Music")
URL = 'https://dl.dropboxusercontent.com/s/u2ejjezjk08lz1o/Douban.tar.gz'
SHA = '8c2106750f457c8770d125718041f518ab088b6f8696c21c5e1764d85ff6a993'

def main():
    P.mkdir(exist_ok=True)
    f = P/'Douban.tar.gz'
    if not f.exists():
        urllib.request.urlretrieve(URL, f)
    assert hashlib.sha256(f.read_bytes()).hexdigest() == SHA
    info = dict(url=URL,sha256=SHA,raw={},alignment={})
    dates, sets = {}, {}
    with tarfile.open(f) as tar:
        for d in DOM:
            name = d.lower()
            fh = tar.extractfile(f'Douban/{name}/douban_{name}.tsv')
            assert fh.readline().strip().split() == [b'UserId',b'ItemId',b'Rating',b'Timestamp']
            x = np.loadtxt(fh, dtype=np.float64).astype(np.int32)
            np.save(P/(d+'.npy'),x)
            u,i,r,t = x.T
            ids = np.unique(u)
            sets[d] = set(ids.tolist())
            dates[d] = np.unique(u.astype(np.int64)*100000 + t//86400)
            info['raw'][d] = dict(users=len(ids),items=len(np.unique(i)),rows=len(u),ratings={str(a):int(b) for a,b in zip(*np.unique(r,return_counts=True))})
            print(d, info['raw'][d],flush=True)
    ids = np.array(sorted(set.intersection(*sets.values())), dtype=np.int64)
    print('all',len(ids),flush=True)
    info['common_users'] = len(ids)
    for d in DOM:
        z = dates[d]
        dates[d] = z[np.isin(z//100000,ids)]
    for a,b in combinations(DOM,2):
        x,y = dates[a], dates[b]
        def same(z):
            return len(np.unique(np.intersect1d(x,z,assume_unique=True)//100000))
        null = np.random.default_rng(42).permutation(ids)[np.searchsorted(ids,y//100000)]*100000 + y%100000
        info['alignment'][a+'-'+b] = dict(same_day_users=same(y),shuffled=same(null))
    print(info['alignment'])
    Path('source_stats.json').write_text(json.dumps(info,indent=2))
if __name__ == '__main__':
    main()
