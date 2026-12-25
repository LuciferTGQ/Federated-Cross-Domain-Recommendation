"""Prefix-only neighbor messages for rolling Amazon sequences; two CPU threads suffice.

From the repository root: python temporal_graph/renew_votes.py 2017 2018 2016
The source only returns neighbor identities and weights on aligned users. The
receiver converts these to local item votes. No target is used except to index
the subset whose first item is in the contemporaneous catalog.
"""
import gc
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
from relation_edges import kernel, shuffled

root = Path('private/renew')
domains = ['CDs_and_Vinyl','Books','Movies_and_TV']


def frame(year, d):
    with np.load(root/'frames'/str(year)/d/'data.npz') as f:
        n, uid = int(f['n']), f['uid']
        assert np.max(f['day']) < int(f['cut']) <= np.min(f['target_day'])
        h = sp.csr_matrix((np.ones(len(f['item']), dtype='f'), f['item'], f['offset']),
                          shape=(len(uid), n))
        h.sort_indices()
        q = np.flatnonzero(f['y'] >= 0)
        rows = f['row'][q]
        return SimpleNamespace(h=h, uid=uid, q=q, rows=rows, x=f['x'][rows])


def matched_shuffle(length, seed):
    # Keep exact counts when at least two source users have that count.
    # Assign rare singleton counts to the nearest repeated count, then derange.
    counts, ix, freq = np.unique(length, return_inverse=True, return_counts=True)
    anchors = counts[freq >= 2]
    if not len(anchors):
        return shuffled(np.zeros_like(length), np.random.default_rng(seed))
    hi = np.searchsorted(anchors, counts).clip(0, len(anchors)-1)
    lo = np.maximum(0, hi-1)
    nearest = np.where(abs(counts-anchors[lo]) <= abs(counts-anchors[hi]), lo, hi)
    return shuffled(nearest[ix], np.random.default_rng(seed))


def cast(S, T, ix, x):
    # Background follows the in-degree distribution over ALL aligned users.
    # This is recomputed after permuting both axes, before selecting queries.
    mass = S.sum(0).A1
    pi = np.asarray(T.T @ mass).ravel() / max(1.e-8, float(mass.sum()))
    use = np.flatnonzero(ix >= 0)
    A = sp.csr_matrix((np.ones(len(use),'f'), (use, ix[use])),
                      shape=(len(ix), S.shape[0])) @ S
    conf = A.sum(1).A1
    eff = conf**2 / (A.multiply(A).sum(1).A1 + 1.e-8)
    votes = []
    for i in range(0,len(x),512):
        sl = slice(i,i+512)
        V = (A[sl] @ T).tocsr()
        V.sum_duplicates()
        b = np.repeat(conf[sl], np.diff(V.indptr))*pi[V.indices]
        V.data = np.log1p(V.data/(.001+b)).astype('f')
        votes.append(V)
    V = sp.vstack(votes, format='csr')
    # Centering of the item votes is deferred to ranking. Agreement is
    # already centered and is computed on causal prefix representatives only.
    ok = x < T.shape[1]
    col = x.clip(max=T.shape[1]-1)
    prev = np.asarray(V[np.repeat(np.arange(len(x)),x.shape[1]), col.ravel()]).reshape(x.shape)
    background = conf[:,None]*pi[col]
    hist = (prev - np.log1p(background/(.001+background))) * ok
    length = ok.sum(1)
    weights = np.exp2(-np.maximum(0, length[:,None]-1-np.arange(x.shape[1]))/2)*ok
    agree = hist.sum(1)/length
    change = (hist*weights).sum(1)/weights.sum(1) - agree
    return dict(index=V.indices, values=V.data, offset=V.indptr, confidence=conf, pi=pi,
                eff=eff, active=ix>=0, agree=agree.astype('f'), change=change.astype('f'))


def receiver(year, d):
    # Each receiver reweights its own local events. No source timestamp is transmitted.
    with np.load(root/'frames'/str(year)/d/'data.npz') as z:
        weight=np.exp2(-(z['cut']-z['day'])/365.).astype('f')
        H=sp.csr_matrix((weight,z['item'],z['offset']),shape=(len(z['uid']),int(z['n'])))
    H.sort_indices()
    return H

def build(year, fresh=False):
    start = time.perf_counter()
    state = {d:frame(year,d) for d in domains}
    for di,d in enumerate(domains):
        folder = root/('fresh' if fresh else 'votes')/str(year)/d
        folder.mkdir(exist_ok=True,parents=True)
        dest = state[d]
        history=receiver(year,d) if fresh else dest.h
        for k,s in enumerate(v for v in domains if v != d):
            todo = [mode for mode in ('real','swap') if not (folder/f'{k}_{mode}.npz').exists()]
            if not todo:
                continue
            src = state[s]
            _, a, b = np.intersect1d(dest.uid, src.uid, return_indices=True)
            inv = np.full(len(dest.uid), -1, 'i')
            inv[a] = np.arange(len(a))
            ix = inv[dest.rows]
            T = history[a]
            T = (sp.diags(1/T.sum(1).A1.clip(min=1)) @ T).tocsr()
            G = kernel(src.h,b)
            S = (sp.diags(1/(.12+G.sum(1).A1)) @ G).tocsr()
            del G
            seed = 517 + year*100 + di*10 + domains.index(s)
            length = np.diff(src.h.indptr)[b]
            perm = matched_shuffle(length, seed)
            for mode in todo:
                wrong = mode == 'swap'
                W = S[perm][:,perm].tocsr() if wrong else S
                rec = cast(W, T, ix, dest.x)
                moved = (ix>=0) & (perm[ix]!=ix) & wrong
                path = folder/f'{k}_{mode}.npz'
                tmp = path.with_suffix('.tmp.npz')
                np.savez(tmp, q=dest.q, moved=moved, source=s, aligned=len(a), swap_seed=seed,
                         same_length=int((length==length[perm]).sum()), **rec)
                tmp.replace(path)
                print(year,d,s,mode,'shared',len(a),'active',int(rec['active'].sum()),
                      'support',int((rec['confidence']>0).sum()),'moved',int(moved.sum()),
                      'nnz',len(rec['values']),'sec',round(time.perf_counter()-start,1),flush=True)
                del rec,W
            del S,T
            gc.collect()


if __name__ == '__main__':
    for arg in sys.argv[1:] or ('2017','2018','2016'):
        build(int(arg))
