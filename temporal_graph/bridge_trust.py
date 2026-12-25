"""Transfer the frozen temporal-trust rules onto the bridge local slates.

The *long* vote always uses exactly the sparse peer graph consumed by the
encoder. For the old Douban gate, retain the additional historical information
it used to calibrate long votes (decayed prefix support and activity profiles).
Neither target identity nor its membership in the local top 128 selects a gate.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import scipy.sparse as sp
from scipy.special import expit

import bridge_edges as ed
from renew_votes import cast, matched_shuffle
from shift_style import profile
from shift_peers import recent, rows_to_votes
from trust_confirm import duel, decision, replace, switch, logits

dest = ed.root / 'trust'
old = Path('private/trust/confirm')


def style(z):
    r = np.repeat(np.arange(len(z['uid'])), np.diff(z['offset']))
    return profile(len(z['uid']), int(z['n']), r, z['item'], z['day'], int(z['cut']))


def decayed(z):
    # The older Douban head averages a short- and a long-graph statistic.
    w = .25 + .75 * np.exp2((z['day'].astype(float) - int(z['cut'])) / 365.)
    return sp.csr_matrix((w.astype('f'), z['item'].copy(), z['offset'].copy()),
                         shape=(len(z['uid']), int(z['n'])))


def normalized(h):
    return (sp.diags(1. / h.sum(1).A1.clip(min=1)) @ h).tocsr()


def douban_short(z, src, rows, x, a, b, ix, perm):
    # Mirror the two-axis shuffle of bridge_edges on the short graph too.
    used = np.flatnonzero(ix >= 0)
    u = ix[used]
    need = np.unique(np.r_[u, perm[u]])
    Q = recent(decayed(src), need, b, None, 'remote')
    R = sp.csr_matrix((np.ones(len(need), 'f'), (need, np.arange(len(need)))),
                      shape=(len(a), len(need)))
    K = (R @ Q).tocsr()
    P = normalized(decayed(z))[a]
    prior = P.mean(0).A1
    assign = sp.csr_matrix((np.ones(len(used), 'f'), (used, u)), shape=(len(rows), len(a)))
    for W in (K, K[perm][:, perm]):
        A = (assign @ W).tocsr()
        yield rows_to_votes(A, P, prior, dict(x=x), A.sum(1).A1)


def columns(t, d, j, k, z, rows, T, own):
    src_name = [s for s in ed.domains[t] if s != d][k]
    src = ed.load(t, src_name, j)
    _, a, b = np.intersect1d(z['uid'], src['uid'], return_indices=True)
    inv = np.full(len(z['uid']), -1)
    inv[a] = np.arange(len(a))
    ix = inv[rows]
    active = ix >= 0
    x = z['x'][rows]
    if t == 'douban':
        gap = z['cut'] - z['t'][rows, z['length'][rows] - 1]
        seed = 15233 + 100 * j + 10 * ed.domains[t].index(d) + k
        perm = matched_shuffle(np.diff(src['offset'])[b], seed)
        short = douban_short(z, src, rows, x, a, b, ix, perm)
        neighbor = style(src)
        own_style = own['style'][rows]
        taste = own_style[:, 3:6] + .5 * own_style[:, 6:9]
    else:
        gap = z['cut'] - z['day'][z['offset'][rows + 1] - 1]
    assert gap.min() > 0
    for kind in ('real', 'wrong'):
        E = sp.load_npz(ed.directory(t, d, j) / f'{kind}{k}.npz')
        v = cast(E, T, rows, x)
        header = np.column_stack([v['confidence'] - .5, .5*np.log1p(v['eff']) - 1,
                                  np.tanh(2*v['agree']), np.tanh(2*v['change'])])
        if t == 'amazon':
            feat = np.column_stack([header, .5 - np.exp2(-gap/180.)])
        else:
            # Frozen Douban quality descriptor from shift_gate and cover_risk.
            m = next(short)
            idx = b[perm[ix] if kind == 'wrong' else ix]
            c = neighbor['confidence'][idx]
            reliability = np.sqrt(c/(c+2)) * active
            st = neighbor['style'][idx] * active[:, None]
            compat = 1. / (1. + .25 * ((taste-st[:, 3:6]-.5*st[:, 6:9])**2).mean(1))
            mass = .5*(header[:, 0] + m['confidence'] - .5)
            long_eff = np.log1p(np.maximum(0., header[:, 1].clip(-3, 3)+1))-.5
            effective = .5*(long_eff+.5*np.log1p(m['eff'])-1)
            agree = .5*(header[:, 2]+np.tanh(2*m['agree']))
            change = .5*(header[:, 3]+np.tanh(2*m['change']))
            feat = np.column_stack([mass, effective, agree, reliability-.5, change,
                                    compat*active-.5, (1-np.exp2(-gap/180.))*active-.5])
        yield kind, dict(name=src_name, features=feat, active=active,
                         **{r:v[r] for r in ['values','index','offset','confidence','pi']})


def cache(t,d,j):
    folder = dest / 'cache' / t / d / str(j)
    folder.mkdir(parents=True,exist_ok=True)
    z = ed.load(t,d,j)
    rows = z['row'][z['y'] >= 0]
    T = normalized(ed.matrix(z))
    own = style(z) if t == 'douban' else None
    for k in range(2):
        if all((folder/f'{key}{k}.npz').exists() for key in ('real','wrong')):
            continue
        for key, pack in columns(t,d,j,k,z,rows,T,own):
            tmp = folder/f'{key}{k}.tmp.npz'
            np.savez(tmp, **pack)
            tmp.replace(folder/f'{key}{k}.npz')
    return folder, z['uid'][rows], z['y'][z['y']>=0], int(z['n'])


def gate(t, d, s, order):
    if t == 'amazon':
        src = Path('private/renew/rank') if s == 42 else Path('private/credit/rank') / str(s)
        cfg = json.loads((src/f'{d}_gate.json').read_text())
        assert list(cfg['source']) == order
        return np.array(cfg['gate']['params'])
    path = Path('private/coverage/head/douban') / f'{d}{s}_risks.json'
    return np.array(json.loads(path.read_text())['long']['params'])


def evaluate(t,d,j,pending):
    folder, uid, truth, n = cache(t,d,j)
    if not pending:
        return
    for kind in ('real','wrong'):
        votes = {}
        for k in (0,1):
            with np.load(folder/f'{kind}{k}.npz') as v:
                W = sp.csr_matrix((v['values'],v['index'],v['offset']),shape=(len(uid),n))
                votes[str(v['name'])] = NS(W=W, mass=v['confidence'],pi=v['pi'],
                                           X=v['features'],active=v['active'])
        for s, inp, out in pending:
            # bridge_edges and the frozen Amazon gate use different source orders.
            with np.load(Path('private/credit/cache')/t/str(s)/f'{d}5.npz') as v:
                order = list(v['names'])
            assert set(order) == set(votes)
            params = gate(t,d,s,order)
            frozen = json.loads((old/f'{t}_{d}_{s}_5.json').read_text())
            with np.load(inp) as z:
                assert np.array_equal(z['uid'],uid)
                local = z['local']
                scores = z['scores'].astype(float)
                idx = np.lexsort((z['col'],-scores),axis=1)
                col = np.take_along_axis(z['col'],idx,axis=1)
                scores = np.take_along_axis(scores,idx,axis=1)
            y = np.where((col==truth[:,None]).any(1),(col==truth[:,None]).argmax(1),-1)
            assert np.array_equal(y>=0,local<=col.shape[1])
            feat = np.stack([votes[name].X for name in order],1)
            X = np.concatenate([np.broadcast_to(np.eye(2),(len(uid),2,2)),feat],axis=2)
            g = .65*expit(X@params-1.5)*np.column_stack([votes[name].active for name in order])
            A = np.empty((*col.shape,2))
            rr = np.repeat(np.arange(len(uid)),col.shape[1])
            for k,name in enumerate(order):
                v = votes[name]
                obs = np.asarray(v.W[rr,col.ravel()]).reshape(col.shape)
                bg = v.mass[:,None]*v.pi[col]
                A[:,:,k] = g[:,k,None]*(obs-np.log1p(bg/(.001+bg)))
            p = NS(base=local,z=scores,A=A,col=col,y=y,feature=X)
            r,W,v,_ = duel(p)
            full,lock = switch(p)
            def corrected(rule):
                L = logits(t,p,rule,frozen['models'][rule])
                go = decision(L,r,W,v,frozen['q'])
                return replace(lock,full,r,go)
            tmp = out.with_suffix('.tmp.npz')
            if kind == 'real':
                out.parent.mkdir(parents=True,exist_ok=True)
                np.savez(tmp, long=full, threshold=replace(lock,full,r,v>frozen['q']),
                         prefix=corrected('prefix'),support=corrected('support'))
            else:
                with np.load(tmp) as f:arr = dict(f)
                np.savez(tmp,**arr,wrong=corrected('prefix'))
                tmp.replace(out)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--data',nargs='+',choices=list(ed.domains),default=list(ed.domains))
    cli.add_argument('--period',type=int,nargs='+',choices=(5,6),default=[5,6])
    cli.add_argument('--ready',action='store_true',help='skip missing rank inputs')
    cli.add_argument('--prepare',action='store_true',help='cache prefix votes without scoring')
    args=cli.parse_args()
    for t in args.data:
        for d in ed.domains[t]:
            for j in args.period:
                jobs=[]
                if not args.prepare:
                    for s in ed.seeds:
                        inp=ed.root/'rank'/t/d/str(s)/f'{j}.npz'
                        out=dest/t/d/str(s)/f'{j}.npz'
                        if out.exists():continue
                        if inp.exists():jobs.append((s,inp,out))
                        elif not args.ready:raise FileNotFoundError(inp)
                if jobs or args.prepare:
                    evaluate(t,d,j,jobs)
                    print(t,d,j,'cached' if args.prepare else len(jobs),flush=True)

if __name__=='__main__':main()
