"""Quarterly long-history messages on any local candidate slate.

The old gate uses the domain order recorded at the training origin. Query rows
control storage, never the peer kernel or its background item distribution.
"""
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.special import expit

import bridge_edges as ed
import bridge_trust as tr
from relation_edges import kernel
from renew_votes import cast, matched_shuffle

root = Path('private/rank')


def _graphs(t, d, j, k, name, z, src, a, b, perm):
    # At +90 days bridge used fewer queries, but the sender formed its graph
    # over the entire prefix population. Reuse it only for identical inputs.
    prior = ed.directory(t, d, j)
    if j == 6 and (prior/'done.json').exists():
        home = ed.root/'forward'/t
        with np.load(home/f'{name}.npz') as old, np.load(home/f'{d}.npz') as dst:
            same = np.array_equal(z['uid'], dst['uid']) and all(
                np.array_equal(src[key], old[key]) for key in ('cut', 'uid', 'item', 'offset', 'n'))
        if same:
            for mode in ('real', 'wrong'):
                yield mode, sp.load_npz(prior/f'{mode}{k}.npz')
            return

    K = kernel(ed.matrix(src), b)
    K = (sp.diags(1/(.12 + K.sum(1).A1)) @ K).tocsr()
    P = sp.csr_matrix((np.ones(len(a), 'f'), (a, np.arange(len(a)))),
                      shape=(len(z['uid']), len(a)))
    for mode, S in [('real', K), ('wrong', K[perm][:, perm])]:
        E = (P @ S @ P.T).tocsr().astype('f')
        E.eliminate_zeros()
        E.sort_indices()
        if j>=40:
            output=root/'kernels'/t/f'{d}{j}'
            output.mkdir(exist_ok=True,parents=True)
            sp.save_npz(output/f'{mode}{k}.npz',E,compressed=False)
        yield mode, E


def _write_pair(t, d, j, k, name, z, rows, T, own, folder):
    with np.load(root/'frames'/t/f'{name}{j}.npz') as data:
        src = {key: data[key] for key in ('uid', 'offset', 'n', 'item', 'day', 'cut')}
    assert src['cut'] == z['cut'] and src['day'].max() < z['cut']
    _, a, b = np.intersect1d(z['uid'], src['uid'], return_indices=True)
    index = np.full(len(z['uid']), -1)
    index[a] = np.arange(len(a))
    ix = index[rows]
    active = ix >= 0
    x = z['x'][rows]
    seed = 15233 + 100*j + 10*ed.domains[t].index(d) + k
    perm = matched_shuffle(np.diff(src['offset'])[b], seed)
    if t == 'douban':
        gap = z['cut'] - z['t'][rows, z['length'][rows]-1]
        short = tr.douban_short(z, src, rows, x, a, b, ix, perm)
        neighbor = tr.style(src)
        taste = own['style'][rows, 3:6] + .5*own['style'][rows, 6:9]
    else:
        gap = z['cut'] - z['day'][z['offset'][rows+1]-1]
    assert np.all(gap > 0)

    for mode, graph in _graphs(t, d, j, k, name, z, src, a, b, perm):
        v = cast(graph, T, rows, x)
        header = np.column_stack([v['confidence']-.5, .5*np.log1p(v['eff'])-1,
                                  np.tanh(2*v['agree']), np.tanh(2*v['change'])])
        if t == 'amazon':
            features = np.column_stack([header, .5-np.exp2(-gap/180.)])
        else:
            # Preserve the nested effective-count transform of bridge_trust.
            # Only quality features mix recent and long support. Votes stay long.
            m = next(short)
            ids = ix.clip(min=0)
            idx = b[perm[ids] if mode == 'wrong' else ids]
            c = neighbor['confidence'][idx]
            reliability = np.sqrt(c/(c+2))*active
            style = neighbor['style'][idx]*active[:, None]
            compat = 1/(1+.25*((taste-style[:, 3:6]-.5*style[:, 6:9])**2).mean(1))
            mass = .5*(header[:, 0]+m['confidence']-.5)
            long_eff = np.log1p(np.maximum(0., header[:, 1].clip(-3, 3)+1))-.5
            effective = .5*(long_eff+.5*np.log1p(m['eff'])-1)
            agree = .5*(header[:, 2]+np.tanh(2*m['agree']))
            change = .5*(header[:, 3]+np.tanh(2*m['change']))
            features = np.column_stack([mass, effective, agree, reliability-.5, change,
                                        compat*active-.5, (1-np.exp2(-gap/180.))*active-.5])
            del m
        path = folder/f'{mode}_{name}.npz'
        tmp = path.with_suffix('.tmp.npz')
        np.savez(tmp, uid=z['uid'][rows], features=features, active=active,
                 **{key:v[key] for key in ('values', 'index', 'offset', 'confidence', 'pi')})
        tmp.replace(path)
        del v


class Panel:
    def __init__(self, t, d, folder, n, uid):
        self.t, self.d, self.folder, self.n, self.uid = t, d, folder, n, uid
        self.j = int(folder.name)

    def get(self, s, cols, wrong=False):
        with np.load(Path('private/credit/cache')/self.t/str(s)/f'{self.d}{4 if self.j>=40 else 5}.npz') as f:
            order = list(f['names'])
        params = tr.gate(self.t, self.d, s, order)
        mode = 'wrong' if wrong else 'real'
        count, width = cols.shape
        rr = np.repeat(np.arange(count), width)
        features = np.empty((count, 2, len(params)))
        active = np.empty((count, 2), bool)
        votes = np.empty((count, width, 2))
        for k, name in enumerate(order):
            with np.load(self.folder/f'{mode}_{name}.npz') as v:
                assert np.array_equal(self.uid, v['uid'])
                W = sp.csr_matrix((v['values'], v['index'], v['offset']), shape=(count, self.n))
                bg = v['confidence'][:, None]*v['pi'][cols]
                obs = np.asarray(W[rr, cols.ravel()]).reshape(cols.shape)
                votes[:, :, k] = obs - np.log1p(bg/(.001+bg))
                features[:, k, :2] = np.eye(2)[k]
                features[:, k, 2:] = v['features']
                active[:, k] = v['active']
                del W
        gate = .65*expit(features@params-1.5)*active
        votes *= gate[:, None, :]
        return votes, features, gate


def make(t, d, j, z, rows):
    rows = np.asarray(rows)
    uid = z['uid'][rows]
    folder = root/'source'/t/d/str(j)
    folder.mkdir(parents=True, exist_ok=True)
    assert z['day'].max() < z['cut']
    T = None
    for k, name in enumerate(s for s in ed.domains[t] if s != d):
        for mode in ('real', 'wrong'):
            path = folder/f'{mode}_{name}.npz'
            if not path.exists():
                break
            with np.load(path) as data:
                if not np.array_equal(uid, data['uid']):
                    break
        else:
            continue
        if T is None:
            T = tr.normalized(ed.matrix(z))
            own = tr.style(z) if t == 'douban' else None
        _write_pair(t, d, j, k, name, z, rows, T, own, folder)
    return Panel(t, d, folder, int(z['n']), uid)
