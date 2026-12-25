"""CPU prefix statistics following renew_history and renew_eval.
Rows index training accounts (not query positions). Callers mask seen items.
"""
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp


def make(z):
    """Build the sparse prefix operators using only past interactions."""
    n, users = int(z['n']), len(z['uid'])
    items = z['item']
    h = sp.csr_matrix((np.ones(len(items), 'f'), items.copy(), z['offset'].copy()),
                      shape=(users, n))
    h.sort_indices()
    count = h.sum(0).A1
    norm = np.maximum(count, 1) ** (-.5)
    norm[count == 0] = 0
    days = int(z['cut']) - z['day']
    age = np.full(n, 100000, 'i')
    np.minimum.at(age, items, days)

    def trend(half_life):
        mass = np.bincount(items, weights=np.exp2(-days / half_life), minlength=n)
        mean = mass.sum() / max(1., count.sum())
        if mean == 0:
            return mass, np.zeros(n)
        return mass, np.log((mass + 2 * mean) / (count + 2) / mean)

    decay, yearly = trend(365.)
    _, quarterly = trend(90.)
    features = np.stack([np.log1p(decay), yearly, quarterly - yearly, np.log1p(age)], 1).astype('f')

    x, t = z['x'], z['t']
    length = z['length'] if 'length' in z else (x < n).sum(1)
    distance = np.minimum(length, x.shape[1])[:, None] - 1 - np.arange(x.shape[1])
    i, j = np.where((distance >= 0) & (distance < 4) & (x < n))
    weights = np.exp2(-.5 * distance[i, j])
    weights /= np.bincount(i, weights=weights)[i]
    query = sp.csr_matrix((weights.astype('f'), (i, x[i, j])), shape=(users, n))

    path = sp.csr_matrix((n, n), dtype='f')
    for off in range(1, x.shape[1]):
        i, j = np.where(x[:, off:] < n)
        if not len(i):
            break
        src, dst = x[i, j], x[i, j + off]
        values = np.exp2(-.5 * (off - 1) - (int(z['cut']) - t[i, j + off]) / 365.)
        values *= norm[src]
        values *= norm[dst]
        path += sp.csr_matrix((values.astype('f'), (src, dst)), shape=(n, n))
    weighted = h.multiply(norm).tocsr()
    return SimpleNamespace(n=n, F=features, query=query, Z=weighted, tr=weighted.T.tocsr(), path=path)


def _blocks(model, rows):
    # Limit each dense scratch matrix to about 32 MiB, even on a large catalog.
    block = max(1, min(128, (8 * 1024**2) // model.n))
    for start in range(0, len(rows), block):
        sl = slice(start, start + block)
        q = model.query[rows[sl]]
        for k in (4, 5):
            v = ((q @ model.tr) @ model.Z if k == 4 else q @ model.path).toarray()
            v *= 100.
            np.log1p(v, out=v)
            yield sl, k, v


def get(model, rows, w):
    """Weighted statistical logits for a batch, before applying the history mask."""
    rows = np.asarray(rows, dtype=np.intp)
    w = np.asarray(w, dtype='f')
    out = np.empty((len(rows), model.n), dtype='f')
    out[:] = model.F @ w[:4]
    for sl, k, values in _blocks(model, rows):
        values *= w[k]
        out[sl] += values
    return out


def gather(model, rows, col):
    """Return unweighted [batch, candidates, 6] features in renew_eval order."""
    rows = np.asarray(rows, dtype=np.intp)
    col = np.asarray(col)
    out = np.empty((*col.shape, 6), dtype='f')
    for sl, k, values in _blocks(model, rows):
        if k == 4:
            out[sl, :, :4] = model.F[col[sl]]
        out[sl, :, k] = np.take_along_axis(values, col[sl], axis=1)
    return out
