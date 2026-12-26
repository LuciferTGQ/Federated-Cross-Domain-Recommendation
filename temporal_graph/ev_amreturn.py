"""Amazon 2017 revisit queries. Use from FedCDR-Compare:
    python temporal_graph/ev_amreturn.py
    python temporal_graph/ev_amreturn.py panels

The original 42 and 43 queries covered the first active day of each 90-day
interval. These extra forecasts require an active day in its first 45 days,
including out-of-catalog events, and predict the first item on the next
active day in its second half. Catalog, checkpoints and tied-day choices
remain those of rank_early. Windows are conditional, not independent accounts.
"""
import contextlib
import gc
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import rank_early as early
import rank_quarters as rq
from rel_amazon import HALF, date, FRAMES

OUT = Path('private/evidence')
JOBS = {52: 42, 53: 43}


def frames(domain):
    with np.load(early.BASE/domain/'data.npz') as f:
        annual = {k: f[k] for k in ('uid', 'cut', 'n', 'row', 'target_day', 'y')}
    events = early.events(domain, annual)
    r, day, item, rep = events
    records = []
    for j, original in JOBS.items():
        with np.load(FRAMES/f'{domain}{original}.npz') as f:
            base = dict(f)
        start = int(base['cut'])
        assert np.array_equal(annual['uid'], base['uid']) and int(annual['n']) == int(base['n'])
        cut, end = start+HALF, start+2*HALF
        first = (day >= start) & (day < cut)
        ready = np.zeros(len(base['uid']), bool)
        ready[r[first & (rep > 0)]] = True
        prefix = rq.extend(base, *events[:, first])
        prefix['cut'] = cut
        target = (day >= cut) & (day < end) & ready[r]
        z = rq.targets(prefix, *events[:, target])
        query, covered = z['row'], z['y'] >= 0
        assert z['day'].max() < cut <= z['target_day'].min() and z['target_day'].max() < end
        idx = np.searchsorted(base['row'], query)
        assert np.array_equal(base['row'][idx], query)
        for old in (annual, base):
            _, i, q = np.intersect1d(old['row'], query, return_indices=True)
            assert (old['target_day'][i] < cut).all()
            assert not np.any(covered[q] & (old['y'][i] == z['y'][q]))
        prior_unknown = base['y'][idx] < 0
        active = (z['t'][query] >= start).any(1)
        records.append(dict(data='amazon', domain=domain, period=j, base=original,
                            cut=cut, date=date(cut), end_exclusive=date(end),
                            eligibility_start=date(start), users=len(base['uid']), items=int(base['n']),
                            prefix_events=len(z['item']), eligible=int(ready.sum()), queries=len(query),
                            covered=int(covered.sum()), coverage=float(covered.mean()),
                            covered_with_prior_uncovered=int((covered & prior_unknown).sum()),
                            covered_with_visible_first_half=int((covered & active).sum()),
                            annual_target_overlap=0, quarter_target_overlap=0))
        path = FRAMES/f'{domain}{j}.npz'
        if path.exists():
            with np.load(path) as saved:
                assert all(np.array_equal(saved[key], v) for key, v in z.items())
        else:
            with path.open('xb') as f:
                np.savez(f, **z)
        print(domain, j, date(cut), date(end), len(query), int(covered.sum()), flush=True)
    return records


def panels(recovery=None):
    import scipy.sparse as sp
    import rel_cache as rc
    assert OUT.resolve().parent == Path('private').resolve()
    with patch.dict(rc.future, amazon=list(JOBS)):
        for j in JOBS:
            for domain in early.DOMAINS:
                if all(rc.out('amazon', domain, j, s).exists() for s in rc.ed.seeds):
                    continue
                rc.round_cooling.cool()
                # Only final 512 panels persist. Intermediates for one receiver
                # live on G: and the frames here are hard links to the originals.
                with TemporaryDirectory(dir=OUT.resolve(), prefix='ev_amreturn_') as temp:
                    tmp = Path(temp)
                    assert tmp.resolve().parent == OUT.resolve()
                    location = tmp/'frames'/'amazon'
                    location.mkdir(parents=True)
                    for name in early.DOMAINS:
                        fname = f'{name}{j}.npz'
                        os.link(FRAMES/fname, location/fname)
                    if recovery is not None:
                        # Reuse rank/top-k and sparse operators after interruptions.
                        saved = Path(recovery).resolve()
                        assert saved.parent == OUT.resolve() and saved.name.startswith('ev_amreturn_')
                        if (saved/'lookup'/'amazon'/f'{domain}{j}.npz').exists():
                            for sub in ('lookup', 'wide', 'source', 'kernels'):
                                for file in (saved/sub).rglob('*.npz'):
                                    if file.name.endswith('.part.npz') or file.name.endswith('.tmp.npz'):
                                        continue
                                    target = tmp/file.relative_to(saved)
                                    target.parent.mkdir(exist_ok=True, parents=True)
                                    os.link(file, target)

                    def graphpair(t, d, j, z, k, name):
                        # rank_source.make has already emitted the causal kernels.
                        origin = tmp/'kernels'/t/f'{d}{j}'
                        return [sp.load_npz(origin/f'{mode}{k}.npz') for mode in ('real', 'wrong')]

                    with contextlib.ExitStack() as stack:
                        for module, attr in ((rc,'root'), (rc.rl,'home'), (rc.rd.rs,'root')):
                            stack.enter_context(patch.object(module, attr, tmp))
                        stack.enter_context(patch.object(rc, 'graphpair', graphpair))
                        rc.assemble('amazon', domain, j)
                gc.collect()
                rc.torch.cuda.empty_cache()


if __name__ == '__main__':
    import sys
    OUT.mkdir(exist_ok=True, parents=True)
    if sys.argv[1:2] == ['panels']:
        panels(*sys.argv[2:])
    else:
        meta = [row for d in early.DOMAINS for row in frames(d)]
        dest = OUT/'amazon_revisit.json'
        if not dest.exists():
            with dest.open('x', encoding='utf-8') as f:
                json.dump(meta, f, indent=2)
