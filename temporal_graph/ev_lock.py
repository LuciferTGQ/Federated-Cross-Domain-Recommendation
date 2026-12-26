"""Snapshot design and fitted hyperparameters before scoring new outcomes."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json
home=Path("private/evidence")
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
if __name__=="__main__":
    models=[p for k in ("models","gain_models","order_models","choice_models","mirror_models") for p in (home/k).glob("*/*.json")]
    assert len(models)==60
    for tag in ["ar17","dr16","dr17"]:
        assert not any((home/"pred"/tag).rglob("*.npz"))
    data=dict(utc=datetime.now(timezone.utc).isoformat(),protocol="Conditional revisit in second 45 days. No repeated target. Accounts and timelines overlap development.",
        amazon=["ar17"],douban=["dr16","dr17"],seeds=[42,2026,2027],
        primary="plus minus twin, covered-query MRR by corpus, average seeds before account bootstrap. Positive on both needed. Inspect HR10 and NDCG10.",
        mechanism="plus vs plus_swap for alignment, flat_plus and 32 rank-preserving plus_shuffle draws for personalization",
        secondary="element vs local2. Always include local, local_knn, local2, twin, previously deployed safe transfer. Separately report both Douban periods.",
        policy="No new fitting on revisit targets. Full catalog outside local 512 stays fixed. Report non-positive effects.",
        sha256={p.as_posix():digest(p) for p in sorted(models+list(Path('temporal_graph').glob('ev_*.py')))})
    with (home/'design.json').open('x') as f:json.dump(data,f,indent=1)
    print(data['utc'],len(models))
