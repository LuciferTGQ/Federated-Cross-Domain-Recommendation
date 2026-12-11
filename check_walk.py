"""Compare all 128 steps against four complete upstream-computed FKCB caches."""
from pathlib import Path
import json, os, pickle, sys

os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
sys.path.insert(0,str(Path("work").resolve()))
import numpy as np
import scipy.sparse as sp

from walk_features import walk_features
from audit import read
import torch
torch.use_deterministic_algorithms(True)
def check(d):
    n,m=[int((d/f"num_{x}.txt").read_text()) for x in ("users","items")]
    edges=np.array(read(d/"train_data.txt"))
    H=sp.coo_matrix((np.ones(len(edges),dtype=np.float32),edges.T),shape=(n,m))
    # Intercept only the costly matrix-power loop. Upstream constructs M unchanged.
    import ast,textwrap
    original=Path("official/local_graph.py").read_text(encoding="utf8")
    node=next(n for n in ast.walk(ast.parse(original)) if isinstance(n,ast.FunctionDef) and n.name=="fedhcdr_construct_hyper_A_from_H")
    source=textwrap.dedent("\n".join(original.splitlines()[node.lineno-1:node.end_lineno]))
    source=source[:source.index("        SE = [")]+"        return M\n"
    namespace={"np":np,"sp":sp}
    exec(source,namespace)
    matrix=namespace["fedhcdr_construct_hyper_A_from_H"](None,H,128)
    with (d/"prep_data/HL_HF_graph_data.pkl").open("rb") as f:
        stored=pickle.load(f)[2]
    if d.name.endswith("FKCB"):
        expected=stored
        actual=walk_features(matrix,128,"cuda:0")
    else:
        # A row of M^k depends only on that row of M^(k-1) and the original M.
        ids=np.linspace(0,n-1,8,dtype=int)
        transition=matrix.tocsr()
        power=transition[ids]
        diagonals=[]
        for step in range(128):
            diagonals.append(np.asarray(power[np.arange(len(ids)),ids]).reshape(-1))
            if step<127:
                power=power.dot(transition)
        expected=torch.from_numpy(np.stack(diagonals,axis=1))
        actual=stored[ids]
    delta=(actual-expected).abs()
    return dict(domain=d.name,entries=actual.numel(),max_abs=float(delta.max()),mean_abs=float(delta.mean()),finite=bool(actual.isfinite().all()),agrees=torch.allclose(actual,expected,atol=1e-6,rtol=1e-5))
scenario=sys.argv[1] if len(sys.argv)>1 else "FKCB"
assert scenario in {"FKCB","SCEC","SGHT"}
rows=[check(d) for d in sorted(Path("work/data").glob("*_"+scenario))]
Path("walk_check.json" if scenario=="FKCB" else "walk_check_"+scenario+".json").write_text(json.dumps(rows,indent=2))
print(rows)
assert all(entry["agrees"] for entry in rows)

