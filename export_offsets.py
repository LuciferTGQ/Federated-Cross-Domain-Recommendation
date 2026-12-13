"""Source-local training and target-local fitting for the compact final model (no neighbor graph)."""
import argparse
from pathlib import Path
import json
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from item_evidence import ItemEvidence,source_view,train_matrix
from prepare import SCENES,digest


def export(scene,base=None):
    base=Path(base) if base else (Path("private/data") if scene=="FKCB" else Path("private")/scene/"data")
    domains=SCENES[scene]
    loc=Path("private/stage4/target-models")/scene;loc.mkdir(exist_ok=True,parents=True)
    fingerprint={d:digest(base/(d+"_"+scene)/"train_data.txt") for d in domains}
    manifest=loc/"train-sha256.json"
    if manifest.exists():
        assert json.loads(manifest.read_text())==fingerprint
    else:
        manifest.write_text(json.dumps(fingerprint,indent=2))
    views={}
    for d in domains:
        file=loc/(d+"-view.npy")
        if not file.exists():np.save(file,source_view(train_matrix(base/(d+"_"+scene))))
        views[d]=np.load(file)
    for d in domains:
        dest=loc/(d+"-smooth-offset.pt")
        if dest.exists():continue
        x=train_matrix(base/(d+"_"+scene));groups=[]
        for source,view in views.items():
            if source==d:continue
            h=ItemEvidence(x,view)
            groups.append((torch.from_numpy(h.z),torch.from_numpy(h.sums),torch.from_numpy(h.sq),float(h.kappa)))
        coo=x.tocoo()
        keys=np.sort(coo.row.astype(np.int64)*x.shape[1]+coo.col)
        state=dict(n=x.shape[0],m=x.shape[1],count=torch.from_numpy(x.sum(0).A1),xkey=torch.from_numpy(keys),views=groups)
        torch.save(state,dest)
        print(d,dest.stat().st_size,flush=True)

if __name__=="__main__":
    cli=argparse.ArgumentParser();cli.add_argument("scene",choices=SCENES)
    cli.add_argument("--data",type=Path,help="Prepared domain data root")
    args=cli.parse_args();torch.set_num_threads(2)
    with threadpool_limits(2):export(args.scene,args.data)

