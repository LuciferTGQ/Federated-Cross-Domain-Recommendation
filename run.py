"""Run from the reproduction root using .venv/Scripts/python.exe."""
import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path
root=Path(__file__).resolve().parent
scenarios={"FKCB":("Food Kitchen Clothing Beauty",2,2),"SCEC":("Sports Clothing Elec Cell",3,1),"SGHT":("Sports Garden Home Toys",1,3)}
parser=argparse.ArgumentParser()
parser.add_argument("mode",choices=["smoke","formal"])
parser.add_argument("scenario",choices=scenarios)
parser.add_argument("method")
replay=parser.add_mutually_exclusive_group()
replay.add_argument("--eval",metavar="TRAIN_RUN_ID")
replay.add_argument("--resume",metavar="TRAIN_RUN_ID")
a=parser.parse_args()
domains,lam,gamma=scenarios[a.scenario]
method=a.method
if a.method=="FedHCDR-noHCL":
    method="FedHCDR"
    gamma=0
smoke=a.mode=="smoke"
if smoke and a.scenario!="FKCB":
    parser.error("Smoke data available only for FKCB")
cwd=root/("smoke" if smoke else "work")
tag=f"{a.mode}-{a.scenario}-{a.method}-{time.strftime('%Y%m%d-%H%M%S')}"
out=root/"runs"/(tag+("-eval" if a.eval else ""))
out.mkdir(parents=True)
parent=a.eval or a.resume
if parent:
    if Path(parent).name!=parent:
        parser.error("Expected a run directory name")
    previous=json.loads((root/"runs"/parent/"run.json").read_text(encoding="utf8"))
    if (previous["mode"],previous["scenario"],previous["method"])!=(a.mode,a.scenario,a.method):
        parser.error("Source run has different settings")
if a.resume:
    source=root/"runs"/parent/"weights"
    if method!="FedHCDR" or not (source/"round-state.pt").is_file():
        parser.error("FedHCDR round checkpoint required")
    if previous.get("walk", "gpu") != os.environ.get("FEDHCDR_WALK","gpu"):
        parser.error("Restore with the original FEDHCDR_WALK setting")
    shutil.copytree(source,out/"weights")
weights=root/"runs"/a.eval/"weights" if a.eval else out/"weights"
cmd=[sys.executable,"-u",str(root/"work/main.py"),"--method",method,"--seed","42","--num_round","2" if smoke else "60","--local_epoch","1" if smoke else "3","--batch_size","16" if smoke else "1024","--eval_interval","1","--frac","1","--lr","0.001","--lam",str(lam),"--gamma",str(gamma),"--model_id","seed42","--checkpoint_dir",str(weights),"--log_dir",str(out/"log")]
if a.eval:
    cmd.extend(["--load_prep","--do_eval"])
cmd.extend(domains.split())
info=dict(status="running",source_run=parent,walk=os.environ.get("FEDHCDR_WALK","gpu"),cwd=str(cwd),argv=cmd,start=time.time(),mode=a.mode,scenario=a.scenario,method=a.method)
meta=out/"run.json"
meta.write_text(json.dumps(info,indent=2,ensure_ascii=False),encoding="utf8")
with (out/"console.log").open("wb") as log:
    ret=subprocess.call(cmd,cwd=cwd,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,PYTHONHASHSEED="42",FEDHCDR_RESUME="1" if a.resume else "0"))
info.update(status="complete" if ret==0 else "failed",seconds=time.time()-info["start"],exit_code=ret)
meta.write_text(json.dumps(info,indent=2,ensure_ascii=False),encoding="utf8")
print(out,info["status"],flush=True)
sys.exit(ret)

