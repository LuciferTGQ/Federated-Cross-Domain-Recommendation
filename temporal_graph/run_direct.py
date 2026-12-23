"""Recreate the direct experiments from fixed splits. Existing completed training is reused."""
import argparse,os,subprocess,sys
from pathlib import Path
parser=argparse.ArgumentParser()
parser.add_argument('dataset',choices=['douban','shop','amazon','amazon3'])
args=parser.parse_args()
os.environ.update(PYTHONUTF8='1',SEQ_CORPUS=args.dataset,OPENBLAS_NUM_THREADS='3',OMP_NUM_THREADS='3',MKL_NUM_THREADS='3')
os.chdir(Path(__file__).resolve().parents[1])
base=Path('private/temporal_graph')
if args.dataset!='douban':base=base/args.dataset
base.mkdir(parents=True,exist_ok=True)
def run(stage,*cmd):
    with (base/('repeat_'+stage+'.log')).open('a',encoding='utf8') as log:
        call=[sys.executable,'-u','temporal_graph/'+stage+'.py',*cmd]
        print(*call,flush=True)
        print(*call,file=log,flush=True)
        subprocess.run(call,check=True,stdout=log,stderr=subprocess.STDOUT)
run('graph')
run('snapshots')
seeds=(42,2026,2027)
def expand(kinds,ss=seeds):
    return [k+':'+str(s) for s in ss for k in kinds.split()]
if args.dataset=='douban':
    primary=expand('direct mean localH params seqMix')+expand('localMix idMix',[42])
    end=expand('stream bagStream localStream plainStream')+['flatStream:42']
elif args.dataset in ('shop','amazon3'):
    primary=expand('direct mean localH seqMix',[42])
    end=expand('stream bagStream localStream',[42])
else:
    primary=expand('direct mean')+['localH:42','seqMix:42']
    end=expand('stream bagStream localStream',[42])
if args.dataset=='douban':end+=expand('lastH')
if args.dataset=='shop':end+=['lastH:42']
run('hcdr_seq',*primary,*end)
tags=[x.replace(':','') for x in primary]
run('combine',*tags)
run('ordered',*tags)
run('diagnose')
run('direct_report')

run('temporal_transfer')
