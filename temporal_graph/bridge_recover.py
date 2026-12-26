"""Optional reproduction of a superseded epoch-1 intermediate. Output is isolated."""
import argparse,os
from pathlib import Path
os.environ.setdefault('SEQ_CORPUS','douban')
os.environ.setdefault('FLOW_DEVICE','cuda')
import bridge_model as m
import bridge_hybrid as h

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',choices=list(m.ed.domains))
    p.add_argument('domain')
    p.add_argument('seed',type=int,choices=m.ed.seeds)
    p.add_argument('arm',choices=['local','real','wrong','hybrid','hybridWrong'])
    x=p.parse_args()
    t,d,s,a=x.data,x.domain,x.seed,x.arm
    if d not in m.ed.domains[t]:p.error('invalid domain')
    m.root=Path('private/recovered_bridge')
    m.epochs=1
    # ed.root and bridge_channels remain on the original prefix snapshots.
    b=m.bundle(t,d,4);batch=m.transitions(b)
    kind='wrong' if a in ('wrong','hybridWrong') else 'real'
    bank=None if a=='local' else m.memory(b,s,[kind])[kind]
    if a.startswith('hybrid'):
        X=m.gpu(m.ed.load(t,d,5)['x']).long()
        info=h.channel(b,kind,batch[2],X)
        m.train(b,s,a,(bank,info),batch,h.objective)
    else:m.train(b,s,a,bank,batch)
    print('Isolated first epoch:',m.root/'models'/t/d/str(s)/a/'epoch.pt')
