"""Frozen-parameter chronological sensitivity. Update visible histories with 2014 observations."""
from sparse_fit import *
def source_context(s):
    a=np.load(Path('../FedHCDR-Douban/private')/(s+'.npy'),mmap_mode='r')
    x=a[a[:,2]>=3]
    x[:,3]=x[:,3]//86400+1
    x=x[x[:,3]<16436]
    x=x[np.lexsort((x[:,3],x[:,1],x[:,0]))]
    x=x[np.r_[True,(np.diff(x[:,:2],axis=0)!=0).any(1)]]
    cnt=np.bincount(x[x[:,3]<END,1],minlength=x[:,1].max()+1)
    x=x[(cnt[x[:,1]]>=10)&(x[:,3]>=END)]
    tie=np.random.default_rng(4200+10*dom.index(s)+1).random(len(x))
    x=x[np.lexsort((tie,x[:,3],x[:,0]))]
    x=x[np.r_[True,(np.diff(x[:,[0,3]],axis=0)!=0).any(1)]]
    imap={int(i):k for k,i in enumerate(np.load(root/s/'items.npy'))}
    extra={}
    for u,i,_,t in x:
        if i in imap:extra.setdefault(int(u),[]).append(imap[i])
    train=records(s,'train')
    seq={r[0]:(r[1:]+extra.get(r[0],[]))[-16:] for r in train}
    # Original test input is an independent check of the reconstructed daily ties.
    assert all(seq[r[0]]==r[1:-1] for r in records(s,'test'))
    return [seq[r[0]] for r in train]
@torch.no_grad()
def refresh(s):
    torch.manual_seed(17)
    updated=source_context(s)
    b=dataset(pp.idmap,s)
    x=pad_sequence([torch.tensor(q) for q in updated],batch_first=True,padding_value=b.n).cuda()
    length=(x<b.n).sum(1)
    for seed in (42,2026,2027):
        p=store/'source'
        m=SeqHCDR(b,'seqMix').cuda().eval()
        m.load_state_dict(torch.load(p/f'{s}{seed}_weights.pt',map_location='cpu',weights_only=True))
        ix=torch.arange(len(x),device='cuda')
        z=m.predict(x,ix,m.encode(b.frames[3]))[ix,length-1]
        vec=F.normalize(z-z.mean(0),dim=1)*8
        torch.save((b.gids.cpu(),length.cpu(),vec.cpu()),p/f'{s}{seed}_2014.pt')
    print(s,len(x),flush=True)
@torch.no_grad()
def replay(d,config,methods):
    b=load_target(d,config)
    u,c,_=b.ev['test']
    # Replace only the query. No other user's target-domain profile receives 2014 data.
    dates=json.loads((root/d/'test_days.json').read_text())
    extra=[[i for i,t in zip(r[1:-1],ts[:-1]) if t>=END] for r,ts in zip(records(d,'test'),dates)]
    k=int(config[1:])
    raw=b.x[u].cpu().tolist()
    seq=[([q for q in xx if q<b.n]+recent)[-k:] for xx,recent in zip(raw,extra)]
    if config[0]=='k':assert all(a==r[1:-1][-k:] for a,r in zip(seq,records(d,'test')))
    strict=b.x[u].clone()
    updated=pad_sequence([torch.tensor(a) for a in seq],batch_first=True,padding_value=b.n).cuda()
    b.x[u]=updated
    for seed in (42,2026,2027):
        cache={}
        for method in methods:
            path=b.path/(method+str(seed))
            if not (path/'done.json').exists():continue
            m=Target(b,method).cuda().eval()
            m.load_state_dict(torch.load(path/'best.pt',map_location='cpu',weights_only=True))
            if method=='local':
                # Same local optimum, no gate updates: initial sigmoid(-2) coefficient.
                # Exact matched training, minibatches and validation selection.
                if ('standard',False) not in cache:cache['standard',False]=source_inputs(b,seed)
                b.x[u]=strict
                for part in ['valid','test']:
                    for iv in ['real','wrong']:
                        r,f,v=evaluate(m,b,part,cache['standard',False],iv)
                        np.savez(path/(part+'fixed'+iv+'.npz'),sample=r,full=f)
                b.x[u]=updated
            for iv in ['roll','fresh','swapped'] if not method.startswith('local') else ['roll']:
                key=style_of(method),iv!='roll'
                if key not in cache:cache[key]=source_inputs(b,seed,*key)
                msgs=[None]*4 if method.startswith('local') else cache[key]
                r,f,v=evaluate(m,b,'test',msgs,'wrong' if iv=='swapped' else 'real')
                np.savez(path/('test'+iv+'.npz'),sample=r,full=f)
    print(d,config,len(seq),flush=True)
if __name__=='__main__':
    d=sys.argv[1]
    for s in dom:
        if s!=d and not (store/'source'/f'{s}2027_2014.pt').exists():refresh(s)
    for cfg in sys.argv[2].split(','):replay(d,cfg,sys.argv[3:])
