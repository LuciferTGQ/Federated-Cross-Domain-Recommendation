"""Inductive Movie cold histories outside the original 10-day train cohort."""
from sparse_fit import *
def cohort():
    path=store/'natural'
    path.mkdir(exist_ok=True)
    a=np.load(Path('../FedHCDR-Douban/private/Movie.npy'),mmap_mode='r')
    x=a[a[:,2]>=3]
    x[:,3]=x[:,3]//86400+1
    x=x[x[:,3]<17167]
    x=x[np.lexsort((x[:,3],x[:,1],x[:,0]))]
    x=x[np.r_[True,(np.diff(x[:,:2],axis=0)!=0).any(1)]]
    supp=np.bincount(x[x[:,3]<END,1],minlength=x[:,1].max()+1)
    x=x[supp[x[:,1]]>=10]
    tie=np.empty(len(x))
    for o,mask in enumerate((x[:,3]<END,(x[:,3]>=END)&(x[:,3]<16436),x[:,3]>=16436)):
        tie[mask]=np.random.default_rng(4210+o).random(mask.sum())
    x=x[np.lexsort((tie,x[:,3],x[:,0]))]
    x=x[np.r_[True,(np.diff(x[:,[0,3]],axis=0)!=0).any(1)]]
    users=[k for k,v in pp.idmap.items() if v not in pp.ev['Movie']]
    x=x[np.isin(x[:,0],users)]
    imap={int(i):k for k,i in enumerate(np.load(root/'Movie'/'items.npy'))}
    known={u:set() for u in users}
    for u,i in a[np.isin(a[:,0],users),:2]:
        if i in imap:known[u].add(imap[i])
    histories=np.split(x,np.flatnonzero(np.diff(x[:,0]))+1)
    for part,cut,stop in [('valid',END,16436),('test',16436,17167)]:
        rng=np.random.default_rng(42)
        rows=[];excluded=0
        for q in histories:
            u=q[0,0]
            old=q[q[:,3]<cut]
            nxt=q[(q[:,3]>=cut)&(q[:,3]<stop)]
            if not 1<=len(old)<=9 or not len(nxt):continue
            seq=[imap[i] for i in old[:,1] if i in imap]
            if not seq or nxt[0,1] not in imap:excluded+=1;continue
            target=imap[nxt[0,1]]
            assert target not in seq
            neg=rng.choice(np.setdiff1d(np.arange(len(imap)),list(known[u])),999,replace=False)
            rows.append([pp.idmap[u],len(old)]+seq+[len(imap)]*(9-len(seq))+[target]+neg.tolist())
        print(part,len(rows),excluded,flush=True)
        z=np.array(rows)
        np.savez(path/(part+'.npz'),uid=z[:,0],days=z[:,1],x=z[:,2:11],c=z[:,11:])
        print(np.bincount(z[:,1]),flush=True)
if __name__=='__main__' and sys.argv[1]=='build':cohort()

from sparse_summary import metrics,CI
@torch.no_grad()
def evaluate_natural():
    path=store/'natural'
    b=load_target('Movie','k16')
    archive={}
    for part in ('valid','test'):
        data=np.load(path/(part+'.npz'))
        uid,x,c=[torch.tensor(data[key],device='cuda',dtype=torch.long) for key in ('uid','x','c')]
        n=len(uid)
        row=torch.arange(n,device='cuda')
        pos=(x<b.n).sum(1)-1
        rank={}
        for seed in (42,2026,2027):
            messages=[]
            for s in b.meta['sources']:
                if part=='test':
                    ids,length,v=torch.load(store/'source'/f'{s}{seed}_2014.pt',weights_only=True,map_location='cpu')
                else:
                    ids,length,v=torch.load(store/'source'/f'{s}{seed}.pt',weights_only=True,map_location='cpu')[-1]
                states=torch.zeros(len(pp.idmap),64,device='cuda')
                states[ids.cuda()]=v.cuda()
                lens=torch.zeros(len(pp.idmap),device='cuda',dtype=torch.long)
                lens[ids.cuda()]=length.cuda()
                base=states[b.gids]
                owner,slot=torch.where(b.tables[3].x<b.n)
                it=b.tables[3].x[owner,slot]
                proto=torch.zeros(b.n,64,device='cuda').index_add_(0,it,base[owner])
                freq=torch.zeros(b.n,device='cuda').index_add_(0,it,(lens[b.gids[owner]]>0).float())
                real=states[uid]
                wrong=real.clone()
                for l in range(1,17):
                    ix=torch.where(lens[uid]==l)[0]
                    wrong[ix]=real[ix.roll(1)]
                messages.append((real,wrong,proto/(freq[:,None]+4).sqrt()))
            for method in ('local','bridge'):
                model=Target(b,method).cuda().eval()
                model.load_state_dict(torch.load(b.path/(method+str(seed))/'best.pt',weights_only=True,map_location='cpu'))
                # No target user embedding for unseen users; keep item features, GRU and all shared weights.
                items=model.encode(b.frames[3])[1]
                z=model.predict(x,row,(None,items,None))
                for iv in (['real','wrong','cut'] if method=='bridge' else ['cut']):
                    score,_=model.score(z,x,row,row,pos,3,messages,intervene=iv)
                    vals=score.gather(1,c)
                    for name,r in [('sample',vals[:,1:]),('full',score)]:
                        ranks=(1+(r>vals[:,:1]).sum(1)).cpu().numpy()
                        rank.setdefault(name+'_'+method+'_'+iv,[]).append(ranks)
        np.savez(path/(part+'_rank.npz'),**rank)
        m={k:metrics(np.array(v)) for k,v in rank.items()}
        r=archive[part]=dict(n=n,days=np.bincount(data['days']).tolist(),seed=[42,2026,2027])
        for key,q in m.items():
            r[key]=dict(avg=q.mean((0,1)).tolist(),seedMRR=q[:,:,0].mean(1).tolist())
            if not key.endswith('_real'):
                diff=m[key.split('_')[0]+'_bridge_real']-q
                r[key].update(bridge_minus=diff.mean((0,1)).tolist(),paired95=CI(diff[:,:,0].mean(0)))
            print(part,key,np.round(q.mean((0,1)),3),flush=True)
    (Path('temporal_graph/sparse_results')/'natural.json').write_text(json.dumps(archive,indent=1))
if __name__=='__main__' and sys.argv[1]=='evaluate':evaluate_natural()
