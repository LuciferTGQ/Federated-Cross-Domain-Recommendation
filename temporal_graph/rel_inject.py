"""Map aligned item support into hidden-state coordinates, before GRU update.
Use a clock prior from the original 90-day rule. Estimate clock adjustments
and memory gains by differentiating through the recurrent cell.
"""
from rel_model import *
from scipy.special import expit
def project(p):
    # Center the projection, ridge penalty one quarter of the mean eigenvalue.
    # The projection only uses a user's original local pool, never their target.
    parts=[]
    for a in range(0,len(p.uid),192):
        sl=slice(a,a+192)
        W=p.table[sl].float()
        W=W-W.mean(1,keepdim=True)
        V=torch.stack([v[sl].float() for v in p.vote],-1)
        V=V-V.mean(1,keepdim=True)
        gram=W.transpose(1,2)@W
        gram.diagonal(dim1=1,dim2=2).add_(.25*gram.diagonal(dim1=1,dim2=2).mean(1)[:,None]+1.e-5)
        L,info=torch.linalg.cholesky_ex(gram)
        X=torch.cholesky_solve(W.transpose(1,2)@V,L)
        parts.append(X/(1+X.square().sum(1,keepdim=True)/4).sqrt())
    p.proj=torch.cat(parts).to(p.base.dtype).unbind(-1)
    # Fixed log-odds prior at 90 days. Age, history intensity and calibrated
    # local response supply the learned per-user departure from this prior.
    p.delay=(p.x[:,1]*2+4.-np.log(91.)).clamp(-4.,4.)
    p.features=torch.stack([torch.ones_like(p.rel),p.x[:,2],p.x[:,3],p.x[:,7],4*(p.rel-.5)],1)
def apply(p,w,style,wrong=False,index=None,clock=None,remove=None):
    use={'safe':[0,1,2],'split':[0,1],'select':[2]}[style]
    scale=w[:len(use)]
    base=3*p.delay
    eta=p.features@w[len(use):] if len(w)>len(use) else 0.
    gate=(base+eta).sigmoid()
    if clock=='prior':gate=base.sigmoid()
    if clock=='hard':gate=(p.delay>0).to(p.base.dtype)
    if index is not None:gate=gate[index]
    z=p.anchor
    if 0 in use and remove!='state':
        a=scale[0]*p.memory[int(wrong)]+scale[1]*p.proj[int(wrong)]
        z=z+recurrent(p,gate,wrong,a)
    if 2 in use and remove!='vote':
        z=z+(scale[-1]*gate)[:,None]*p.vote[int(wrong)]
    return z,gate
def file(tag,s):return run/'inject'/('a18' if tag=='return' else tag)/f'{s}.json'
def train(tag,s):
    path=file(tag,s)
    if path.exists():return
    assert tag!='return'
    ref=json.loads(setting(tag,s).read_text())
    t,js,_=folds[tag]
    start=time.time();torch.cuda.reset_peak_memory_stats()
    panels=[];cfg={}
    for d in ed.domains[t]:
        state=source(t,d,s,js[0])
        for j in js:
            p=batch(t,d,j,s,state,True)
            p.table=p.state['out.weight'][p.cols]
            prepare(p,ref);project(p)
            panels.append(p)
    for mode in ['split','select','safe']:
        for control in ['main','prior','wrong']:
            def objective(p,w):
                return apply(p,w,mode,control=='wrong')[0]
            reg=([2.,2.] if mode!='select' else [])+([32.] if mode!='split' else [])
            bounds=[(0.,4.)]*len(reg);initial=[.12]*len(reg)
            if control!='prior':
                reg+=[3.]*5;initial+=[0.]*5;bounds+=[(-3,3)]*5
            cfg[mode+'_'+control]=fit(panels,objective,initial,np.asarray(reg),bounds)
    cfg['seconds']=time.time()-start;cfg['peakMB']=torch.cuda.max_memory_allocated()/1e6
    path.parent.mkdir(exist_ok=True,parents=True);path.write_text(json.dumps(cfg,indent=2))
    print('clock',tag,s,round(cfg['seconds'],1),np.round(cfg['safe_main']['coef'],3),flush=True)
def extra(tag,s,d,j):return run/'extra'/tag/str(s)/f'{d}{j}.npz'
@torch.no_grad()
def evaluate(tag,s):
    t,_,js=folds[tag]
    ref=json.loads(setting(tag,s).read_text());cfg=json.loads(file(tag,s).read_text())
    for d in ed.domains[t]:
        state=None
        for j in js:
            path=extra(tag,s,d,j)
            if not available(t,d,j) or path.exists():continue
            if state is None:state=source(t,d,s,j)
            p=batch(t,d,j,s,state,False)
            assert ref['through']<p.cut
            p.table=p.state['out.weight'][p.cols]
            prepare(p,ref);project(p)
            result={};diagnostics={}
            gen=np.random.default_rng(6281+s+j)
            ix=np.arange(len(p.uid));live=(p.memory[0].norm(dim=1)>0).cpu().numpy()
            for flag in (False,True):
                take=np.flatnonzero(live==flag);ix[take]=gen.permutation(take)
            for mode in ['safe','split','select']:
                for code in ['main','fixed','wrong','swap','shuffle','prior','hard']+(['vote','gru'] if mode=='safe' else []):
                    model={'wrong':'wrong','fixed':'prior'}.get(code,'main')
                    coef=gpu(np.array(cfg[mode+'_'+model]['coef'],'f'))
                    logits,g=apply(p,coef,mode,code in ('swap','wrong'),gpu(ix).long() if code=='shuffle' else None,
                                   code,{'vote':'state','gru':'vote'}.get(code))
                    key=mode if code=='main' else mode+'_'+code
                    result[key]=rank(p,logits)
                    if code=='main':
                        diagnostics[mode]=g.cpu().numpy()
                        if mode=='safe':
                            # Secondary diagnosis: order within local top ten and its complement.
                            # Every user keeps the calibrated local set of ten.
                            top=rank(p,p.anchor)
                            order=p.anchor.argsort(dim=1,descending=True,stable=True)
                            group=torch.ones_like(logits,dtype=torch.bool)
                            group.scatter_(1,order[:,:10],False)
                            restricted=rank(p,logits+((~group)*100.))
                            assert np.array_equal(top<=10,restricted<=10)
                            result['protected']=restricted
            path.parent.mkdir(exist_ok=True,parents=True)
            np.savez(path,**result)
            diag=run/'gate'/tag/str(s);diag.mkdir(exist_ok=True,parents=True)
            np.savez(diag/path.name,**diagnostics)
            del p
    print('predict-extra',tag,s,flush=True)
if __name__=='__main__':
    for tag in sys.argv[1:]:
        for s in ed.seeds:
            round_cooling.cool()
            train(tag,s);gc.collect();torch.cuda.empty_cache()
            evaluate(tag,s);gc.collect();torch.cuda.empty_cache()
