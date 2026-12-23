"""Validation-only intervention on the original stream checkpoints. No retraining."""
from hcdr_seq import *
import csv
torch.manual_seed(17)
uid,_=data_all()
sets=[build(uid,d) for d in dom]
w=np.array([int((b.s['train'][1]>=0).sum()) for b in sets],float)
rows=[]
for seed in (42,2026,2027):
    ms=[]
    for b,sd in zip(sets,torch.load(out/('stream'+str(seed))/'best.pt',map_location='cpu',weights_only=True)):
        m=SeqHCDR(b,'stream').cuda().eval()
        m.load_state_dict(sd);ms.append(m)
    # The checkpoint is already synchronized; rebuild its teacher as in training.
    ts=aggregate(ms,sets,w/w.sum(),len(uid),'stream')
    for m,b,d,t in zip(ms,sets,dom,ts):
        with torch.no_grad():
            x,y,c=b.s['valid'];u=b.indices['valid']
            f=m.encode(b.frames[3])
            ue,us=m.enc.hi_model.U_e,m.enc.lo_model.U_s
            chunks=torch.stack([ue,us])
            def predict(hi,lo):
                user=m.user(torch.cat((hi,lo),1))
                z=m.predict(x,u,(user,f[1],None))
                return m.logits(z,x,torch.arange(len(x),device=x.device),(y>=0).sum(1)-1,3).gather(1,c)
            base=predict(ue,us)
            r=dict(seed=seed,domain=d,valid_MRR=stats(base.cpu().numpy())[0])
            for name,s in [('high',predict(ue.roll(1,0),us)),('low',predict(ue,us.roll(1,0))),('centerlow',predict(ue,us.mean(0).expand_as(us))),('nolong',predict(ue*0,us*0))]:
                r[name+'_MRR']=stats(s.cpu().numpy())[0]
                r[name+'_top1_change']=(base.argmax(1)!=s.argmax(1)).float().mean().item()
            r['low_dispersion']=float((us-us.mean(0)).norm()/us.norm())
            r['high_dispersion']=float((ue-ue.mean(0)).norm()/ue.norm())
        for j in (1,2):
            ix=b.groups[j][0]
            ix=ix[t[j][1][ix]]
            active=len(ix)
            r[f'n{j}']=active
            if active<2:continue
            with torch.no_grad():
                m.encode(b.frames[j])
                local=m.enc.lo_model.U_s[ix]
                global_u=t[j][0][ix]
                # Permute the external part alone, holding the same-domain contribution fixed.
                ids=b.gids[ix]
                den=torch.zeros(len(uid),device='cuda')
                for b2,wt in zip(sets,w):
                    den[b2.gids[b2.frames[j][3]]]+=float(wt)
                own=local*(float(w[dom.index(d)])/den[ids,None])
                ext=global_u-own
                alt=own+ext.roll(1,0)
            x=m.enc.hi_model.U_e[ix].detach().requires_grad_()
            def grad(q):
                loss=m.hinge(m.disc(x,q),m.disc(x.roll(1,0),q)).mean()
                return torch.autograd.grad(loss,x)[0]
            a=grad(global_u);z=grad(alt)
            r[f'grad_cos{j}']=float(F.cosine_similarity(a.flatten(),z.flatten(),dim=0,eps=1e-15))
            r[f'grad_change{j}']=float((a-z).norm()/a.norm().clamp_min(1e-12))
            r[f'grad_norm{j}']=float(a.norm())
            r[f'ext_centered{j}']=float((ext-ext.mean(0)).norm()/ext.norm().clamp_min(1e-12))
        rows.append(r)
        print(d,seed,*(round(float(r[k]),5) for k in ['valid_MRR','low_MRR','high_MRR','low_dispersion','grad_cos2','grad_change2']))
with open('temporal_graph/comm_probe.csv','w',newline='') as f:
    wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
