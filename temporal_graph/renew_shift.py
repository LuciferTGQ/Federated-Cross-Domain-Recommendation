"""What changed across Amazon origins? Separate support, cohort selection and account influence."""
from renew_report import get,write,load,root,domains,np
def audit():
    detail=[];impact=[];moving=[]
    for yr in (2017,2018):
        data=[get(yr,d) for d in domains]
        pool=np.unique(np.concatenate([u[m['covered']] for u,m,r in data]))
        for method in ('long','fresh.long','admit_confirm','confirm','swap'):
            base=[];mats=[]
            for d,(u,m,r) in zip(domains,data):
                keep=m['covered']
                gain=r[method][keep]-r['local'][keep]
                base.append(gain.mean(0))
                # Recompute all three domain means after removing each unique account once.
                t=np.tile(base[-1],(len(pool),1))
                t[np.searchsorted(pool,u[keep])]+=(base[-1]-gain)/(len(gain)-1)
                mats.append(t)
            jack=np.mean(mats,axis=0)
            for k,metric in enumerate(('MRR','HR10','NDCG10')):
                impact.append([yr,method,metric,len(pool),np.mean(base,0)[k],jack[:,k].min(),jack[:,k].max()])
        for d,(uid,m,r) in zip(domains,data):
            t=load(yr,d);q=np.flatnonzero(m['covered']);u=t['row'][q];y=t['y'][q]
            past=load(2017 if yr==2018 else 2018,d)
            matching=np.isin(uid[q],past['uid'][past['row'][past['y']>=0]])
            known=t['target_day'][q]<17532 if yr==2017 else np.ones(len(y),bool)
            by_year=(t['cut']-t['day'])<=365
            recent=np.add.reduceat(by_year.astype('i'),t['offset'][:-1])[u]
            count=np.bincount(t['item'],minlength=int(t['n']))
            yrmass=np.bincount(t['item'],weights=by_year,minlength=int(t['n']))
            with np.load(root/'rank'/str(yr)/d/'transfer.npz') as z:
                active=z['active'].any(1);g=z['gate'].sum(1);eligible=z['confirmed'].any(1)
                for key,keep in [('all',np.ones(len(q),bool)),('existing',m['old'][q]),('added',m['added'][q]),
                             ('shared',matching),('other',~matching),('shared_distinct',matching&known),
                             ('active',active),('no_recent',active&(recent==0)),('has_recent',active&(recent>0))]:
                    if not keep.any():continue
                    def mean(v):return v[keep].mean()
                    a=z['local'][keep];b=z['long'][keep]
                    detail.append([yr,d,key,int(keep.sum()),mean(active),mean(g),mean(eligible),
                        mean(recent),mean(yrmass[y]/count[y]),mean(t['target_day'][q]-t['cut']),mean(z['local']<=128),
                        int(((a>10)&(b<=10)).sum()),int(((a<=10)&(b>10)).sum()),
                        *(r['long'][q[keep]]-r['local'][q[keep]]).mean(0)])
            # Matched accounts with a genuinely earlier first target at the 2017 origin.
            if yr==2017:
                m2=get(2018,d)
                ix,prev,later=np.intersect1d(uid,m2[0],return_indices=True)
                sel=m['covered'][prev] & m2[1]['covered'][later] & (t['target_day'][prev]<17532)
                for name in ('local','long','swap','fresh.long','admit_confirm'):
                    a=r[name][prev[sel]].mean(0);b=m2[2][name][later[sel]].mean(0)
                    moving.append([d,name,int(sel.sum()),*a,*b])
    write('influence','year method metric accounts delta delete_one_min delete_one_max',impact)
    write('cohorts','year domain group n aligned gate confirmed events_last365 target_recent_share days_to_target top128 enter exit dMRR dHR10 dNDCG10',detail)
    write('matched','domain method n MRR17 HR17 NDCG17 MRR18 HR18 NDCG18',moving)
if __name__=='__main__':audit()
