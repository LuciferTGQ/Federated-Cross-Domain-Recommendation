"""Observed baseline perturbations with activity-matched, mismatched user IDs.
No relevance or successful retrieval filter is applied to the noise estimates.
"""
from credit_data import *
def collect(t,d,s,j):
    year=origins[t][j]
    f=root/'null'/t/str(s)/(d+str(j)+'.npz')
    if f.is_file():return
    f.parent.mkdir(exist_ok=True,parents=True)
    p=get(t,d,s,j)
    if t=='amazon':
        parent=select_seed(s)
        w=context(year,d,'swap')
        cfg=json.loads((parent/(d+'_gate.json')).read_text())['gate']
    else:
        w=panel(t,d,s,j,True)
        cfg=json.loads((pool/t/(d+str(s)+'_risks.json')).read_text())['long']
    ok=p.prior&w.active.any(1)
    # Only the top ten are required to measure usual noise relative to the champion.
    order=np.lexsort((w.col[ok],-w.scores[ok]),axis=1)[:,:10]
    m=w.orig[ok]*apply(w,cfg)[1][ok,None,:]
    a=np.take_along_axis(m,order[:,:,None],axis=1)
    np.savez(f,noise=a-a[:,:1],mask=w.active[ok],n=len(a))
    print(t,d,s,j,len(a),flush=True)
if __name__=='__main__':
    for t in clients:
        for s in runs(t):
            for d in clients[t]:
                for j in (3,4):collect(t,d,s,j)
