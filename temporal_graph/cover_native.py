"""Check the headline neural ranks at the exact upstream batch size, including the last partial batch."""
from cover_reference import *
@torch.no_grad()
def main(name):
    path=home/name/str(seed);code=(path/'src').resolve()
    sys.path.insert(0,str(code))
    from local_graph import LocalGraph
    from models.vgsan.disen_vgsan_model import DisenVGSAN
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    args=SimpleNamespace(cuda=True,gpu='0',max_seq_len=32)
    for i,d in enumerate(ds):
        dest=path/f'{d}_native512.npz'
        if dest.exists():continue
        n=int((code/'data'/d/'num_items.txt').read_text())
        m=DisenVGSAN(n,args).cuda()
        m.load_state_dict(torch.load(code/f'tested{i}.pt',map_location='cpu',weights_only=True))
        m.eval();cwd=Path.cwd()
        try:
            os.chdir(code)
            m.graph_convolution(LocalGraph(args,d,n).adj.cuda())
        finally:os.chdir(cwd)
        rec={}
        for j in (4,5):
            q=np.load(source/tag/(d+str(j))/'q.npz')
            x=align(d,j,n);c=gpu(q['c']).long()
            if j==4:
                ref=code/'data'/d
                assert np.array_equal(c[:,1:].cpu().numpy(),np.load(ref/'test_neg.npy'))
                samples=[list(map(int,v.split()))[1:] for v in (ref/'test_data.txt').read_text().splitlines()]
                assert np.array_equal(x.cpu().numpy(),[[n]*(33-len(v))+v[:-1] for v in samples])
                assert np.array_equal(q['c'][:,0],[r[-1] for r in samples])
            raw=[];full=[]
            for a,b in zip(x.split(512),c.split(512)):
                t=m(a)[:,-1,:n]
                z=t.gather(1,b);raw.append(1+(z>z[:,:1]).sum(1))
                rows,col=torch.where(a<n)
                t[rows,a[rows,col]]=-torch.inf
                full.append(ranks(t,SimpleNamespace(c=b),slice(None)))
            if j==4:
                diff=abs(torch.cat(raw).cpu().numpy()-np.load(code/(d+'-test.npy')).ravel())
                print(name,d,'changed',int((diff!=0).sum()),'max',int(diff.max()),flush=True)
                rec['strict']=torch.cat(raw).cpu().numpy()
            rec[str(j)]=torch.cat(full,1).cpu().numpy()
        np.savez(dest,**rec)
if __name__=='__main__':main(sys.argv[1])
