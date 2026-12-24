"""The same fixed direction prior for all sequence architectures."""
import json
from pathlib import Path
import numpy as np
import prefix_panel as prefix
import scipy.sparse as sp
out=Path('private/temporal_graph')
def fixed(d):
    h=prefix.matrix(d,prefix.end)[0];freq=h.sum(0).A1
    g,f=prefix.operators(d,h,prefix.end)
    u,hist,c=prefix.queries(d,h,'test')
    mat=sp.csr_matrix((np.ones(sum(map(len,hist)),'f'),np.concatenate(hist),np.cumsum([0]+list(map(len,hist)))),shape=(len(u),len(freq)))
    last=[a[-1] for a in hist]
    w=json.loads((out/'transfer/weights.json').read_text())[d]['direction']
    result=np.empty((len(u),len(freq)),'f')
    for i in range(0,len(u),128):
        sl=slice(i,i+128)
        result[sl]=np.log1p(freq).astype('f2').astype('f')*w[0]
        for j,v in enumerate([mat[sl]@g,mat[sl]@f,g[last[sl]],f[last[sl]]],2):
            result[sl]+=np.log1p(100*v.toarray()).astype('f2').astype('f')*w[j]
    old=np.load(out/f'transfer/{d}_test_direction.npy')
    assert np.allclose(np.take_along_axis(result,c,1),old,atol=2e-3)
    return result
