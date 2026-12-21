"""Independent input-scale intervention, no edits to the original training sources."""
from train import *
def adjusted(walk):
    centered=walk-walk.mean(dim=0,keepdim=True)
    return centered/centered.square().mean().sqrt().clamp_min(1e-8)
def fixdir(s):return target/str(s)/'walk'
def setup(s):
    root=fixdir(s)
    code=root/'src'
    if not (code/'input_scale.py').exists():
        shutil.copytree(folder(s)/'src',code,ignore=shutil.ignore_patterns('__pycache__','log','checkpoint','pic'),dirs_exist_ok=True)
        import inspect
        p=code/'models'/'hl_filter'/'hl_hf_model.py'
        original_text=p.read_text(encoding='utf8')
        old='user_emb_s = self.user_emb_rw(M)'
        assert old in original_text
        p.write_text('from input_scale import adjusted\n'+original_text.replace(old,'user_emb_s = self.user_emb_rw(adjusted(M))'),encoding='utf8')
        (code/'input_scale.py').write_text(inspect.getsource(adjusted))
    exp.base=root
    exp.code=code
    exp.dom=domains
if __name__=='__main__':
    for s in [int(x) for x in sys.argv[1:]]:
        setup(s)
        print('W',s,exp.one('D','original',42,screen=True),flush=True)
