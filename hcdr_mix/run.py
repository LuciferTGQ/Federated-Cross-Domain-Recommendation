"""Run from the comparison repo root. Apply isolated edits to the static Douban runner."""
import sys,shutil,os
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import douban_choice as exp
base=Path('private/hcdr-v2').resolve()
fkcb='--fkcb' in sys.argv
if fkcb:
    base=base.with_name('hcdr-v2-fkcb')
    exp.dom=['Food','Kitchen','Clothing','Beauty']
exp.base=base
exp.code=base/'src'
def setup():
    code=exp.code
    if (code/'bridge.py').exists():return
    if fkcb:
        original=Path('../FedHCDR复现/work/data')
        domains=exp.dom
        exp.dom=[]
        exp.prepare()
        exp.dom=domains
        for d in domains:
            f=original/(d+'_FKCB')
            target=code/'data'/f.name
            (target/'prep_data').mkdir(parents=True,exist_ok=True)
            for a in list(f.glob('*.txt'))+list((f/'prep_data').glob('HL_HF*.pkl')):
                shutil.copyfile(a,target/a.relative_to(f))
    else:exp.prepare()
    p=code/'fl.py'
    s=p.read_text(encoding='utf8').replace('    n_clients = len(clients)','    n_clients = len(clients)\n    import bridge\n    bridge.prepare(clients)')
    s=s.replace('local_control = os.getenv("BMM_LOCAL_CONTROL") == "1"','local_control = "L" in bridge.arm')
    p.write_text(s,encoding='utf8')
    p=code/'trainer.py'
    s='import bridge\n'+p.read_text(encoding='utf8')
    s=s.replace('            hi_loss = self.hi_loss_fn(','''            self.batch_ids=users
            self.graph_prior=bridge.evidence(self, users, torch.cat([items[:,None],neg_items],1), True)
            hi_loss = self.hi_loss_fn(''')
    for method,line in [('hi_loss_fn','loss = bridge.rec(self,u_e,v_e,neg_v_e)'),('lo_loss_fn','rating_loss = bridge.rec(self,u_s,v_s,neg_v_s)')]:
        i=s.index('        pos_score = self.discri(',s.index('    def '+method))
        j=s.index('\n        if ',i)
        s=s[:i]+'        '+line+'\n'+s[j:]
    i=s.index('        contrastive_loss = mi_node_and_graph(')
    j=s.index('        loss = rating_loss',i)
    s=s[:i]+'''        if "C" in bridge.arm:
            contrastive_loss=bridge.hcl(self,u_s,aug_u_s)
        elif "O" in bridge.arm:
            contrastive_loss=0.
        else:
            contrastive_loss=mi_node_and_graph(self,z_s,u_s,aug_u_s)+mi_graph_and_node(self,z_s,u_s,aug_z_s)
'''+s[j:]
    s=s.replace('            result = self.discri(u, v)\n','            result = bridge.predict(self,users,all_items,u_e,v_e,u_s,v_s)\n')
    p.write_text(s,encoding='utf8')
    shutil.copyfile(Path(__file__).with_name('bridge.py'),code/'bridge.py')
if __name__=='__main__':
    setup()
    for label in sys.argv[1:]:
        if label=='--fkcb':continue
        mode,seed=label.split('-')
        exp.one(mode,'original',int(seed),screen=os.getenv('VALID_ONLY')=='1')
