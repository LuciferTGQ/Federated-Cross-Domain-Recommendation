"""Run only new arms. Reuse staged source & candidate caches read-only."""
import json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import douban_choice as exp
root=Path('private/hcdr-study').resolve()
for task in sys.argv[1:]:
    scene,arm,seed=task.split('-')
    exp.base=root/scene
    exp.dom=['Food','Kitchen','Clothing','Beauty'] if scene=='FKCB' else ['Book','Movie','Music']
    exp.code=Path('private/hcdr-v2'+('-fkcb' if scene=='FKCB' else '')).resolve()/'src'
    assert (exp.code/'bridge.py').read_bytes().strip().replace(b'\r\n',b'\n')==Path('hcdr_mix/bridge.py').read_bytes().strip().replace(b'\r\n',b'\n')
    exp.base.mkdir(exist_ok=True,parents=True)
    exp.one(arm,'original',int(seed))
    print(time.ctime(),task,'finished',flush=True)
