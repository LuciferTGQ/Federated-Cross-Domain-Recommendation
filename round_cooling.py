"""Short temperature-based breaks. Does not modify the GPU settings or any random stream."""
import subprocess,time,logging
last=0
def temp():
    try:
        out=subprocess.check_output(['nvidia-smi','--query-gpu=temperature.gpu','--format=csv,noheader,nounits'],timeout=6)
        return int(out.splitlines()[0])
    except (OSError,ValueError,subprocess.SubprocessError):return 0
def cool():
    global last
    if time.monotonic()-last<5:return
    t=temp()
    if t>=82:
        logging.info('Cooling at %d C',t)
        for _ in range(9):
            time.sleep(3)
            if temp()<=78:break
    last=time.monotonic()
def enable(code):
    from pathlib import Path
    import shutil
    shutil.copyfile(Path(__file__),code/'round_cooling.py')
    p=code/'client.py'
    s=p.read_text(encoding='utf8')
    if 'round_cooling.cool()' in s:return
    a=next(line for line in s.splitlines() if ' in self.train_dataloader:' in line)
    p.write_text(s.replace(a,a+'\n                import round_cooling\n                round_cooling.cool()'),encoding='utf8')
