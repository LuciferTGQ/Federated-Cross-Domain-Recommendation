"""Download one month from the publisher's public Kaggle entry."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess
import shutil
import zipfile

URL = 'https://api.kaggle.com/v1/datasets/download/mkechinov/ecommerce-behavior-data-from-multi-category-store/2019-Oct.csv'
SIZE = 1732595746
STEP = 32_000_000
folder = Path('private')
archive = folder/'retail-oct.zip'

def fetch(start):
    end = min(SIZE,start+STEP)
    part = folder/f'part-{start}'
    for attempt in range(12):
        have = part.stat().st_size if part.exists() else 0
        if have == end-start:
            return part
        with part.open('ab') as dest:
            subprocess.run(['curl','-fsL','--max-time','32','-r',
                            f'{start+have}-{end-1}',URL],stdout=dest)
    if part.stat().st_size != end-start:
        raise IOError(part)
    return part

if __name__ == '__main__':
    folder.mkdir(exist_ok=True)
    with ThreadPoolExecutor(10) as pool, archive.open('wb') as out:
        for part in pool.map(fetch,range(0,SIZE,STEP)):
            with part.open('rb') as f:
                shutil.copyfileobj(f,out)
            print(out.tell(),flush=True)
    print(zipfile.ZipFile(archive).namelist())
