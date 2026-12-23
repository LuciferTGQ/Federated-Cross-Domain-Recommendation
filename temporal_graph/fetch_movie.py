"""Add Movies and TV ratings from the same UCSD 2018 snapshot as Books and CDs."""
import sys
sys.path.insert(0,'.')
import dual_fetch as f
from concurrent.futures import ThreadPoolExecutor
d='Movies_and_TV'
f.sizes[d]=365735607
with ThreadPoolExecutor(6) as pool:
    for i,_ in enumerate(pool.map(f.retrieve,[(d,j) for j in range(0,f.sizes[d],f.step)])):
        if i%10==0:print(i,flush=True)
