"""Reuse the unmodified rolling protocol and independent per-seed output paths."""
import renew_train as rt
import sys,gc
if __name__=='__main__':
    for seed in map(int,sys.argv[1:]):
        for year in [2016,2017,2018]:
            for d in ['CDs_and_Vinyl','Movies_and_TV','Books']:
                rt.fit(year,d,seed);gc.collect();rt.torch.cuda.empty_cache()
