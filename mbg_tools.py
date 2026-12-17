"""Preserve the official sampled protocol, with compact evaluation panels for large catalogs."""
def adapt_mbg(code,method):
    p=code/'dataset.py'
    s=p.read_text(encoding='utf8')
    marker='            prep_sessions = prep_functions[self.model]('
    assert marker in s
    s=s.replace(marker,'''            if self.mode in ("valid","test"):
                # Identical rejection sampler. Vector draws use the same RandomState stream.
                result=[]
                for seq in sessions:
                    y=seq[-1]
                    neg=np.random.randint(0,self.num_items,size=self.num_test_neg)
                    while (neg==y).any():
                        ok=neg[neg!=y]
                        neg=np.concatenate((ok,np.random.randint(0,self.num_items,size=len(neg)-len(ok))))
                    result.append([[self.num_items]*(self.max_seq_len+1-len(seq))+seq[:-1],y,neg.astype(np.int32)])
                import hashlib
                h=hashlib.sha256()
                for row in result:h.update(row[2].tobytes())
                print("Panel",self.domain,self.mode,h.hexdigest(),flush=True)
                return result
'''+marker)
    p.write_text(s,encoding='utf8')
    p=code/'client.py'
    s=p.read_text(encoding='utf8').replace('            pred = pred + predictions','''            pred = pred + predictions
        if mode=="test":np.save(self.domain+"-test.npy",np.asarray(pred,dtype=int))''')
    p.write_text(s,encoding='utf8')
    p=code/'trainer.py'
    s=p.read_text(encoding='utf8').replace('torch.autograd.set_detect_anomaly(True)','torch.autograd.set_detect_anomaly(False)').replace('split(192)','split(640)')
    p.write_text(s,encoding='utf8')

