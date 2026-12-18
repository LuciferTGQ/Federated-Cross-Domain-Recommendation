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

    import shutil
    shutil.copyfile('mbg_state.py',code/'mbg_state.py')
    p=code/'fl.py'
    s=p.read_text(encoding='utf8')
    s=s.replace('        for round in range(1, args.epochs + 1):','''        import mbg_state
        start=mbg_state.restore(clients,server,early_stopping,lr_decay)
        for round in range(start, args.epochs + 1):''').replace('                lr_decay(round, avg_eval_log, clients)','''                lr_decay(round, avg_eval_log, clients)
                mbg_state.save(round,clients,server,early_stopping,lr_decay)''')
    p.write_text(s,encoding='utf8')
    if method=='FedDCSR':
        # Reuse the constant sparse adjacency and its transpose, without sorting on each backward.
        p=code/'models/vgsan/gnn.py'
        s=p.read_text(encoding='utf8').replace('ctx.save_for_backward(adj)','''if not hasattr(adj,"cached_at"):
            adj.cached_at=adj.transpose(0,1).coalesce()
        ctx.save_for_backward(adj.cached_at)''').replace('torch.sparse.mm(a.transpose(0,1),g)','torch.sparse.mm(a,g)')
        p.write_text(s,encoding='utf8')

    from round_cooling import enable
    enable(code)
