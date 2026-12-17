"""Only patch private copies. Keep mask normalization and dense full-item CE at real positions."""
def adapt(code):
    path=code/'trainer.py'
    s=path.read_text(encoding='utf8')
    s=s.replace('self.z_s[0] *= ground_mask.unsqueeze(-1)','self.z_s[0] = self.z_s[0] * ground_mask.unsqueeze(-1)')
    # Padding rows have exactly zero direct CE gradient; retain a divisor of B*T.
    under='js_neg_seqs, contrast_aug_seqs = sessions'
    s=s.replace(under,under+'\n            self.model.training_rows = ground_mask.bool()')
    i=s.index('        recons_loss = self.cs_criterion(',s.index('def disen_vgsan_loss_fn'))
    j=s.index('        kld_loss_s',i)
    s=s[:i]+'''        real = ground[ground_mask.bool()]
        recons_loss = self.cs_criterion(result, real).sum()/ground.numel()
        recons_loss_exclusive = self.cs_criterion(result_exclusive, real).sum()/ground.numel()

'''+s[j:]
    path.write_text(s,encoding='utf8')
    path=code/'models/vgsan/disen_vgsan_model.py'
    s=path.read_text(encoding='utf8')
    i=s.rindex('        if not self.training:',0,s.index('        result_exclusive = self.linear(z_e)'))
    j=s.index('    def reparameterization',i)
    s=s[:i]+'''        if not self.training:
            last = (z_s + z_e)[:, -1:]
            return torch.cat((self.linear(last), self.linear_pad(last)), dim=-1)
        both = (z_s + z_e)[self.training_rows]
        excl = z_e[self.training_rows]
        return (torch.cat((self.linear(both), self.linear_pad(both)), -1),
                torch.cat((self.linear(excl), self.linear_pad(excl)), -1),
                mu_s, logvar_s, z_s, mu_e, logvar_e, z_e, neg_z_e, aug_z_e)

'''+s[j:]
    path.write_text(s,encoding='utf8')
    # Mu and log-variance encoders read the same input; in-place padding masks break autograd.
    mod=code/'models/vgsan/modules.py'
    mod.write_text(mod.read_text(encoding='utf8').replace('seqs *= ~timeline_mask','seqs = seqs * ~timeline_mask'),encoding='utf8')
    # Fixed graph: backward only requires A^T dY. Never materialize a dense item-item gradient.
    gnn=code/'models/vgsan/gnn.py'
    s=gnn.read_text(encoding='utf8').replace('output = torch.spmm(adj, support)','output = FixedGraph.apply(adj, support)')
    s+="""
class FixedGraph(torch.autograd.Function):
    @staticmethod
    def forward(ctx,adj,h):
        ctx.save_for_backward(adj)
        return torch.sparse.mm(adj,h)
    @staticmethod
    def backward(ctx,g):
        a,=ctx.saved_tensors
        return None, torch.sparse.mm(a.transpose(0,1),g)
"""
    gnn.write_text(s,encoding='utf8')
    client=code/'client.py'
    s=client.read_text(encoding='utf8').replace('    def evaluation(self,','    @torch.no_grad()\n    def evaluation(self,')
    s=s.replace('        self.trainer.model.train()','        self.trainer.model.train()\n        torch.cuda.empty_cache()',1)
    s=s.replace('        logging.info("Epoch {}/{}','        print("Peak MiB", torch.cuda.max_memory_allocated()/1048576,flush=True)\n        logging.info("Epoch {}/{}',1)
    client.write_text(s,encoding='utf8')
    tr=code/'utils/train_utils.py'
    tr.write_text(tr.read_text(encoding='utf8').replace('torch.optim.Adam(parameters, weight_decay','torch.optim.Adam(parameters, foreach=False, weight_decay'),encoding='utf8')

def adapt_contrast(code):
    """Evaluate the full softmax on nonpadding tokens, retaining upstream B*T normalization."""
    path=code/'trainer.py'
    s=path.read_text(encoding='utf8')
    i=s.index('            seq, ground, ground_mask, aug_seqs = sessions',s.index('elif "ContrastVAE" in self.method:',s.index('def train_batch(self, sessions')))
    i=s.index('\n',i)
    s=s[:i]+'\n            self.model.training_rows = ground_mask.bool()'+s[i:]
    i=s.index('        recons_loss = self.cs_criterion(',s.index('def contrastvae_loss_fn'))
    j=s.index('        kld_loss =',i)
    s=s[:i]+'''        real = ground[ground_mask.bool()]
        recons_loss = self.cs_criterion(result, real).sum()/ground.numel()
        aug_recons_loss = self.cs_criterion(aug_result, real).sum()/ground.numel()
'''+s[j:]
    path.write_text(s,encoding='utf8')
    p=code/'models/contrastvae/contrastvae_model.py'
    s=p.read_text(encoding='utf8').replace('        result = self.linear(reconstructed_seq)','''        reconstructed_seq = reconstructed_seq[self.training_rows] if self.training else reconstructed_seq[:, -1:]
        result = self.linear(reconstructed_seq)''').replace('self.decoder(aug_z, seqs)','self.decoder(aug_z, seqs)[self.training_rows]')
    p.write_text(s,encoding='utf8')
    p=code/'models/contrastvae/modules.py'
    p.write_text(p.read_text(encoding='utf8').replace('seqs *= ~timeline_mask','seqs = seqs * ~timeline_mask'),encoding='utf8')

def chunk_contrast(code):
    """Bound the memory of the two full softmax heads. Decoder and batch loss stay intact."""
    path=code/'trainer.py'
    s=path.read_text(encoding='utf8')
    i=s.index('        recons_loss = self.cs_criterion(',s.index('def contrastvae_loss_fn'))
    j=s.index('        kld_loss =',i)
    s=s[:i]+'''        from torch.utils.checkpoint import checkpoint
        def token_loss(h,y):
            logits=torch.cat((self.model.linear(h),self.model.linear_pad(h)),dim=-1)
            return self.cs_criterion(logits,y).sum()
        def full_loss(hidden):
            return sum(checkpoint(token_loss,x,y,use_reentrant=False,preserve_rng_state=False)
                       for x,y in zip(hidden.split(192),real.split(192))) / ground.numel()
        recons_loss = full_loss(result)
        aug_recons_loss = full_loss(aug_result)
'''+s[j:]
    path.write_text(s,encoding='utf8')
    p=code/'models/contrastvae/contrastvae_model.py'
    s=p.read_text(encoding='utf8')
    i=s.index('        result = self.linear(reconstructed_seq)')
    j=s.index('    def reparameterization_with_noise',i)
    s=s[:i]+'''        if self.training:
            aug=self.decoder(aug_z,seqs)[self.training_rows]
            return reconstructed_seq,aug,mu,logvar,z,aug_mu,aug_logvar,aug_z,alpha
        return torch.cat((self.linear(reconstructed_seq), self.linear_pad(reconstructed_seq)), -1)

'''+s[j:]
    p.write_text(s,encoding='utf8')
    p=code/'client.py'
    s=p.read_text(encoding='utf8').replace('    def evaluation(self,','    @torch.no_grad()\n    def evaluation(self,')
    s=s.replace('        self.trainer.model.train()','        self.trainer.model.train()\n        torch.cuda.empty_cache()',1)
    p.write_text(s,encoding='utf8')

def chunk_fair(code):
    """Preserve graph, batch, latent losses and the official soft rollback used during test."""
    path=code/'trainer.py'
    s=path.read_text(encoding='utf8')
    i=s.index('        recons_loss = self.cs_criterion(',s.index('def disen_vgsan_loss_fn'))
    j=s.index('        kld_loss_s',i)
    s=s[:i]+'''        from torch.utils.checkpoint import checkpoint
        def token_loss(h,y):
            logits=torch.cat((self.model.linear(h),self.model.linear_pad(h)),dim=-1)
            return self.cs_criterion(logits,y).sum()
        def full_loss(hidden):
            return sum(checkpoint(token_loss,x,y,use_reentrant=False,preserve_rng_state=False)
                       for x,y in zip(hidden.split(192),real.split(192))) / ground.numel()
        recons_loss = full_loss(result)
        recons_loss_exclusive = full_loss(result_exclusive)
'''+s[j:]
    path.write_text(s,encoding='utf8')
    p=code/'models/vgsan/disen_vgsan_model.py'
    s=p.read_text(encoding='utf8')
    i=s.index('        return (torch.cat((self.linear(both)')
    j=s.index('    def reparameterization',i)
    s=s[:i]+'''        return both, excl, mu_s, logvar_s, z_s, mu_e, logvar_e, z_e, neg_z_e, aug_z_e

'''+s[j:]
    p.write_text(s,encoding='utf8')
    p=code/'fl.py'
    s=p.read_text(encoding='utf8').replace('        clients[c_id].load_params()','''        clients[c_id].load_params()
        import torch
        torch.save(clients[c_id].trainer.model.state_dict(), f"tested{c_id}.pt")''')
    p.write_text(s,encoding='utf8')
