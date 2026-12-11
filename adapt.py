"""Derive the runnable files from the pinned checkout."""
from pathlib import Path
def adapt(filename, changes):
    original=(Path("official")/filename).read_text(encoding="utf8")
    for before,after in changes:
        assert before in original, before
        original=original.replace(before,after)
    (Path("work")/filename).write_text(original,encoding="utf8")
adapt("dataset.py",[("temp.append(neg_samples)","temp.append(np.asarray(neg_samples, dtype=np.int32))")])
adapt("client.py",[
    ("valid_dataset, batch_size=args.batch_size","valid_dataset, batch_size=min(32, args.batch_size)"),
    ("test_dataset, batch_size=args.batch_size","test_dataset, batch_size=min(32, args.batch_size)"),
    ("    def evaluation(self,", "    @torch.no_grad()\n    def evaluation(self,"),
    ("        try:\n            checkpoint = torch.load(ckpt_filename)", """        # Archive the scorer actually used by upstream's end-of-training test.
        scorer = ckpt_filename + ".test-scorer"
        if self.args.do_eval:
            self.trainer.discri.load_state_dict(torch.load(scorer, weights_only=True))
        else:
            torch.save(self.trainer.discri.state_dict(), scorer)
        try:
            checkpoint = torch.load(ckpt_filename, weights_only=True)""")
])
adapt("main.py",[("    save_config(args)","    if not args.do_eval:\n        save_config(args)")])


adapt("local_graph.py", [("            SE = [torch.from_numpy(M.diagonal()).float()]", """            if (self.args.cuda and M.shape[0] >= 4000
                    and os.environ.get("FEDHCDR_WALK", "gpu") == "gpu"):
                from walk_features import walk_features
                features = walk_features(M, n_rw, "cuda:" + self.args.gpu)
                print("Dense FP32 random-walk diagonals:", self.domain, tuple(features.shape))
                return A, features
            SE = [torch.from_numpy(M.diagonal()).float()]""")])

adapt("fl.py",[("import logging","import logging\nimport os\nfrom round_state import restore, write_state"),
    ("        for round in range(1, args.num_round + 1):", """        use_state = args.method == "FedHCDR" and args.frac == 1 and args.eval_interval == 1
        start_round = 1
        if use_state and os.environ.get("FEDHCDR_RESUME") == "1":
            start_round = restore(clients, server, early_stopping, lr_decay, args)
            logging.info("Resuming from round %s", start_round)
        for round in range(start_round, args.num_round + 1):"""),
    ("                lr_decay(round, avg_eval_log, clients)", """                lr_decay(round, avg_eval_log, clients)
                if use_state and (round == 1 or round % 3 == 0):
                    write_state(round, clients, server, early_stopping, lr_decay, args)""")
])
