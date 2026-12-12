# -*- coding: utf-8 -*-
import math
import torch
import numpy as np


class Server(object):
    def __init__(self, args, init_global_params=None):
        self.args = args
        self.external = None
        self.permutation = None
        self.global_params = init_global_params
        if args.method == "FedHCDR":
            self.global_reps = [None]
        elif args.method in ["FedPriCDR", "FedP2FCDR"]:
            self.global_reps = [None, None]  # U_mlp_g, U_mf_g
        elif args.method == "FedPPDM":
            self.global_reps = [None, None]  # U_mu_g, U_sigma_g

    def aggregate_params(self, clients, random_cids):
        """Sums up parameters of models shared by all active clients at each
        epoch.

        Args:
            clients: A list of clients instances.
            random_cids: Randomly selected client ID in each training round.
        """
        # Record the model parameter aggregation results of each branch
        # separately
        num_branchs = len(self.global_params)
        for branch_idx in range(num_branchs):
            client_params_sum = None
            for c_id in random_cids:
                # Obtain current client's parameters
                current_client_params = clients[c_id].get_params_shared()[
                    branch_idx]
                # Sum it up with weights
                if client_params_sum is None:
                    client_params_sum = dict((key, value
                                              * clients[c_id].train_weight)
                                             for key, value
                                             in current_client_params.items())
                else:
                    for key in client_params_sum.keys():
                        client_params_sum[key] += clients[c_id].train_weight \
                            * current_client_params[key]
            self.global_params[branch_idx] = client_params_sum

    def aggregate_reps(self, clients, random_cids):
        """Sums up representations of users shared by all active
        clients at each epoch.

        Args:
            clients: A list of clients instances.
            random_cids: Randomly selected client ID in each training round.
        """
        # Record the user representations aggregation results of each branch
        # separately
        num_branchs = len(self.global_reps)
        for branch_idx in range(num_branchs):
            client_reps_sum = None
            for c_id in random_cids:
                # Obtain current client's user representations
                current_client_reps = clients[c_id].get_reps_shared()[
                    branch_idx]
                # Sum it up with weights
                if client_reps_sum is None:
                    client_reps_sum = current_client_reps * \
                        clients[c_id].train_weight
                else:
                    client_reps_sum += clients[c_id].train_weight * \
                        current_client_reps
            self.global_reps[branch_idx] = client_reps_sum
        if self.args.method == "FedHCDR" and self.args.transfer in ("external", "peer", "choose", "choiceroll", "ownpeer", "rand17", "rand73", "peershift", "aligned", "signgate", "placebo"):
            # Subtract the actual upload before any client takes another step.
            # This experiment uses all clients, with weights summing to one.
            if len(random_cids) != len(clients) or len(clients) < 2:
                raise ValueError("External teachers need full participation and multiple domains")
            if self.args.transfer == "ownpeer":
                self.external = [c.get_reps_shared()[0] for c in clients]
                return
            self.external = [
                (self.global_reps[0] - c.train_weight * c.get_reps_shared()[0])
                / (1 - c.train_weight) for c in clients
            ]

    def choose_clients(self, n_clients, ratio=1.0):
        """Randomly chooses some clients.
        """
        choose_num = math.ceil(n_clients * ratio)
        return np.random.permutation(n_clients)[:choose_num]

    def get_global_params(self):
        """Returns a reference to the parameters of the global model.
        """
        return self.global_params

    def get_global_reps(self, c_id=None):
        """Returns a reference to the parameters of the global model.
        """
        if self.external is not None:
            teacher = self.external[c_id]
            if self.args.transfer in ("rand17", "rand73"):
                if self.permutation is None:
                    rng = np.random.default_rng(int(self.args.transfer[4:]))
                    ids = np.arange(len(teacher))
                    perm = rng.permutation(ids)
                    while np.any(perm == ids):
                        perm = rng.permutation(ids)
                    self.permutation = torch.as_tensor(perm, device=teacher.device)
                return [teacher.index_select(0, self.permutation)]
            return [teacher.roll(1, dims=0) if self.args.transfer in ("placebo", "peershift") else teacher]
        if (self.args.method == "FedHCDR" and self.args.transfer == "shift"
                and self.global_reps[0] is not None):
            return [self.global_reps[0].roll(1, dims=0)]
        return self.global_reps
