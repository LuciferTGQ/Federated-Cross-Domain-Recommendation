"""Relational transfer on the receiving client. No item data leaves the client."""
import torch
import torch.nn.functional as F


@torch.no_grad()
def peer_weights(teacher):
    # The teacher describes relations between users, not coordinates in the
    # private encoder. Remove self and subtract the uniform non-self reference.
    z = F.normalize(teacher - teacher.mean(0), dim=1)
    affinity = (z @ z.T) * (z.shape[1] ** .5)
    affinity.fill_diagonal_(-torch.inf)
    weights = affinity.softmax(1) - 1 / (len(z) - 1)
    return weights.fill_diagonal_(0)


def peer_loss(users, local_table, user, weights, rating, lam, mode):
    with torch.no_grad():
        target = F.normalize(weights[users] @ F.normalize(local_table, dim=1), dim=1)
    align = F.cosine_similarity(user, target, dim=1)
    # Only differentiate the two branch-local objectives to the sampled rows.
    # No extra reverse pass through the graph encoder or per-user backward.
    rec, = torch.autograd.grad(rating, user, retain_graph=True)
    aux, = torch.autograd.grad(-lam * align.mean(), user, retain_graph=True)
    with torch.no_grad():
        quality = F.cosine_similarity(rec, aux, dim=1, eps=1e-12)
        demand = (rec.norm(dim=1) / aux.norm(dim=1).clamp_min(1e-12)).clamp(max=1)
        gate = demand * quality.clamp_min(0)
        if mode in ("peer", "choose", "choiceroll", "ownpeer", "rand17", "rand73", "peershift"):
            multiplier = torch.ones_like(gate)
        elif mode == "signgate":
            multiplier = (quality > 0).float() * demand
        else:
            multiplier = gate
        stats = torch.stack([quality, (quality < 0).float(), demand, multiplier,
                             rec.norm(dim=1), aux.norm(dim=1)], dim=1)
    return ((1 - align) * multiplier).mean(), stats
