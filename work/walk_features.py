"""Dense FP32 implementation of the same M^k recurrence for large user graphs."""
import numpy as np
import torch

@torch.no_grad()
def walk_features(matrix, steps, device):
    # Keep full FP32 multiplication on Ampere/Ada; preserve training settings.
    previous = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        transition = torch.from_numpy(np.ascontiguousarray(matrix.toarray())).to(device)
        power = transition
        diagonals = [power.diagonal().clone()]
        for _ in range(1, steps):
            power = power @ transition
            diagonals.append(power.diagonal().clone())
        return torch.stack(diagonals, dim=1).cpu().float()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous

