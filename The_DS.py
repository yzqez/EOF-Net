import torch
import torch.nn.functional as F


def ds_dirichlet(m1, m2):
    # Convert inputs to non-negative evidence
    e1 = F.softplus(m1)
    e2 = F.softplus(m2)

    # Compute belief and uncertainty from evidence
    def compute_belief(e):
        alpha = e + 1                      # Dirichlet parameters
        S = alpha.sum(dim=1, keepdim=True) # Total concentration
        b = e / (S - 1e-6)                # Belief mass
        u = e.shape[1] / (S + 1e-6)       # Uncertainty mass
        return b, u

    b1, u1 = compute_belief(e1)
    b2, u2 = compute_belief(e2)

    # Dempster's combination rule
    joint_b = b1.unsqueeze(2) * b2.unsqueeze(1)           # [B, C, C]
    conflict = joint_b.sum(dim=(1, 2)) - torch.diagonal(joint_b, dim1=1, dim2=2).sum(dim=1)

    norm_factor = 1 - conflict.unsqueeze(1)
    norm_factor = torch.clamp(norm_factor, min=1e-6)

    combined_b = (torch.diagonal(joint_b, dim1=1, dim2=2) + b1 * u2 + b2 * u1) / norm_factor
    combined_u = (u1 * u2) / norm_factor

    # Reconstruct Dirichlet parameters
    S_combined = combined_b.shape[1] / (combined_u + 1e-6)
    e_combined = combined_b * S_combined
    alpha_combined = e_combined + 1

    return alpha_combined