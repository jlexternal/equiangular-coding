"""
Auxiliary loss for an RNN hidden layer:

  * channel A should be concentrated along one principal axis `a`,
  * `a` should be as "unbiased" as possible w.r.t. channel B's principal axes
    (equiangular: no B axis is preferred), and
  * `a` should NOT collapse to orthogonal to B -- its overlap with span(B) is
    held at a target, because A and B come from the same generative process.

The two geometric quantities are deliberately decoupled:

  rho      = ||Q_B^T a||^2            cos^2 of the principal angle between a and span(B)
                                      -> "how much A's axis shares B's subspace"
  ipr      = sum c_i^4 / rho^2        inverse participation ratio of the cosines c = Q_B^T a
                                      -> 1/k when equiangular, 1 when a lines up with one B axis
  scramble = (k*ipr - 1) / (k - 1)    rescaled to [0, 1]; 0  <=>  |c_i| = sqrt(rho/k) for all i

At the optimum every B axis sees A's axis at the same angle, arccos(sqrt(rho/k)).
With rho = 1 this is the arccos(1/sqrt(k)) from the original notes (N = k, the
subspace dimension, not the hidden size).
"""
import torch


def _cov(h):
    h = h.reshape(-1, h.shape[-1])              # (batch*time, n)
    h = h - h.mean(0, keepdim=True)
    return h.T @ h / (h.shape[0] - 1)


def equiangular_separation_loss(h_A, h_B, k, rho_target=0.5,
                                w_conc=1.0, w_overlap=1.0, w_scramble=1.0,
                                detach_B_axes=True, eps=1e-8):
    """
    h_A, h_B : hidden states for channel A / B, shape (..., n)
    k        : number of B principal axes to compare against (k >= 2)
    rho_target in (0, 1]: desired cos^2 between A's axis and span(B).
               1.0 = A's axis lies inside B's subspace (pure within-subspace rotation)
    detach_B_axes: treat B's eigenvectors as a fixed reference each step.
               eigh's backward has 1/(lambda_i - lambda_j) terms, so gradients through
               near-degenerate B eigenvectors are unstable; the squared/quartic cosines
               make the loss sign-invariant, but not degeneracy-invariant.
    """
    S_A, S_B = _cov(h_A), _cov(h_B)

    evals_A, evecs_A = torch.linalg.eigh(S_A)       # ascending
    a = evecs_A[:, -1]                               # A's top principal axis
    conc = evals_A[-1] / (evals_A.sum() + eps)       # fraction of A's variance on a

    _, evecs_B = torch.linalg.eigh(S_B)
    Q_B = evecs_B[:, -k:]                            # B's top-k principal axes
    if detach_B_axes:
        Q_B = Q_B.detach()

    c = Q_B.T @ a                                    # cosines between a and each B axis
    rho = (c ** 2).sum()
    ipr = (c ** 4).sum() / (rho ** 2 + eps)
    # When rho ~ 0 (rho^2 << eps) the eps dominates, ipr -> 0 and scramble would go
    # negative, i.e. the loss would *reward* collapsing to orthogonal. Clamp it.
    # Equiangularity is meaningless at rho = 0 anyway: use w_scramble=0 for rho_target=0.
    scramble = ((k * ipr - 1) / (k - 1)).clamp_min(0.0)

    loss = (w_conc * (1 - conc)
            + w_overlap * (rho - rho_target) ** 2
            + w_scramble * scramble)

    stats = {
        "conc": conc.item(),
        "rho": rho.item(),
        "scramble": scramble.item(),
        "angles_deg": torch.rad2deg(torch.arccos(c.abs().clamp(max=1))).tolist(),
        "target_angle_deg": torch.rad2deg(torch.arccos(
            torch.tensor(rho_target / k).sqrt())).item(),
    }
    return loss, stats


if __name__ == "__main__":
    # Sanity check: A and B are linear read-ins of the SAME latent process z,
    # plus channel-specific noise. Optimise the read-in weights on the loss alone
    # and check that A's axis ends up equiangular to B's axes at the target overlap.
    torch.manual_seed(0)
    n, d, k, T = 16, 6, 4, 2000
    z = torch.randn(T, d)                            # shared generative process
    W_A = torch.nn.Parameter(torch.randn(d, n) * 0.3)
    W_B = torch.nn.Parameter(torch.randn(d, n) * 0.3)
    opt = torch.optim.Adam([W_A, W_B], lr=1e-2)

    for rho_target in (1.0, 0.5):
        with torch.no_grad():
            W_A.normal_(0, 0.3); W_B.normal_(0, 0.3)
        for step in range(3000):
            h_A = z @ W_A + 0.05 * torch.randn(T, n)
            h_B = z @ W_B + 0.05 * torch.randn(T, n)
            loss, s = equiangular_separation_loss(h_A, h_B, k, rho_target=rho_target)
            opt.zero_grad(); loss.backward(); opt.step()
        print(f"rho_target={rho_target}: conc={s['conc']:.3f} rho={s['rho']:.3f} "
              f"scramble={s['scramble']:.4f}")
        print(f"   angles to B axes: {[round(x, 1) for x in s['angles_deg']]}  "
              f"(target {s['target_angle_deg']:.1f})")
