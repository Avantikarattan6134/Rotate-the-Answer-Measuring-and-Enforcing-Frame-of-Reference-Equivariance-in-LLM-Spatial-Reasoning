"""SO(2)-equivariant Vector-Neuron head for FoREST-C (A4, Stage 1).

Vector features have shape (B, K, 2): K two-dimensional arrows per example.
A planar rotation R acts on every arrow at once. Each layer below commutes
with that action, so the whole head is equivariant by construction:
rotating the input arrows rotates the output arrow by the same angle.

Pipeline:  frozen-LLM hidden state h (B, d_model)
           -> proj (learned, NOT equivariant)  -> (B, K, 2)
           -> VNLinear / VNReLU trunk          -> (B, K, 2)
           -> VNLinear(K, 1), normalise         -> (B, 2) unit arrow
           -> arrow_to_deg                      -> heading in [0, 360)

References: Deng et al. 2021 (Vector Neurons).
"""

import torch
import torch.nn as nn


# ----------------------------------------------------------------------------
# Rotation utilities
# ----------------------------------------------------------------------------

def rot(alpha_deg):
    """Batch of 2x2 counter-clockwise rotation matrices.

    alpha_deg: (B,) angles in degrees  ->  (B, 2, 2)
    """
    a = torch.deg2rad(alpha_deg)
    c, s = torch.cos(a), torch.sin(a)
    row1 = torch.stack([c, -s], dim=-1)
    row2 = torch.stack([s, c], dim=-1)
    return torch.stack([row1, row2], dim=-2)


def rotate(x, R):
    """Apply R (B, 2, 2) to every arrow in x: (B, K, 2) -> (B, K, 2), or (B, 2) -> (B, 2)."""
    if x.dim() == 2:
        return torch.einsum("bj,bij->bi", x, R)
    return torch.einsum("bkj,bij->bki", x, R)


def arrow_to_deg(v):
    """(B, 2) arrows -> headings in degrees, [0, 360), CCW from +x."""
    return torch.rad2deg(torch.atan2(v[:, 1], v[:, 0])) % 360


def angular_error_deg(a_deg, b_deg):
    """Smallest angle between two headings, elementwise, in [0, 180]."""
    err = (a_deg - b_deg).abs() % 360
    return torch.minimum(err, 360 - err)


# ----------------------------------------------------------------------------
# Equivariant layers
# ----------------------------------------------------------------------------

class VNLinear(nn.Module):
    """Linear map across the K channels, shared over the 2 spatial dims. No bias (a bias would break equivariance)."""

    def __init__(self, k_in, k_out):
        super().__init__()
        self.w = nn.Linear(k_in, k_out, bias=False)

    def forward(self, x):                  # (B, k_in, 2) -> (B, k_out, 2)
        return self.w(x.permute(0, 2, 1)).permute(0, 2, 1)


class VNReLU(nn.Module):
    """Vector-Neuron ReLU: project each arrow q onto the half-plane defined by a learned direction d.

    If <q, d> >= 0 keep q, else remove the component of q along d.
    Rotating q rotates d identically, so the decision and the projection are equivariant.
    """

    def __init__(self, k):
        super().__init__()
        self.dir = VNLinear(k, k)

    def forward(self, q):                  # (B, K, 2) -> (B, K, 2)
        d = self.dir(q)
        d_unit = d / (torch.linalg.vector_norm(d, dim=-1, keepdim=True) + 1e-8)
        dot = (q * d_unit).sum(dim=-1, keepdim=True)
        return torch.where(dot >= 0, q, q - dot * d_unit)


class VNHead(nn.Module):
    """Frozen-LLM features -> unit arrow for the relatum-frame bearing."""

    def __init__(self, d_model, k=32, depth=2):
        super().__init__()
        self.k = k
        self.proj = nn.Linear(d_model, k * 2)
        blocks = []
        for _ in range(depth):
            blocks += [VNLinear(k, k), VNReLU(k)]
        self.trunk = nn.Sequential(*blocks)
        self.out = VNLinear(k, 1)

    def features(self, h):                 # (B, d_model) -> (B, K, 2)
        return self.proj(h).view(-1, self.k, 2)

    def head(self, x):                     # (B, K, 2) -> (B, 2) unit arrow
        v = self.out(self.trunk(x)).squeeze(1)
        return v / (torch.linalg.vector_norm(v, dim=-1, keepdim=True) + 1e-8)

    def forward(self, h):                  # (B, d_model) -> (B, 2)
        return self.head(self.features(h))


# ----------------------------------------------------------------------------
# Loss
# ----------------------------------------------------------------------------

def cosine_loss(pred_unit, target_deg):
    """1 - cos(angle between predicted arrow and target heading). Zero when aligned."""
    t = torch.deg2rad(target_deg)
    target = torch.stack([torch.cos(t), torch.sin(t)], dim=-1)
    return (1 - (pred_unit * target).sum(dim=-1)).mean()


# ----------------------------------------------------------------------------
# Checks
# ----------------------------------------------------------------------------

def check_equivariant(layer, k_in, n=4, atol=1e-5):
    """layer(R x) == R layer(x) for random x and R."""
    x = torch.randn(n, k_in, 2)
    R = rot(torch.rand(n) * 360)
    return torch.allclose(layer(rotate(x, R)), rotate(layer(x), R), atol=atol)


def check_head_equivariant(m, k, n=4):
    """Max angular discrepancy (deg) between head(R x) and R head(x)."""
    x = torch.randn(n, k, 2)
    R = rot(torch.rand(n) * 360)
    a = arrow_to_deg(m.head(rotate(x, R)))
    b = arrow_to_deg(rotate(m.head(x), R))
    return angular_error_deg(a, b).max().item()


def toy_fit(d_model=16, n=2000, k=8, steps=300, noise=0.1, seed=0):
    """Recover a heading from fake 'LLM features' that are a fixed linear image of the true arrow.

    Returns mean angular error in degrees after training. Stands in for the
    real LLM until features from Llama are available.
    """
    torch.manual_seed(seed)
    W_true = torch.randn(2, d_model)
    beta = torch.rand(n) * 360
    t = torch.deg2rad(beta)
    arrow = torch.stack([torch.cos(t), torch.sin(t)], dim=-1)
    h = arrow @ W_true + noise * torch.randn(n, d_model)

    m = VNHead(d_model, k=k)
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    for step in range(steps):
        opt.zero_grad()
        loss = cosine_loss(m(h), beta)
        loss.backward()
        opt.step()
        if step % 100 == 0:
            print(f"  step {step}: loss {loss.item():.4f}")
    with torch.no_grad():
        return angular_error_deg(arrow_to_deg(m(h)), beta).mean().item()


if __name__ == "__main__":
    # 1. rotation convention: 90 deg CCW sends +x to +y
    out = rotate(torch.tensor([[1.0, 0.0]]), rot(torch.tensor([90.0])))
    print("rot(90) @ [1,0] =", [round(v, 6) for v in out[0].tolist()],
          "PASS" if torch.allclose(out, torch.tensor([[0.0, 1.0]]), atol=1e-6) else "FAIL")

    # 2-3. layers
    print("VNLinear equivariant:", check_equivariant(VNLinear(8, 16), 8))
    print("VNReLU equivariant:  ", check_equivariant(VNReLU(8), 8))
    layer, x = VNReLU(8), torch.randn(4, 8, 2)
    print("VNReLU changes input:", not torch.allclose(layer(x), x))

    # 4. head
    m = VNHead(d_model=16, k=8)
    print("head output shape:", tuple(m(torch.randn(4, 16)).shape), "(expect (4, 2))")
    print(f"head max equivariance error: {check_head_equivariant(m, 8):.2e} deg (expect < 1e-3)")

    # 5. loss + training loop on toy data
    print("toy fit:")
    print(f"  mean angular error {toy_fit():.2f} deg (expect < 10)")
