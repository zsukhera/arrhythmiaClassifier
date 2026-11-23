# %% [markdown]
# ## kan.py: KANLinear (efficient-kan formulation) + grid extension + regulariser + pruning masks
#
# paper10: Simple KAN (pure Kolmogorov-Arnold network on beat features). No inter-patient
#   KAN paper exists; method from Z. Liu et al., "KAN: Kolmogorov-Arnold Networks,"
#   ICLR 2025, arXiv:2404.19756.
# SOURCE: b_splines() and the KANLinear parameter layout are copied from
#   HasanML/paper4/src/kan.py (keep the two in sync); grid extension, the
#   L1 + entropy regulariser, edge masks and edge evaluation are added here.
#
# Kolmogorov-Arnold theorem (two sentences): every continuous function of n
# variables on a bounded domain can be written as a finite sum of continuous
# functions of ONE variable applied to sums of other one-variable functions,
# f(x) = sum_q Phi_q( sum_p phi_{q,p}(x_p) ).  So in principle only univariate
# functions and addition are needed, and a KAN learns those univariate
# functions instead of fixing them.
# Edges vs nodes: an MLP puts a FIXED nonlinearity (ReLU) on each node and
# learns only linear weights on the edges; a KAN puts a LEARNABLE univariate
# function phi_ij on every edge i -> j and the node just sums:
#     y_j = sum_i phi_ij(x_i),   phi_ij(x) = w_ij SiLU(x) + sum_k c_ijk B_k(x)
# (SiLU "base" branch = a residual-like linear-ish path; B-spline branch = the
# learnable shape).  Each edge is a small curve you can plot and read.
# grid_size G = number of spline intervals on [-1, 1] (resolution of each
# curve); spline_order k = polynomial degree of the pieces (3 = cubic, smooth
# with continuous 2nd derivative).  Each edge has G + k spline coefficients
# plus one base weight, so a KAN layer costs ~(G + k + 1) x the weights of an
# MLP layer of the same width: 9x for G = 5, k = 3.
# B-spline bases are zero outside the grid: inputs beyond [-1, 1] are clamped
# for the spline branch (only the SiLU base branch sees the raw value), which
# is why the features are scaled into [-1, 1] and the hidden layers are
# LayerNorm -> tanh.
# Grid extension ([A]): refit a finer spline (G 5 -> 10) to the coarse one by
# least squares on sample inputs, then continue training: the coarse model is
# a warm start and the outputs stay (almost) unchanged right after the refit.
# Regulariser ([A]): L1 of the mean |phi_ij| over the batch plus the entropy of
# their distribution; it pushes most edges towards zero so the net can be pruned.

# %%
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def b_splines(x: torch.Tensor, grid: torch.Tensor, k: int) -> torch.Tensor:
    """Cox-de Boor B-spline bases: x (B, in), grid (in, n_knots) -> (B, in, G + k)."""
    x = x.unsqueeze(-1)
    bases = ((x >= grid[:, :-1]) & (x < grid[:, 1:])).to(x.dtype)
    at_end = (x[..., 0] == grid[:, -1])
    bases[..., -1] = torch.maximum(bases[..., -1], at_end.to(x.dtype))
    for d in range(1, k + 1):
        denom_l = grid[:, d:-1] - grid[:, :-(d + 1)]
        denom_r = grid[:, (d + 1):] - grid[:, 1:-d]
        safe_l = torch.where(denom_l == 0, torch.ones_like(denom_l), denom_l)
        safe_r = torch.where(denom_r == 0, torch.ones_like(denom_r), denom_r)
        cl = torch.where(denom_l == 0, torch.zeros_like(x), (x - grid[:, :-(d + 1)]) / safe_l)
        cr = torch.where(denom_r == 0, torch.zeros_like(x), (grid[:, (d + 1):] - x) / safe_r)
        bases = cl * bases[..., :-1] + cr * bases[..., 1:]
    return bases


def make_grid(in_features: int, grid_size: int, k: int, grid_range=(-1.0, 1.0)) -> torch.Tensor:
    h = (grid_range[1] - grid_range[0]) / grid_size
    g = torch.linspace(grid_range[0] - k * h, grid_range[1] + k * h, grid_size + 2 * k + 1)
    return g.unsqueeze(0).expand(in_features, -1).contiguous()


class KANLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, grid_size: int = 5, spline_order: int = 3,
                 grid_range=(-1.0, 1.0)):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.grid_size, self.spline_order, self.grid_range = grid_size, spline_order, tuple(grid_range)
        self.base_weight = nn.Parameter(torch.empty(out_features, in_features))
        self.spline_weight = nn.Parameter(torch.empty(in_features, out_features, grid_size + spline_order))
        self.register_buffer("grid", make_grid(in_features, grid_size, spline_order, grid_range))
        self.register_buffer("edge_mask", torch.ones(in_features, out_features))
        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5))
        nn.init.uniform_(self.spline_weight, -0.1 / grid_size, 0.1 / grid_size)
        self.last_reg = None

    def _clamp(self, x):
        return x.clamp(self.grid_range[0], self.grid_range[1])

    def edge_values(self, x: torch.Tensor) -> torch.Tensor:
        """phi_ij(x_i) for every edge: (B, in, out) (used by the regulariser, pruning, LUT)."""
        bases = b_splines(self._clamp(x), self.grid, self.spline_order)
        sp = torch.einsum("bik,iok->bio", bases, self.spline_weight)
        base = F.silu(x)[..., None] * self.base_weight.T[None]
        return (sp + base) * self.edge_mask[None]

    def forward(self, x: torch.Tensor, reg: bool = False) -> torch.Tensor:
        if reg:
            act = self.edge_values(x)
            a = act.abs().mean(0)                                      # (in, out)
            l1 = a.sum()
            p = a / (l1 + 1e-12)
            self.last_reg = (l1, -(p * torch.log(p + 1e-12)).sum())
            return act.sum(1)
        bases = b_splines(self._clamp(x), self.grid, self.spline_order)
        sw = self.spline_weight * self.edge_mask[..., None]
        bw = self.base_weight * self.edge_mask.T
        return F.linear(F.silu(x), bw) + torch.einsum("bik,iok->bo", bases, sw)

    @torch.no_grad()
    def extend_grid(self, x: torch.Tensor, new_size: int) -> None:
        """Least-squares refit of the spline branch on a finer grid (old knots are a
        subset of the new ones when new_size is a multiple, so the fit is ~exact)."""
        lo, hi = self.grid_range
        xs = torch.cat([self._clamp(x), torch.linspace(lo, hi, 256, device=x.device)[:, None].expand(-1, self.in_features)])
        old = torch.einsum("bik,iok->bio", b_splines(xs, self.grid, self.spline_order), self.spline_weight)
        grid_new = make_grid(self.in_features, new_size, self.spline_order, self.grid_range).to(x.device)
        Bn = b_splines(xs, grid_new, self.spline_order)                 # (N, in, n')
        coef = torch.empty(self.in_features, self.out_features, new_size + self.spline_order, device=x.device)
        for i in range(self.in_features):
            A = Bn[:, i]                                                  # (N, n')
            AtA = A.T @ A + 1e-8 * torch.eye(A.shape[1], device=x.device)
            coef[i] = torch.linalg.solve(AtA, A.T @ old[:, i]).T          # (out, n')
        self.grid_size = new_size
        self.grid = grid_new
        self.spline_weight = nn.Parameter(coef)

    def set_grid_size(self, new_size: int) -> None:
        """Re-create parameters for a given grid size (checkpoint restore)."""
        if new_size == self.grid_size:
            return
        dev = self.spline_weight.device
        self.grid_size = new_size
        self.grid = make_grid(self.in_features, new_size, self.spline_order, self.grid_range).to(dev)
        self.spline_weight = nn.Parameter(torch.zeros(self.in_features, self.out_features,
                                                      new_size + self.spline_order, device=dev))

    def extra_repr(self) -> str:
        return f"in={self.in_features}, out={self.out_features}, grid={self.grid_size}, k={self.spline_order}"
