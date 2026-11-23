# %% [markdown]
# ## model.py: SimpleKAN and the MLP baselines (same widths / parameter-matched)
#
# paper10: Simple KAN (pure Kolmogorov-Arnold network on beat features). No inter-patient
#   KAN paper exists; method from Z. Liu et al., "KAN: Kolmogorov-Arnold Networks,"
#   ICLR 2025, arXiv:2404.19756.
#
# SimpleKAN: KANLinear(42 -> 32) -> LN -> tanh -> KANLinear(32 -> 16) -> LN -> tanh
#            -> KANLinear(16 -> K); grid 5, cubic splines, grid range [-1, 1],
#            SiLU base branch.  ~17 k parameters (each edge = 5 + 3 spline
#            coefficients + 1 base weight = 9 x an MLP weight).
# Between layers: LayerNorm keeps the scale fixed; LayerNorm alone gives unit
# variance, i.e. ~1/3 of the activations OUTSIDE [-1, 1] where the splines are
# flat, so tanh follows it (ASSUMPTION / deviation from "LayerNorm between
# layers": `between: layernorm` is the literal option).
# Regulariser: L1 + entropy of the mean |phi_ij| per layer, weight 1e-4 ([A]),
# returned as out['reg'] and added to the loss by the engine.
# K1 baselines: MLP 42-32-16-K (same widths; ~2 k params) and an MLP widened
# to the KAN's parameter count (h1 = 2 h2, solved for the closest count).

# %%
import torch
import torch.nn as nn

try:
    from .kan import KANLinear
except ImportError:
    from kan import KANLinear


class SimpleKAN(nn.Module):
    def __init__(self, n_in: int, widths, K: int, grid: int = 5, order: int = 3, between: str = "layernorm_tanh",
                 reg_weight: float = 1e-4, entropy_weight: float = 1.0):
        super().__init__()
        dims = [n_in] + list(widths) + [K]
        self.layers = nn.ModuleList([KANLinear(a, b, grid, order) for a, b in zip(dims[:-1], dims[1:])])
        self.norms = nn.ModuleList([nn.LayerNorm(b) for b in dims[1:-1]])
        self.between = between
        self.reg_weight, self.entropy_weight = reg_weight, entropy_weight

    def _act(self, k, z):
        z = self.norms[k](z)
        return torch.tanh(z) if self.between == "layernorm_tanh" else z

    def forward(self, batch, **kw):
        x = batch["feats"]
        reg = self.training and self.reg_weight > 0
        for k, layer in enumerate(self.layers):
            x = layer(x, reg=reg)
            if k < len(self.layers) - 1:
                x = self._act(k, x)
        out = {"logits": x}
        if reg:
            r = sum(l.last_reg[0] + self.entropy_weight * l.last_reg[1] for l in self.layers)
            out["reg"] = self.reg_weight * r
        return out

    @torch.no_grad()
    def layer_inputs(self, x):
        """Inputs to every KAN layer for feature matrix x (grid extension, pruning, LUT)."""
        ins = []
        for k, layer in enumerate(self.layers):
            ins.append(x)
            x = layer(x)
            if k < len(self.layers) - 1:
                x = self._act(k, x)
        return ins

    @torch.no_grad()
    def extend_grid(self, x, new_size: int):
        for layer, xin in zip(self.layers, self.layer_inputs(x)):
            layer.extend_grid(xin, new_size)

    def set_grid_size(self, new_size: int):
        for layer in self.layers:
            layer.set_grid_size(new_size)

    @torch.no_grad()
    def edge_importance(self, x):
        """mean |phi_ij| over the inputs x, per layer: list of (in, out)."""
        return [layer.edge_values(xin).abs().mean(0) for layer, xin in zip(self.layers, self.layer_inputs(x))]


def mlp(n_in, widths, K, act=nn.SiLU):
    dims = [n_in] + list(widths) + [K]
    mods = []
    for a, b in zip(dims[:-2], dims[1:-1]):
        mods += [nn.Linear(a, b), nn.LayerNorm(b), act()]
    mods.append(nn.Linear(dims[-2], K))
    return nn.Sequential(*mods)


class MLPNet(nn.Module):
    def __init__(self, n_in, widths, K):
        super().__init__()
        self.net = mlp(n_in, widths, K)

    def forward(self, batch, **kw):
        return {"logits": self.net(batch["feats"])}


def n_params(m) -> int:
    return sum(p.numel() for p in m.parameters())


def matched_widths(n_in: int, K: int, target: int):
    """Widths (h, h // 2) whose MLP parameter count is closest to target."""
    best = None
    for h in range(8, 2048):
        n = n_params(MLPNet(n_in, [h, h // 2], K))
        if best is None or abs(n - target) < abs(best[1] - target):
            best = ([h, h // 2], n)
        if n > target:
            break
    return best[0]


def build_model(cfg: dict, K: int, split=None) -> nn.Module:
    m = cfg["model"]
    n_in = int(split.arrays["feats"].shape[1]) if split is not None else int(m.get("n_in", 42))
    widths = [int(w) for w in m.get("widths", [32, 16])]
    head = m.get("head", "kan")
    kan = SimpleKAN(n_in, widths, K, int(m.get("grid", 5)), int(m.get("spline_order", 3)),
                    m.get("between", "layernorm_tanh"), float(m.get("reg_weight", 1e-4)),
                    float(m.get("entropy_weight", 1.0)))
    if head == "kan":
        return kan
    if head == "mlp":
        return MLPNet(n_in, widths, K)
    if head == "mlp_matched":
        return MLPNet(n_in, matched_widths(n_in, K, n_params(kan)), K)
    raise ValueError(head)
