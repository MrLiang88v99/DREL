"""Standalone relation-aware evidential classifier. Requires only PyTorch."""

import torch
from torch import nn


class Net(nn.Module):
    """Encode V views. Class logits allocate the evidence mass estimated from view pairs."""

    def __init__(self, dims, k):
        super().__init__()
        if len(dims) < 2 or k < 2:
            raise ValueError("Need at least two views and two classes.")
        self.enc = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(d, 128),
                    nn.LayerNorm(128),
                    nn.ReLU(),
                    nn.Dropout(0.1),
                    nn.Linear(128, 64),
                    nn.LayerNorm(64),
                    nn.ReLU(),
                )
                for d in dims
            ]
        )
        self.readout = nn.Linear(64, k)
        self.pairs = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU()
        )
        self.k = k
        self.strength = nn.Sequential(
            nn.Linear(64, 128), nn.LayerNorm(128), nn.ReLU(), nn.Linear(128, 1)
        )
        self.register_buffer("ij", torch.triu_indices(len(dims), len(dims), 1))

    def amount(self, h):
        # Symmetric pair features, pooled over all unordered pairs.
        a, b = h[:, self.ij[0]], h[:, self.ij[1]]
        r = self.pairs(torch.cat([(a - b).abs(), a * b], -1))
        z = self.strength(torch.cat([r.mean(1), r.amax(1)], -1))
        return self.k * nn.functional.softplus(z), r

    def forward(self, x, training_outputs=False, parts=False):
        h = torch.stack([enc(z) for enc, z in zip(self.enc, x)], 1)
        logits = self.readout(h)
        q = logits.mean(1).softmax(-1)
        E, r = self.amount(h)
        f = E * q
        if training_outputs:
            # Same features and same strength network, detached solely for rank.
            # Clean EDL still updates both the semantic and strength paths.
            E_rank, _ = self.amount(h.detach())
            return f, nn.functional.softplus(logits).transpose(0, 1), E_rank[:, 0]
        if parts:
            return f, q, E[:, 0]
        return f


class Relation(nn.Module):
    """Inference on raw, aligned views using checkpoint-specific training statistics."""

    def __init__(self, file, device="cpu"):
        super().__init__()
        state = torch.load(file, map_location="cpu", weights_only=True)
        self.dims, self.k = state["dims"], state["k"]
        self.dataset, self.seed = state["dataset"], state["seed"]
        self.encoders = Net(self.dims, self.k)
        self.encoders.load_state_dict(state["net"], strict=True)
        for i, (lo, span) in enumerate(zip(state["lo"], state["span"])):
            self.register_buffer("low" + str(i), lo)
            self.register_buffer("span" + str(i), span)
        self.to(device)
        self.eval()

    def normalize(self, raw_views):
        if len(raw_views) != len(self.dims):
            raise ValueError("Unexpected view count")
        if len(set(len(v) for v in raw_views)) != 1:
            raise ValueError("All views must share a batch dimension")
        xs = []
        for i, (x, d) in enumerate(zip(raw_views, self.dims)):
            lo = getattr(self, "low" + str(i))
            span = getattr(self, "span" + str(i))
            x = torch.as_tensor(x, device=lo.device, dtype=lo.dtype)
            if x.ndim != 2 or x.shape[1] != d:
                raise ValueError(f"View {i} should have shape (batch, {d})")
            xs.append(
                torch.where(
                    span == 0,
                    torch.zeros_like(x),
                    (x - lo) / torch.where(span > 0, span, torch.ones_like(span)),
                )
            )
        return xs

    @torch.no_grad()
    def forward(self, raw_views):
        f = self.encoders(self.normalize(raw_views))
        alpha = f + 1
        S = alpha.sum(-1)
        return {
            "class_id": alpha.argmax(-1),
            "p": alpha / S[:, None],
            "u": self.k / S,
            "alpha": alpha,
        }
