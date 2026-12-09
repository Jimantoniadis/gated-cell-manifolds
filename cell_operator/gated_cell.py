"""One frozen linear projection with token-conditioned quadratic corrections.

A pedagogical CPU reference for the retained-function variant.  Inputs are
[tokens, width]. A caller processing separate sequences must keep their
reference states separate. No language data or pretrained weights are bundled.
"""
import torch
from torch import nn


class GatedProjection(nn.Module):
    def __init__(self, base, start=0, stop=None, seed=17):
        super().__init__()
        stop = base.out_features if stop is None else stop
        if not 0 <= start < stop <= base.out_features or base.in_features < 32:
            raise ValueError("Specify a nonempty output slice and at least 32 inputs")
        self.base = base.requires_grad_(False)
        self.start, self.stop = start, stop
        rng = torch.Generator().manual_seed(seed)
        q = torch.linalg.qr(torch.randn(base.in_features, 32, generator=rng)).Q
        self.register_buffer("proj", q.T.contiguous())
        n = stop - start
        ids = torch.stack([torch.randperm(32, generator=rng)[:4] for _ in range(n * 16)])
        self.register_buffer("indices", ids.view(n, 16, 4))
        self.register_buffer("blocks", torch.empty(0, n, 16, 15))

    def features(self, x):
        u = ((torch.tanh(x @ self.proj.T) + 1) / 2)[:, self.indices]
        products = torch.stack([u[..., i]*u[..., j] for i in range(4)
                                for j in range(i+1, 4)], -1)
        return torch.cat([u, u.square(), products, torch.ones_like(u[..., :1])], -1)

    def acquire(self, x, y, steps=100, lr=0.01):
        """Learn one new private residual. Prior blocks are absent from the optimiser."""
        if steps < 1 or y.shape != (len(x), self.stop - self.start):
            raise ValueError("Target must cover exactly the corrected output slice")
        with torch.no_grad():
            phi = self.features(x)
            residual = y - self.base(x)[:, self.start:self.stop]
        block = nn.Parameter(self.blocks.new_zeros(self.blocks.shape[1:]))
        opt = torch.optim.AdamW([block], lr=lr, weight_decay=0)
        for _ in range(steps):
            loss = ((torch.einsum('tofk,ofk->to', phi, block)/4 - residual)**2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        if not torch.isfinite(block).all():
            raise ValueError("Non-finite solution")
        self.blocks = torch.cat([self.blocks, block.detach()[None]], 0)

    def working_weights(self, codes):
        if codes.ndim != 2 or codes.shape[1] != len(self.blocks):
            raise ValueError("One coordinate per gate is required")
        return torch.einsum('tg,gofk->tofk', codes, self.blocks)

    def forward(self, x, codes):
        if len(x) != len(codes):
            raise ValueError("One code per local input is required")
        raw = self.base(x)
        working = self.working_weights(codes)
        delta = (self.features(x)*working).sum(dim=(-1,-2))/4
        return torch.cat([raw[:, :self.start], raw[:, self.start:self.stop]+delta,
                          raw[:, self.stop:]], dim=1)


class Selector(nn.Module):
    """A fitted, signed function code. Each compilation uses all retained addresses."""
    def __init__(self, addresses, gates):
        super().__init__()
        self.register_buffer("mu", addresses.mean(0).detach())
        self.register_buffer("scale", addresses.std(0, unbiased=False).clamp_min(1e-6).detach())
        self.net = nn.Sequential(nn.Linear(addresses.shape[1],64),nn.Tanh(),
                                 nn.Linear(64,64),nn.Tanh(),nn.Linear(64,64),
                                 nn.Tanh(),nn.Linear(64,gates))
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
        nn.init.zeros_(self.net[-1].weight)

    def forward(self, addresses):
        return self.net((addresses - self.mu)/self.scale)

    @classmethod
    def fit(cls, addresses, targets, steps=300):
        model = cls(addresses, targets.shape[1])
        opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0)
        for _ in range(steps):
            opt.zero_grad()
            loss = (model(addresses.detach()) - targets.detach()).square().mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1)
            opt.step()
        return model.eval().requires_grad_(False)
