"""Two small sequential fits. All inputs and target residuals are synthetic."""
import torch
from torch import nn
from gated_cell import GatedProjection, Selector


def fixture():
    torch.manual_seed(29)
    layer = GatedProjection(nn.Linear(32, 5), 1, 3)
    x = torch.randn(8, 32)
    base = layer.base(x)
    # Only the chosen two channels receive adjustments. Three address families
    # represent function 1, function 2 and the unchanged host respectively.
    z = torch.eye(3).repeat_interleave(len(x), dim=0)
    codes = torch.tensor([[1.,0.],[0.,1.],[0.,0.]]).repeat_interleave(len(x),0)
    offsets = [torch.tensor([.45, -.15]), torch.tensor([-.20, .30])]
    for i, offset in enumerate(offsets):
        old = layer.blocks.clone()
        layer.acquire(x, base[:, 1:3]+offset)
        assert torch.equal(old, layer.blocks[:i])
        keep = torch.arange(3).repeat_interleave(len(x)) != 1 if i == 0 else torch.ones(len(z),dtype=torch.bool)
        selector = Selector.fit(z[keep], codes[keep, :i+1])
        print("After fit", i+1, "first address code", selector(z[:1]).tolist()[0])
    return layer, selector, x, z, codes, offsets


if __name__ == "__main__":
    torch.set_num_threads(1)
    layer, selector, x, z, codes, offsets = fixture()
    selected = selector(z)
    output = layer(x.repeat(3,1), selected)
    print("Code RMS error on calibration addresses:", (selected-codes).square().mean().sqrt().item())
    for group, expected in zip(output.chunk(3), offsets+[torch.zeros(2)]):
        delta = (group-layer.base(x))[:,1:3]
        print("Mean correction:", delta.mean(0).tolist(), "target:", expected.tolist())
    print("The code [0.7, 0.3] produces a different working row at a single position:")
    print(layer.working_weights(torch.tensor([[.7,.3]]))[0,0,0,:5].tolist())
