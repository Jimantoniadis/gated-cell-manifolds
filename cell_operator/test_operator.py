import unittest
import torch
from example import fixture


class TestProjection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.layer, cls.selector, cls.x, cls.z, cls.codes, cls.offsets = fixture()

    def test_bypass_and_slice(self):
        base = self.layer.base(self.x)
        self.assertTrue(torch.equal(base, self.layer(self.x, torch.zeros(len(self.x),2))))
        result = self.layer(self.x, self.codes[:len(self.x)])
        self.assertTrue(torch.equal(base[:,[0,3,4]], result[:,[0,3,4]]))
        self.assertFalse(self.layer.blocks.requires_grad)
        self.assertFalse(any(p.requires_grad for p in self.layer.base.parameters()))

    def test_hybrid_and_token_specificity(self):
        a = torch.tensor([[.7,.3],[0.,1.]])
        w = self.layer.working_weights(a)
        torch.testing.assert_close(w[0], .7*self.layer.blocks[0]+.3*self.layer.blocks[1])
        torch.testing.assert_close(w[1], self.layer.blocks[1])
        self.assertFalse(torch.equal(w[0],w[1]))
        self.assertEqual(w.shape,(2,2,16,15))

    def test_joint_selector_and_functions(self):
        selected = self.selector(self.z)
        self.assertLess((selected-self.codes).abs().max().item(), .02)
        for code, target in zip(selected.chunk(3)[:2], self.offsets):
            y = (self.layer(self.x, code)-self.layer.base(self.x))[:,1:3]
            self.assertLess((y-target).square().mean().sqrt().item(), .04)


if __name__ == "__main__":
    unittest.main()
