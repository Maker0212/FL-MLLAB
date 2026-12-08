import unittest
import numpy as np
try:
    import torch
except ImportError:
    torch=None


@unittest.skipIf(torch is None,"optional PyTorch not installed")
class ExtendedTests(unittest.TestCase):
    def test_clipping(self):
        from fl_mllab.privacy.clipping import clipped_mean
        g={"a":torch.tensor([[3.,4.],[.3,.4]])}
        v,d=clipped_mean(g,1.)
        torch.testing.assert_close(v["a"],torch.tensor([.45,.6]))
        self.assertEqual(d["clipped_fraction"],.5)

    def test_one_step_and_site_model(self):
        from fl_mllab.training.distill import OneStepStudent
        from fl_mllab.personalization.run_personalized_fm import SiteVelocity
        from fl_mllab.personalization.private_block import split,merge
        torch.set_num_threads(1)
        z=torch.randn(2,3,32,32)
        s=OneStepStudent(True,width=16)
        self.assertEqual(s(z,torch.tensor([0,1])).shape,z.shape)
        m=SiteVelocity(width=16)
        shared,private=split(m.state_dict())
        self.assertTrue(private)
        self.assertTrue(all(k.startswith("mid_block.") for k in private))
        m.load_state_dict(merge(shared,private))
        self.assertEqual(m(z,torch.ones(2)).shape,z.shape)
