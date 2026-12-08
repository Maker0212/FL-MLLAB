import unittest
import numpy as np
try:
    import torch
    import scipy
except ImportError:
    torch=None


@unittest.skipIf(torch is None,"optional training dependencies not installed")
class TrainingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        torch.set_num_threads(1)

    def test_federated_algorithms(self):
        from fl_mllab.training.federated import FederatedTrainer
        for method in ["fedavg","fedsgd","fedadam","fedprox"]:
            model=torch.nn.Linear(1,1,bias=False)
            model.weight.data.zero_()
            trainer=FederatedTrainer(model,[.25,.75],method,local_steps=1,lr=.1,server_lr=.1,prox_mu=.1 if method=="fedprox" else 0.)
            trainer.round(lambda m,c,s:(m(torch.ones(1,1))-torch.tensor([[float(c+1)]])).square().mean())
            self.assertGreater(float(model.weight.detach()),0)
            if method!="fedadam": self.assertAlmostEqual(float(model.weight.detach()),.35,places=6)

    def test_image_training(self):
        from fl_mllab.training.image_models import Velocity,Generator,fm_loss,fm_sample
        from fl_mllab.training.drifting import drift_loss
        x=torch.randn(2,3,32,32)
        v=Velocity(True,width=16)
        labels=torch.tensor([0,1])
        loss=fm_loss(v,x,labels); loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(fm_sample(v,x,steps=2,y=labels).shape,x.shape)
        g=Generator(zdim=8,width=16)
        loss=drift_loss(g(torch.randn(2,8)),x)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in g.parameters()))

    def test_original_lora_core(self):
        from fl_mllab.training.lora_core import LoRALinear,adapter,merge_fedex
        m=torch.nn.Sequential(LoRALinear(torch.nn.Linear(3,2),2,7,exact=True))
        a=adapter(m); b={k:v+1 for k,v in a.items()}
        expected=(a["0.B"]@a["0.A"]+b["0.B"]@b["0.A"])/2
        merge_fedex(m,[a,b])
        torch.testing.assert_close(m[0].delta+m[0].B@m[0].A,expected)

    def test_feature_and_private_components(self):
        from fl_mllab.evaluation.feature_metrics import fd,kid,precision_recall
        from fl_mllab.evaluation.class_coverage import class_coverage
        from fl_mllab.personalization.private_block import selfcheck
        x=np.random.default_rng(0).normal(size=(10,3))
        self.assertLess(fd(x,x)[0],1e-7)
        self.assertTrue(np.isfinite(kid(x,x,2,5,0)["mean"]))
        self.assertAlmostEqual(precision_recall(x,x,2)["recall"],1.)
        labels=np.repeat([0,1],5)
        self.assertEqual(class_coverage(labels,labels,x,x,2,2)["total_variation"],0)
        self.assertTrue(all(selfcheck({"weight":torch.zeros(1),"mid_block.weight":torch.ones(1)}).values()))

    def test_copy_detector(self):
        from fl_mllab.privacy.copy_detector import Reference,to_flat,flags,audit
        x=np.stack([np.zeros((32,32,3),np.uint8),np.full((32,32,3),255,np.uint8)])
        ref=Reference(x,[0,1],"cpu")
        q=to_flat(x[:1])
        self.assertTrue(flags(ref.top2(q))[0])
        self.assertTrue(audit(ref,q)["match"])
