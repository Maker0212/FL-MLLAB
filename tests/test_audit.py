import tempfile
import unittest
from pathlib import Path
import numpy as np
try:
    import torch
    import scipy
except ImportError:
    torch=None


class IdentityTests(unittest.TestCase):
    def test_model_fingerprint(self):
        from fl_mllab.training.model_identity import fingerprint
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); (root/"unet").mkdir()
            p=root/"unet"/"weights";p.write_bytes(b"one")
            a=fingerprint(root,["unet"])
            self.assertEqual(a,fingerprint(root,["unet"]))
            p.write_bytes(b"two")
            self.assertNotEqual(a,fingerprint(root,["unet"]))
            with self.assertRaises(ValueError):fingerprint(root,["missing"])


@unittest.skipIf(torch is None,"optional training dependencies")
class AuditTests(unittest.TestCase):
    def test_federated_weighted_loss_and_shapes(self):
        from fl_mllab.training.federated import FederatedTrainer,weighted_mean
        model=torch.nn.Linear(1,1,bias=False);model.weight.data.zero_()
        trainer=FederatedTrainer(model,iter([.25,.75]),lr=.1)
        loss=trainer.round(lambda m,c,s:(m(torch.ones(1,1))-(c+1)).square().mean())
        self.assertAlmostEqual(loss,3.25)
        with self.assertRaises(ValueError):weighted_mean([{"x":torch.zeros(2)},{"x":torch.zeros(1)}],[.5,.5])

    def test_private_upload_validation(self):
        from fl_mllab.personalization.private_block import aggregate,merge
        with self.assertRaises(ValueError):aggregate([{"mid_block.x":torch.zeros(1)}],[1.])
        with self.assertRaises(ValueError):aggregate([{"x":torch.zeros(1)},{"x":torch.ones(1)}],[-1.,2.])
        with self.assertRaises(ValueError):merge({"mid_block.x":torch.zeros(1)},{})

    def test_metrics_validation(self):
        from fl_mllab.evaluation.feature_metrics import fd,gaussian_fd,kid,precision_recall
        x=np.arange(12,dtype=float).reshape(6,2)
        self.assertLess(fd(x,x)[0],1e-5)
        self.assertLess(gaussian_fd(np.zeros(2),np.eye(2),np.zeros(2),np.eye(2),method="sqrtm")[0],1e-10)
        with self.assertRaises(ValueError):kid(x,x,subsets=0,subset_size=2)
        with self.assertRaises(ValueError):precision_recall(x,x,chunk=0)
        with self.assertRaises(ValueError):gaussian_fd(np.zeros(2),np.eye(1),np.zeros(2),np.eye(1))

    def test_copy_audit_chunk_boundary(self):
        from fl_mllab.privacy.copy_detector import Reference,to_flat
        x=np.random.default_rng(1).integers(0,256,(260,32,32,3),dtype=np.uint8)
        ref=Reference(x,np.arange(len(x)),"cpu")
        q=to_flat(x[[0,259]])
        a,b,g1,g2=ref.brute_top2(q)
        np.testing.assert_array_equal(g1,[0,259])
        np.testing.assert_allclose(a,0)
        self.assertTrue(np.all(b>0))
        with self.assertRaises(ValueError):Reference(x,np.arange(len(x))[:,None],"cpu")
