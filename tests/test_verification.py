import unittest
import numpy as np
from fl_mllab import fm,lora,drifting_demo
from fl_mllab.partitions import make_partition,validate_manifest
from fl_mllab.numpy_reference import drift_reference


class VerificationTests(unittest.TestCase):
    def test_fm_synchronized_equals_pooled(self):
        r=fm.demo()['results']
        self.assertLess(r['skew_e1']['distance_to_central'],1e-12)
        self.assertLess(r['iid_e5']['distance_to_central'],1e-12)
        self.assertGreater(r['skew_e5']['distance_to_central'],1e-6)

    def test_lora_covariance_identity(self):
        rng=np.random.default_rng(8)
        a=rng.normal(size=(3,2,5)); b=rng.normal(size=(3,4,2))
        self.assertLess(lora.compare_factors(a,b,[.1,.3,.6])['identity_max_abs_error'],1e-12)
        self.assertLess(lora.compare_factors(np.repeat(a[:1],3,0),b)['absolute_error'],1e-12)
        with self.assertRaises(ValueError): lora.compare_factors(a,b,[1,1,1])

    def test_drifting_finite_and_repeatable(self):
        r=drifting_demo.demo(0)
        self.assertEqual(r,drifting_demo.demo(0))
        self.assertGreater(r['relative_displacement_error'],0)
        self.assertLessEqual(abs(r['cosine']),1+1e-12)
        rng=np.random.default_rng(0)
        loss,stats=drift_reference(rng.normal(size=(1,4,3)),rng.normal(size=(1,8,3)))
        self.assertTrue(np.isfinite(loss).all())
        self.assertEqual(stats['field_r'].shape,(3,1,4,3))

    def test_partition(self):
        labels=np.repeat(np.arange(3),20)
        features=np.random.default_rng(0).normal(size=(60,3))
        for mode in ['IID','Dirichlet','FS']:
            kwargs={'features':features} if mode=='FS' else {}
            a=make_partition(labels,4,mode,seed=1,**kwargs)
            self.assertTrue(validate_manifest(a,labels))
            self.assertEqual(a,make_partition(labels,4,mode,seed=1,**kwargs))
