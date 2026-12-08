import copy
import unittest

import numpy as np

from fl_mllab.partitions import make_partition, validate_manifest


class PartitionTests(unittest.TestCase):
    def test_iid_and_dirichlet_exact_cover_reproducible(self):
        labels=np.repeat(np.arange(5),37)
        for mode in ["IID","Dirichlet"]:
            a=make_partition(labels,10,mode,seed=13)
            b=make_partition(labels,10,mode,seed=13)
            self.assertEqual(a,b)
            self.assertTrue(validate_manifest(a,labels))
            np.testing.assert_array_equal(np.sum([r["label_histogram"] for r in a["clients"]],axis=0),np.full(5,37))
            if mode=="IID": self.assertLessEqual(max(r["n"] for r in a["clients"])-min(r["n"] for r in a["clients"]),1)
            bad=copy.deepcopy(a)
            bad["clients"][0]["indices"].append(0)
            with self.assertRaisesRegex(ValueError,"exactly once"): validate_manifest(bad,labels)

    def test_fs_uses_each_class_features_and_real_cluster_proportions(self):
        rng=np.random.RandomState(2)
        labels=np.repeat([0,1],40)
        features=np.concatenate([rng.normal(-8,.05,(30,2)),rng.normal(8,.05,(10,2)),
                                 rng.normal(-3,.05,(10,2)),rng.normal(3,.05,(30,2))])
        manifest=make_partition(labels,2,"FS",features=features,seed=10)
        for label,ratios in manifest["class_group_proportions"].items():
            np.testing.assert_allclose(sorted(ratios),[.25,.75])
            self.assertEqual(len(manifest["class_group_centers"][label]),2)
        self.assertIsNotNone(manifest["feature_sha256"])
        self.assertEqual(len(manifest["sample_group_ids"]),80)
        self.assertEqual(manifest,make_partition(labels,2,"FS",features=features,seed=10))

    def test_fs_identical_features_are_disclosed_and_small_classes_rejected(self):
        labels=np.zeros(8,np.int64)
        manifest=make_partition(labels,4,"FS",features=np.ones((8,3)))
        self.assertEqual(manifest["class_group_diagnostics"]["0"]["distinct_feature_rows"],1)
        self.assertEqual(manifest["empty_clients"],[])
        with self.assertRaisesRegex(ValueError,"at least K"):
            make_partition(labels,9,"FS",features=np.ones((8,3)))


if __name__=="__main__": unittest.main()
