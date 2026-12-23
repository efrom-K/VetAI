import math
import unittest
import numpy as np
from research.benchmark_dogpain import context, interval_radius, partitions, sex, target, weight, weighted_median


class PainResearch(unittest.TestCase):
    def test_strict_features(self):
        self.assertEqual(weight("12,5 kg"), 12.5)
        for s in ("", "12", "12 lbs", "pain words", "0 kg"):
            self.assertTrue(math.isnan(weight(s)))
        self.assertEqual(sex("F"), "female")
        self.assertEqual(context("Post-surgery"), "postoperative")
        self.assertEqual(context("something else"), "unknown")

    def test_rating_not_imputed(self):
        self.assertEqual(target("0"), 0)
        self.assertEqual(target("88"), 88)
        for x in (None, "n/a", "nan", "-1", "101"):
            self.assertIsNone(target(x))

    def test_group_split(self):
        rows = [(str(i), 12, "male", "unknown", 30) for i in range(30) for _ in range(i % 4 + 1)]
        splits = partitions(rows)
        groups = [set(r[0] for r in part) for part in splits]
        self.assertEqual([len(x) for x in groups], [18,6,6])
        self.assertEqual(sum(len(x) for x in splits), len(rows))
        self.assertFalse(groups[0] & groups[1] or groups[1] & groups[2] or groups[0] & groups[2])
        self.assertEqual(splits, partitions(rows))

    def test_equal_dog_weight_and_conformal_unit(self):
        self.assertEqual(weighted_median(np.array([1.,2.,9.]),np.array([.5,.5,1.])),2)
        groups = np.array(["a","a","b"])
        y = np.array([3.,10.,4.])
        pred = np.zeros(3)
        self.assertEqual(interval_radius(groups,y,pred,coverage=.5),10)
        self.assertTrue(math.isinf(interval_radius(groups,y,pred,coverage=.9)))
