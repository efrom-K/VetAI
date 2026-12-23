import os
from pathlib import Path
import unittest
import numpy as np
from research import ohio_calibration as study


class CalibrationTests(unittest.TestCase):
    def test_group_disjoint_and_complete(self):
        groups = np.repeat(np.arange(20), 2)
        held = np.zeros(len(groups), dtype=int)
        first = list(study.fold_masks(groups))
        second = list(study.fold_masks(groups))
        for (fit, ca, te), other in zip(first, second):
            self.assertEqual([len(set(groups[m])) for m in (fit, ca, te)], [10, 9, 1])
            self.assertFalse((fit & ca | fit & te | ca & te).any())
            self.assertTrue((fit | ca | te).all())
            self.assertTrue(all(np.array_equal(a,b) for a,b in zip((fit,ca,te),other)))
            held[te] += 1
        self.assertTrue((held == 1).all())

    def test_locations_depend_only_on_fit(self):
        phase = np.array(study.PHASES * 3)
        fit = np.array([True,True,True,True,False,False])
        v = np.array([20,30,40,50,5,100], dtype=float)
        self.assertEqual(study.phase_location(v,phase,fit).tolist(), [30,40] * 3)
        v[~fit] = 9999
        self.assertEqual(study.phase_location(v,phase,fit).tolist(), [30,40] * 3)

    def test_review_gate_with_clipping_and_missing_inputs(self):
        g=np.array([0,0,1,1])
        phase=np.array(study.PHASES * 2)
        y=np.array([10,20,0,100])
        p=np.array([20,20,0,90])
        r=np.array([40,40,5,5])
        report=study.summarize(g,phase,y,p,r,np.array([True,False,True,False]))
        self.assertEqual(report["accepted"]["observations"],1)
        self.assertEqual(report["accepted"]["row_mae"],0)
        self.assertEqual(report["dogs_all_visits_covered"],1)
        self.assertEqual(report["rejected_observations"],3)

    @unittest.skipUnless(os.getenv("VETAI_BERN_XLSX") and os.getenv("VETAI_OHIO_XLSX"),"local public workbooks optional")
    def test_frozen_real_cohort(self):
        report=study.run(Path(os.environ["VETAI_BERN_XLSX"]),Path(os.environ["VETAI_OHIO_XLSX"]))
        self.assertFalse(report["independent_external_test"])
        self.assertFalse(report["clinical_release"])
        methods=report["methods"]
        self.assertAlmostEqual(methods["offset_ridge"]["dog_mean_mae"],9.10490470,places=5)
        self.assertAlmostEqual(methods["local_phase_median"]["dog_mean_mae"],9.1875)
        self.assertTrue(all(m["rejected_observations"] == 39 for m in methods.values()))
        self.assertTrue(all(m["accepted"]["row_mae"] is None for m in methods.values()))
