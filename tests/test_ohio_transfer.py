import os
from pathlib import Path
import tempfile
import unittest
from research import ohio_transfer as experiment


class OhioTests(unittest.TestCase):
    def test_scale_and_repeated_dog(self):
        rows = experiment.parse_subject({"A":"dummy", "C":"4", "E":"10.2","AE":"2","AF":"4.5"})
        self.assertEqual(rows, [("ohio:dummy",10.2,"female","preoperative",20.0),
                                ("ohio:dummy",10.2,"female","postoperative",45.0)])

    def test_zero_not_missing_and_unknown_sex(self):
        rows = experiment.parse_subject({"A":"dummy", "C":"?", "E":"10","AE":"0","AF":"N/A"})
        self.assertEqual(len(rows),1)
        self.assertEqual((rows[0][2],rows[0][-1]),("unknown",0.0))

    def test_out_of_range(self):
        with self.assertRaises(ValueError):
            experiment.parse_subject({"A":"dummy","AE":"11"})

    def test_unrelated_fields_not_inputs(self):
        data = {"A":"dummy","E":"9 kg","AF":"1","C":"1"}
        import math
        self.assertTrue(math.isnan(experiment.parse_subject(data)[0][1]))
        data["E"]="9"
        self.assertEqual(experiment.parse_subject(data),experiment.parse_subject(dict(data,B="2",Z="999")))

    def test_no_group(self):
        with self.assertRaises(ValueError):
            experiment.parse_subject({"AE":"1"})

    def test_snapshot_guard(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/"blank";f.write_bytes(b"synthetic")
            with self.assertRaisesRegex(ValueError,"snapshot"):experiment.ohio_rows(f)

    @unittest.skipUnless(os.getenv("VETAI_BERN_XLSX") and os.getenv("VETAI_OHIO_XLSX"),"local public workbooks optional")
    def test_frozen_real_data(self):
        r=experiment.run(Path(os.environ["VETAI_BERN_XLSX"]),Path(os.environ["VETAI_OHIO_XLSX"]))
        self.assertEqual((r["fit_dogs"],r["interval_calibration_dogs"],r["eligible_external_dogs"],r["external_observations"]),(108,36,20,39))
        self.assertAlmostEqual(r["dog_mean_mae_baseline"],14.2375)
        self.assertAlmostEqual(r["dog_mean_mae_ridge"],12.8158480,places=5)
        self.assertEqual(r["covered_all_observations_dogs"],18)
