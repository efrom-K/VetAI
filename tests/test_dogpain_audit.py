import unittest
from research.audit_dogpain import split_audit

class GroupSplit(unittest.TestCase):
    def test_group_disjoint_and_repeatable(self):
        groups = [str(x) for x in range(20) for _ in range(8)]
        a = split_audit(groups, 42)
        self.assertEqual(a, split_audit(groups, 42))
        self.assertGreater(a["row_split_subject_overlap"], 0)
        self.assertEqual(a["group_split_subject_overlap"], 0)
        self.assertEqual(a["group_split_train_subjects"] + a["group_split_test_subjects"], 20)
        self.assertEqual(a["group_split_test_rows"], 32)
