import unittest
from research.preflight import preflight


class Gate(unittest.TestCase):
    def run_gate(self, x):
        return preflight(x, {"a", "b"})

    def test_payload_shape(self):
        for x in (None, {}, {"symptoms": []}, {"symptoms": {}, "notes": "private"}):
            self.assertEqual(self.run_gate(x)["reasons"], ["invalid_payload"])

    def test_none_or_zero(self):
        for x in ({}, {"a": 0}):
            self.assertEqual(self.run_gate({"symptoms": x})["reasons"], ["no_positive_mapped_features"])

    def test_mixed_unknown_not_silently_discarded(self):
        result = self.run_gate({"symptoms": {"a": 1, "private note": 1}})
        self.assertEqual(result["status"], "reject")
        self.assertEqual(result["reasons"], ["unmapped_features"])
        self.assertNotIn("private note", str(result))

    def test_no_pydantic_numeric_coercion(self):
        for value in ("1", True, 1.0, 2, None):
            result = self.run_gate({"symptoms": {"a": value}})
            self.assertEqual(result["invalid_value_count"], 1)
            self.assertEqual(result["known_positive_count"], 0)

    def test_well_formed_is_not_diagnostic(self):
        result = self.run_gate({"symptoms": {"a": 1, "b": 0}})
        self.assertEqual(result["status"], "schema_compatible")
        self.assertNotIn("top_diagnoses", result)

    def test_no_schema(self):
        with self.assertRaises(ValueError):
            preflight({}, set())
