from dataclasses import replace
import unittest
from research.note_privacy import Span, audit_partitions, detect, evaluate, paper_row, redact_candidate
from research.benchmark_note_privacy import synthetic


class NotePrivacy(unittest.TestCase):
    def row(self, spans, text="Unknown synthetic sample"):
        return paper_row({"text": text, "savsnet_id": 1, "anonymisation_ner_entities": spans})

    def test_offsets_and_labels(self):
        for spans in ([[-1, 1, "PER"]], [[0, 100, "PER"]], [[0, 2, "???"]],
                      [[0, 5, "LOC"], [1, 3, "PER"]], [[0, 1, "PER"], [0, 1, "PER"]]):
            with self.assertRaises(ValueError):
                self.row(spans)
        self.assertEqual(self.row([[0, 7, "PER"]]).spans, (Span(0, 7, "PER"),))

    def test_no_invented_groups(self):
        note = self.row([])
        audit = audit_partitions([[note]])
        self.assertIsNone(audit["patient_overlap"])
        self.assertIsNone(audit["clinic_overlap"])
        self.assertNotIn("Unknown synthetic sample", repr(note))

    def test_overlap_rejected(self):
        a = replace(self.row([]), clinic="a", patient="p")
        for b in (replace(a, consult="2"), replace(a, consult="2", clinic="b"),
                  replace(a, consult="2", patient="q"), replace(a, patient="q", clinic="b")):
            with self.assertRaises(ValueError):
                audit_partitions([[a], [b]])

    def test_redact_merged_and_unicode(self):
        self.assertEqual(redact_candidate("aébc z", [Span(1, 3, "PER"), Span(2, 4, "LOC")]), "a[REDACTED] z")
        t = "Owner: Fable North. Mail sample@example.invalid."
        masked = redact_candidate(t, detect(t))
        self.assertNotIn("Fable North", masked)
        self.assertNotIn("sample@example.invalid", masked)

    def test_url_format(self):
        text = "Visit https://example.invalid/path."
        spans = detect(text)
        self.assertIn("https://example.invalid/path", {text[x.start:x.end] for x in spans})
        self.assertEqual(redact_candidate(text, spans), "Visit [REDACTED].")

    def test_synthetic_holdout_and_aggregate(self):
        parts = synthetic()
        self.assertEqual(audit_partitions(parts.values())["patient_overlap"], 0)
        a, b = [evaluate(parts["holdout"], mode) for mode in ("basic", "context")]
        self.assertGreater(b["exact_span_micro"]["recall"], a["exact_span_micro"]["recall"])
        self.assertGreater(b["privacy"]["partly_or_fully_unmasked_entities"], 0)
        self.assertTrue(b["human_review_required"])
        self.assertFalse(b["certified_anonymous"])
        self.assertNotIn("sample2@example.invalid", str(b))
