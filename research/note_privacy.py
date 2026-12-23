"""Offline veterinary note privacy research: candidate redactions, never anonymisation certification."""
from dataclasses import dataclass, field
import re
from collections import Counter
from typing import Iterable

LABELS = frozenset({"PER", "LOC", "TIME", "ORG", "MISC"})
MAX_CHARS = 100_000


@dataclass(frozen=True, order=True)
class Span:
    start: int
    end: int
    label: str


@dataclass(frozen=True)
class Note:
    text: str = field(repr=False)
    spans: tuple[Span, ...] = field(repr=False)
    consult: str = field(repr=False)
    patient: str | None = field(default=None, repr=False)
    clinic: str | None = field(default=None, repr=False)


def paper_row(row):
    """Adapt paper Fig. 1 character offsets. Reject ambiguous/unsupported schema."""
    if not isinstance(row, dict):
        raise ValueError("invalid row")
    text, spans, consult = (row.get(k) for k in ("text", "anonymisation_ner_entities", "savsnet_id"))
    if not isinstance(text, str) or not text or len(text) > MAX_CHARS:
        raise ValueError("invalid note length")
    if type(consult) not in (str, int) or not str(consult).strip():
        raise ValueError("missing consult id")
    if not isinstance(spans, (list, tuple)):
        raise ValueError("missing span list")
    result = []
    for span in spans:
        if not isinstance(span, (list, tuple)) or len(span) != 3:
            raise ValueError("unsupported span shape")
        start, end, label = span
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text):
            raise ValueError("invalid span bounds")
        if not isinstance(label, str) or label not in LABELS:
            raise ValueError("unknown entity type")
        result.append(Span(start, end, label))
    result.sort()
    if any(a.end > b.start for a, b in zip(result, result[1:])):
        raise ValueError("overlapping or duplicate annotation")
    # The paper describes savsnet_id as consultation, not patient or clinic.
    return Note(text, tuple(result), str(consult))


# Baseline: direct-format identifiers. Challenger adds conservative contextual patterns.
BASIC = (
    ("MISC", r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b", 0),
    ("MISC", r"(?<!\d)(?:\+44\s?|0)\d{3}\s?\d{6,7}(?!\d)", 0),
    ("MISC", r"(?<!\d)\d{15}(?!\d)", 0),
    ("TIME", r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b", 0),
)
CONTEXT = (
    ("PER", r"\b(?:[Oo]wner|[Cc]lient|[Pp]et|[Pp]atient|[Vv]et|[Dd]og|[Cc]at)\s*[:=]\s*([A-Z][a-z]+(?:[-'][A-Z]?[a-z]+)?(?: [A-Z][a-z]+(?:[-'][A-Z]?[a-z]+)?){0,2})", 1),
    ("ORG", r"\b(?:[Cc]linic|[Pp]ractice|[Rr]eferred to|[Rr]eferral)\s*[:=]?\s*([A-Z][a-z]+(?: [A-Z][a-z]+){0,3} (?:Clinic|Hospital|Vets|Referrals|Shelter|Laboratory))\b", 1),
    ("LOC", r"\b(?:[Aa]ddress|[Tt]own|[Cc]ity|[Ll]ocation|[Ll]ives in)\s*[:=]?\s*((?:\d+ )?[A-Z][a-z]+(?: [A-Z][a-z]+){0,3})\b", 1),
    ("TIME", r"\b\d{1,2} (?:January|February|March|April|May|June|July|August|September|October|November|December) \d{4}\b", 0),
    ("TIME", r"\b(?:[01]?\d|2[0-3]):[0-5]\d\b", 0),
    ("MISC", r"\b(?:[Pp]olicy|[Pp]assport|[Cc]hip|MRCVS|[Rr]ecord)\s*[:#=]\s*([A-Z0-9][A-Z0-9-]{4,24})\b", 1),
    ("MISC", r"(?<!\w)(?:https?://|www\.)[^\s,;<>]+[^\s,;<>.]", 0),
)


def detect(text, mode="context"):
    if not isinstance(text, str) or len(text) > MAX_CHARS:
        raise ValueError("invalid note length")
    if mode not in ("basic", "context"):
        raise ValueError("invalid detector")
    rules = BASIC if mode == "basic" else BASIC + CONTEXT
    found = {Span(*m.span(group), label) for label, rule, group in rules for m in re.finditer(rule, text)}
    # Choose outermost candidates first. Evaluation keeps overlaps; redaction
    # later unions intervals to avoid leaving fragments unmasked.
    return tuple(sorted(found))


def redact_candidate(note: str, spans: Iterable[Span]):
    """Return candidate redacted text in memory only. Unmatched text may still identify."""
    intervals = []
    for span in sorted(spans):
        if not 0 <= span.start < span.end <= len(note):
            raise ValueError("invalid redaction span")
        if intervals and span.start <= intervals[-1][1]:
            intervals[-1] = (intervals[-1][0], max(span.end, intervals[-1][1]))
        else:
            intervals.append((span.start, span.end))
    for start, end in reversed(intervals):
        note = note[:start] + "[REDACTED]" + note[end:]
    return note


def evaluate(notes: Iterable[Note], mode: str):
    totals, categories = Counter(), {label: Counter() for label in sorted(LABELS)}
    for note in notes:
        truth, pred = set(note.spans), set(detect(note.text, mode))
        totals["notes"] += 1
        chars = {i for x in pred for i in range(x.start, x.end)}
        truth_chars = {i for x in truth for i in range(x.start, x.end)}
        missing = [x for x in truth if not all(i in chars for i in range(x.start, x.end))]
        totals["annotated_chars"] += len(truth_chars)
        totals["uncovered_annotated_chars"] += len(truth_chars - chars)
        totals["partly_or_fully_unmasked_entities"] += len(missing)
        totals["notes_with_unmasked_entity"] += bool(missing)
        for label, counter in categories.items():
            t, p = {x for x in truth if x.label == label}, {x for x in pred if x.label == label}
            counter.update(tp=len(t & p), fp=len(p - t), fn=len(t - p), support=len(t))
    def scores(c):
        tp, fp, fn = c["tp"], c["fp"], c["fn"]
        return {"tp": tp, "fp": fp, "fn": fn, "support": c["support"],
                "precision": tp / (tp + fp) if tp + fp else None,
                "recall": tp / (tp + fn) if tp + fn else None,
                "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None}
    aggregate = Counter()
    for c in categories.values():
        aggregate.update(c)
    return {"exact_span_micro": scores(aggregate), "by_label": {k: scores(v) for k, v in categories.items()},
            "privacy": dict(totals), "human_review_required": True, "certified_anonymous": False}


def audit_partitions(partitions):
    """No row-ID fallback for patient/clinic groups. Never print group identifiers."""
    result = {"consult_overlap": 0, "patient_overlap": 0, "clinic_overlap": 0,
              "patient_groups_verified": True, "clinic_groups_verified": True}
    seen = {k: set() for k in ("consult", "patient", "clinic")}
    for notes in partitions:
        for kind in seen:
            values = [getattr(n, kind) for n in notes]
            if kind != "consult" and any(v is None or not v for v in values):
                result[f"{kind}_groups_verified"] = False
            current = {v for v in values if v is not None}
            if kind == "consult" and len(current) != len(values):
                raise ValueError("duplicate consultation in a partition")
            result[f"{kind}_overlap"] += len(current & seen[kind])
            seen[kind].update(current)
    # Missing metadata means overlap is unknown, not zero.
    for kind in ("patient", "clinic"):
        if not result[f"{kind}_groups_verified"]:
            result[f"{kind}_overlap"] = None
    if any(result[f"{k}_overlap"] not in (0, None) for k in seen):
        raise ValueError("partition overlap")
    return result
