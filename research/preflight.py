"""Conservative, schema-only check for candidate v15 research inputs; no inference."""
from typing import Collection


def preflight(payload: object, vocabulary: Collection[str]) -> dict:
    if not vocabulary:
        raise ValueError("feature schema unavailable")
    if not isinstance(payload, dict) or set(payload) != {"symptoms"} or not isinstance(payload["symptoms"], dict):
        return {"status": "reject", "reasons": ["invalid_payload"]}
    features = payload["symptoms"]
    unknown = sum(key not in vocabulary for key in features)
    invalid = sum(type(value) is not int or value not in (0, 1) for value in features.values())
    positive = sum(key in vocabulary and type(value) is int and value == 1 for key, value in features.items())
    reasons = []
    if unknown:
        reasons.append("unmapped_features")
    if invalid:
        reasons.append("not_binary_integers")
    if not positive:
        reasons.append("no_positive_mapped_features")
    return {"status": "reject" if reasons else "schema_compatible", "reasons": reasons,
            "known_positive_count": positive, "unmapped_count": unknown, "invalid_value_count": invalid}
