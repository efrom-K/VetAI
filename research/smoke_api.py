"""Loopback-only smoke, with packaged feature names and a synthetic single flag."""
import json
import sys
import urllib.error
import urllib.request
from urllib.parse import urlparse
import joblib


def run(url):
    parsed = urlparse(url)
    if parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "::1") or parsed.username or parsed.password:
        raise ValueError("use a local loopback HTTP address")

    # Ignore ambient HTTP proxies; never send research test inputs outside loopback.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    def post(path, symptoms):
        data = json.dumps({"symptoms": symptoms}).encode()
        req = urllib.request.Request(url.rstrip("/") + path, data=data, headers={"Content-Type": "application/json"})
        with opener.open(req, timeout=30) as resp:
            assert resp.status == 200
            return json.load(resp)

    keys = list(joblib.load("full_feature_names_v15.pkl"))
    key = keys[0]
    for features, expected in (({key: 1}, "schema_compatible"), ({}, "reject"),
                               ({"__unmapped__": 1}, "reject"), ({key: "1"}, "reject"),
                               ({key: 1, "__private__": 0}, "reject"), ({key: 0}, "reject")):
        result = post("/research/preflight", features)
        assert result["status"] == expected
        assert "__private__" not in str(result) and "top_diagnoses" not in result
    assert len(post("/predict", {key: 1})["top_diagnoses"]) == 3
    return {"preflight_passed": 6, "legacy_prediction_http_200": True,
            "feature_vocabulary_size": len(keys), "clinical_quality_tested": False}


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1])))
