"""A/B benchmark for the release model and loopback API, with synthetic fixtures only."""
import json
import random
import socket
import statistics
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import tensorflow as tf
import uvicorn

tf.config.set_visible_devices([], "GPU")

import api
from inference import InferenceRunner


def request_body(fixture):
    return json.dumps(fixture).encode("utf-8")


def round_stats(samples, n):
    assert len(samples) == n
    return {"n": n, "p50_ms": round(statistics.median(samples), 4),
            "p95_ms": round(float(np.percentile(samples, 95)), 4)}


def measure_pair(calls, iterations, warmups):
    for call in calls.values():
        for _ in range(warmups):
            call()
    times = {key: [] for key in calls}
    for i in range(iterations):
        order = list(calls) if i % 2 == 0 else list(reversed(calls))
        for mode in order:
            start = time.perf_counter_ns()
            calls[mode]()
            times[mode].append((time.perf_counter_ns() - start) / 1e6)
    return {key: round_stats(val, iterations) for key, val in times.items()}


def main():
    feature_names = tuple(api.training_features)
    width = int(api.model.inputs[0].shape[-1])
    rng = np.random.default_rng(42)
    batch = rng.random((1024, width), dtype=np.float32)
    assert width == len(feature_names)
    runners = {m: InferenceRunner(api.model, mode=m) for m in ("legacy", "graph")}

    # The float16 compute policy is preserved. Verify numerical parity and ranking
    # for the single and batch shapes before collecting timings.
    core_diff = 0.0
    for sample in (batch, batch[:1]):
        left, right = (runner.scores(sample, batch_size=len(sample)) for runner in runners.values())
        assert np.isfinite(left).all() and np.isfinite(right).all()
        np.testing.assert_allclose(left, right, rtol=0.002, atol=0.0001)
        np.testing.assert_array_equal(left.argsort(axis=1)[:, -3:], right.argsort(axis=1)[:, -3:])
        core_diff = max(core_diff, float(np.max(np.abs(left.astype("float32") - right))))
    batch_result = measure_pair(
        {k: lambda r=r: r.scores(batch, batch_size=1024) for k, r in runners.items()}, 30, 5)
    single_result = measure_pair(
        {k: lambda r=r: r.scores(batch[:1]) for k, r in runners.items()}, 100, 10)

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    url = f"http://127.0.0.1:{sock.getsockname()[1]}/predict"
    server = uvicorn.Server(uvicorn.Config(api.app, log_level="error", access_log=False))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    try:
        for _ in range(120):
            if server.started:
                break
            time.sleep(0.025)
        assert server.started

        def post(body, mode):
            api.runner = runners[mode]
            req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=10) as response:
                assert response.status == 200
                payload = json.load(response)
            rows = payload["top_diagnoses"]
            assert len(rows) == 3 and all(np.isfinite(row["probability"]) for row in rows)
            return rows

        rnd = random.Random(42)
        fixtures = [{}, {"__ignored_unknown_feature__": 1}]
        fixtures += [{key: 1 for key in rnd.sample(feature_names, i % 12 + 1)}
                     for i in range(40)]
        api_diff = 0.0
        for fixture in fixtures:
            body = request_body({"symptoms": fixture})
            before, after = (post(body, mode) for mode in runners)
            assert [r["diagnosis"] for r in before] == [r["diagnosis"] for r in after]
            delta = max(abs(a["probability"] - b["probability"]) for a, b in zip(before, after))
            assert delta <= 0.0002, delta
            api_diff = max(api_diff, delta)

        body = request_body({"symptoms": fixtures[-1]})
        api_result = measure_pair({k: lambda k=k: post(body, k) for k in runners}, 100, 10)

        for mode in runners:
            try:
                post(request_body({"symptoms": []}), mode)
                raise AssertionError("invalid input should return HTTP 422")
            except urllib.error.HTTPError as error:
                assert error.code == 422
                error.close()
    finally:
        server.should_exit = True
        thread.join(timeout=5)

    print(json.dumps({"tensorflow": tf.__version__, "feature_count": width,
                      "release_model": api.MODEL_PATH,
                      "batch_1024": batch_result, "single": single_result, "http": api_result,
                      "parity_fixtures": len(fixtures), "core_max_abs_delta": core_diff,
                      "api_max_abs_delta": api_diff, "invalid_http_status": 422}, indent=2))


if __name__ == "__main__":
    main()
