"""CTMC telemetry API with Prometheus instrumentation."""
import os
import time
from functools import wraps

import numpy as np
from flask import Flask, jsonify, render_template, request
from prometheus_client import Counter, Gauge, Histogram, generate_latest, CONTENT_TYPE_LATEST

from app.models.ctmc_core import build_mmpp_generator, solve_forward_equation, validate_generator
from app.telemetry.store import TelemetryStore

app = Flask(__name__)
store = TelemetryStore(os.getenv("TELEMETRY_DB", "data/telemetry.db"))
REQUESTS = Counter("ctmc_http_requests_total", "HTTP requests handled", ["method", "endpoint", "status"])
REQUEST_LATENCY = Histogram("ctmc_http_request_duration_seconds", "HTTP request latency", ["endpoint"])
TELEMETRY_EVENTS = Counter("ctmc_telemetry_events_total", "Telemetry events accepted", ["source", "event_type"])
LAST_VALUE = Gauge("ctmc_telemetry_last_value", "Most recent numeric telemetry value", ["source", "event_type"])
SOLVES = Counter("ctmc_solver_runs_total", "CTMC solver runs", ["status"])
SOLVE_LATENCY = Histogram("ctmc_solver_duration_seconds", "CTMC solver duration")


def instrument(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        started = time.perf_counter()
        status = 500
        try:
            response = view(*args, **kwargs)
            status = response[1] if isinstance(response, tuple) else response.status_code
            return response
        finally:
            endpoint = request.path
            REQUESTS.labels(request.method, endpoint, str(status)).inc()
            REQUEST_LATENCY.labels(endpoint).observe(time.perf_counter() - started)
    return wrapped


@app.get("/health")
@instrument
def health():
    return jsonify({"status": "ok", "service": "ctmc-telemetry"})


@app.get("/dashboard")
def dashboard():
    return render_template("dashboard.html")


@app.get("/api/live")
def live_dashboard_data():
    """Return a browser-friendly CTMC snapshot based on current telemetry."""
    try:
        k = max(1, min(int(request.args.get("k", 5)), 30))
        mu = max(0.01, float(request.args.get("mu", 4.0)))
        points = max(11, min(int(request.args.get("points", 101)), 501))
        lambda_0 = float(request.args.get("lambda_0", 2.0))
        alpha = float(request.args.get("alpha", 0.8))
        beta = float(request.args.get("beta", 0.3))
        latest = store.latest("arrival_rate")
        lambda_1 = float(latest["value"]) if latest and latest.get("value") is not None else float(request.args.get("lambda_1", 5.0))
        Q = build_mmpp_generator(k, lambda_0, lambda_1, mu, alpha, beta)
        time_points = np.linspace(0, 10, points)
        p_initial = np.zeros(2 * (k + 1)); p_initial[0] = 1.0
        probabilities = solve_forward_equation(Q, p_initial, time_points)
        final = probabilities[-1]
        queue_probabilities = (probabilities[:, :k + 1] + probabilities[:, k + 1:])
        recent = store.recent(100)
        arrival_history = [event for event in reversed(recent) if event["event_type"] == "arrival_rate"][-40:]
        return jsonify({
            "latest_arrival_rate": latest,
            "recent_events": recent,
            "arrival_history": arrival_history,
            "model": {
                "parameters": {"k": k, "lambda_0": lambda_0, "lambda_1": lambda_1, "mu": mu, "alpha": alpha, "beta": beta},
                "validation": validate_generator(Q, k),
                "states": int(Q.shape[0]),
                "time": time_points.tolist(),
                "state_labels": [f"N{i}" for i in range(k + 1)] + [f"P{i}" for i in range(k + 1)],
                "state_series": probabilities.T.tolist(),
                "final_queue_probabilities": queue_probabilities[-1].tolist(),
                "queue_labels": [str(i) for i in range(k + 1)],
                "regime_series": [probabilities[:, :k + 1].sum(axis=1).tolist(), probabilities[:, k + 1:].sum(axis=1).tolist()],
                "probability_conservation_error": float(np.max(np.abs(probabilities.sum(axis=1) - 1))),
            },
        })
    except (TypeError, ValueError, RuntimeError) as exc:
        return jsonify({"error": str(exc)}), 400


@app.post("/telemetry")
@instrument
def ingest_telemetry():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify({"error": "request body must be a JSON object"}), 400
    source = body.get("source")
    event_type = body.get("event_type")
    if not isinstance(source, str) or not source.strip() or not isinstance(event_type, str) or not event_type.strip():
        return jsonify({"error": "source and event_type are required strings"}), 400
    if "value" in body and body["value"] is not None:
        try:
            value = float(body["value"])
            if not np.isfinite(value):
                raise ValueError
            body["value"] = value
        except (TypeError, ValueError):
            return jsonify({"error": "value must be a finite number"}), 400
    event = {"source": source.strip(), "event_type": event_type.strip(), "value": body.get("value"), "metadata": body.get("metadata", {})}
    saved = store.insert(event)
    TELEMETRY_EVENTS.labels(event["source"], event["event_type"]).inc()
    if event["value"] is not None:
        LAST_VALUE.labels(event["source"], event["event_type"]).set(event["value"])
    return jsonify(saved), 201


@app.get("/telemetry")
@instrument
def list_telemetry():
    items = store.recent(request.args.get("limit", 100))
    return jsonify({"items": items, "count": len(items)})


@app.post("/ctmc/solve")
@instrument
def solve_ctmc():
    started = time.perf_counter()
    try:
        body = request.get_json(silent=True) or {}
        k = int(body.get("k", 5))
        lambda_0 = float(body.get("lambda_0", 2.0))
        lambda_1 = float(body.get("lambda_1", 5.0))
        mu = float(body.get("mu", 4.0))
        alpha = float(body.get("alpha", 0.8))
        beta = float(body.get("beta", 0.3))
        duration = float(body.get("duration", 10.0))
        points = int(body.get("points", 101))
        if k < 1 or duration <= 0 or points < 2 or points > 10000:
            raise ValueError("k, duration, and points are out of range")
        Q = build_mmpp_generator(k, lambda_0, lambda_1, mu, alpha, beta)
        p_initial = np.zeros(2 * (k + 1)); p_initial[0] = 1.0
        probabilities = solve_forward_equation(Q, p_initial, np.linspace(0, duration, points))
        SOLVES.labels("success").inc()
        return jsonify({"validation": validate_generator(Q, k), "states": int(Q.shape[0]), "final_distribution": probabilities[-1].tolist(), "probability_conservation_error": float(np.max(np.abs(probabilities.sum(axis=1) - 1)))})
    except (TypeError, ValueError, RuntimeError) as exc:
        SOLVES.labels("error").inc()
        return jsonify({"error": str(exc)}), 400
    finally:
        SOLVE_LATENCY.observe(time.perf_counter() - started)


@app.post("/ctmc/solve-from-telemetry")
@instrument
def solve_ctmc_from_telemetry():
    """Use the latest arrival_rate telemetry value as the peak arrival rate."""
    started = time.perf_counter()
    try:
        body = request.get_json(silent=True) or {}
        source = body.get("source")
        latest = store.latest("arrival_rate", source=source)
        if latest is None or latest.get("value") is None:
            return jsonify({"error": "no arrival_rate telemetry is available"}), 409
        lambda_1 = float(latest["value"])
        if lambda_1 < 0 or not np.isfinite(lambda_1):
            raise ValueError("latest arrival_rate must be a finite non-negative number")
        k = int(body.get("k", 5))
        lambda_0 = float(body.get("lambda_0", 2.0))
        mu = float(body.get("mu", 4.0))
        alpha = float(body.get("alpha", 0.8))
        beta = float(body.get("beta", 0.3))
        duration = float(body.get("duration", 10.0))
        points = int(body.get("points", 101))
        if k < 1 or duration <= 0 or points < 2 or points > 10000:
            raise ValueError("k, duration, and points are out of range")
        Q = build_mmpp_generator(k, lambda_0, lambda_1, mu, alpha, beta)
        p_initial = np.zeros(2 * (k + 1)); p_initial[0] = 1.0
        probabilities = solve_forward_equation(Q, p_initial, np.linspace(0, duration, points))
        SOLVES.labels("success").inc()
        return jsonify({
            "source": source,
            "telemetry": latest,
            "parameters": {"k": k, "lambda_0": lambda_0, "lambda_1": lambda_1, "mu": mu, "alpha": alpha, "beta": beta},
            "validation": validate_generator(Q, k),
            "states": int(Q.shape[0]),
            "final_distribution": probabilities[-1].tolist(),
            "probability_conservation_error": float(np.max(np.abs(probabilities.sum(axis=1) - 1))),
        })
    except (TypeError, ValueError, RuntimeError) as exc:
        SOLVES.labels("error").inc()
        return jsonify({"error": str(exc)}), 400
    finally:
        SOLVE_LATENCY.observe(time.perf_counter() - started)


@app.get("/metrics")
def metrics():
    return generate_latest(), 200, {"Content-Type": CONTENT_TYPE_LATEST}


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")))
