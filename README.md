# Stochastic Queueing Model with CTMC Telemetry

This project now includes a Flask API for CTMC execution and telemetry ingestion, Prometheus for metrics collection, and Grafana for dashboards.

## Run with Docker Compose

```bash
docker compose up --build
```

Services:

- Flask API: `http://localhost:5000`
- Live CTMC dashboard: `http://localhost:5000/dashboard`
- Prometheus: `http://localhost:9090`
- Grafana: `http://localhost:3000` (login: `admin` / `admin` for local development)

The Grafana `CTMC Telemetry` dashboard and Prometheus datasource are provisioned automatically. Telemetry records are persisted in the `telemetry-data` volume.

## Watch the CTMC model in the browser

Open `http://localhost:5000/dashboard` after starting the Compose stack. This page polls the API every two seconds and displays state probabilities for normal and peak CTMC states, final queue-length probabilities, normal-versus-peak traffic regimes, the latest k6 arrival-rate values, current model parameters, probability-conservation error, and recent telemetry events.

Changing `K`, `mu`, or the refresh interval on the page recomputes the model view immediately. Opening the page records a small `dashboard_heartbeat` event so page visitors are visible in telemetry; the page itself does not generate arrival-rate load.

## API examples

```bash
curl http://localhost:5000/health
curl http://localhost:5000/metrics
curl -X POST http://localhost:5000/telemetry \
  -H 'Content-Type: application/json' \
  -d '{"source":"ctmc-simulator","event_type":"queue_length","value":4,"metadata":{"phase":0}}'
curl 'http://localhost:5000/telemetry?limit=20'
curl -X POST http://localhost:5000/ctmc/solve \
  -H 'Content-Type: application/json' \
  -d '{"k":5,"lambda_0":2,"lambda_1":5,"mu":4,"alpha":0.8,"beta":0.3,"duration":10,"points":101}'
```

`POST /telemetry` accepts `source`, `event_type`, an optional numeric `value`, and optional JSON `metadata`. `POST /ctmc/solve` runs a side-effect-free CTMC calculation and returns the final state distribution and probability-conservation error.

## Generate varying telemetry with k6

`k6/ctmc-telemetry.js` uses a `ramping-arrival-rate` scenario with warm-up, normal, peak, recovery, and burst stages. Each iteration posts a time-varying `arrival_rate` event. Every fifth iteration by default, it calls `/ctmc/solve-from-telemetry`; that endpoint reads the latest arrival-rate value from SQLite and uses it as `lambda_1` in the CTMC model.

With the Compose stack running, install k6 and run:

```bash
k6 run k6/ctmc-telemetry.js
```

Useful overrides:

```bash
CTMC_URL=http://localhost:5000 \
NORMAL_RATE=2 PEAK_RATE=10 BURST_RATE=15 \
SOLVE_EVERY=10 MAX_VUS=100 \
k6 run k6/ctmc-telemetry.js
```

The Grafana dashboard refreshes every 10 seconds. It shows the incoming telemetry rate, latest arrival rate, API latency, solver latency, solver runs, and API health.

For a complete real-time demonstration, use three terminals:

1. Start services: `docker compose up --build -d`.
2. Start k6: `k6 run k6/ctmc-telemetry.js`.
3. Open `http://localhost:5000/dashboard` and optionally watch logs with `docker compose logs -f ctmc-api`.

The browser page uses the same telemetry store that receives k6 data. Grafana shows operational Prometheus metrics, while the Flask dashboard shows the actual CTMC probability curves and model inputs.

## Run locally without Docker

```bash
python3 -m venv .venv-linux
. .venv-linux/bin/activate
pip install -r requirements.txt
python -m app.server
```

Run the tests with `pytest`. The original interactive research script remains in `app/models/ctmc.py`; the API imports the reusable functions from `app/models/ctmc_core.py` so starting the server never prompts for input or opens plots.
