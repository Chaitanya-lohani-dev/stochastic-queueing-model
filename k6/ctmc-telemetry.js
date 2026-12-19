import http from 'k6/http';
import { check, sleep } from 'k6';

const BASE_URL = __ENV.CTMC_URL || 'http://localhost:5000';
const SOURCE = __ENV.TELEMETRY_SOURCE || 'k6-simulator';
const SOLVE_EVERY = Number(__ENV.SOLVE_EVERY || 5);
const K = Number(__ENV.K || 5);
const MU = Number(__ENV.MU || 4);
const ALPHA = Number(__ENV.ALPHA || 0.8);
const BETA = Number(__ENV.BETA || 0.3);
const DURATION = Number(__ENV.SOLVE_DURATION || 10);
const POINTS = Number(__ENV.SOLVE_POINTS || 51);

// The stages create a real-time traffic shape: warm up, normal traffic,
// peak traffic, recovery, and a final burst.
export const options = {
  scenarios: {
    varying_arrival_rate: {
      executor: 'ramping-arrival-rate',
      startRate: Number(__ENV.START_RATE || 1),
      timeUnit: '1s',
      preAllocatedVUs: Number(__ENV.PREALLOCATED_VUS || 5),
      maxVUs: Number(__ENV.MAX_VUS || 50),
      stages: [
        { target: Number(__ENV.NORMAL_RATE || 2), duration: __ENV.WARMUP || '20s' },
        { target: Number(__ENV.NORMAL_RATE || 2), duration: __ENV.NORMAL_DURATION || '40s' },
        { target: Number(__ENV.PEAK_RATE || 8), duration: __ENV.RAMP_UP || '30s' },
        { target: Number(__ENV.PEAK_RATE || 8), duration: __ENV.PEAK_DURATION || '40s' },
        { target: Number(__ENV.NORMAL_RATE || 2), duration: __ENV.RAMP_DOWN || '30s' },
        { target: Number(__ENV.BURST_RATE || 12), duration: __ENV.BURST_DURATION || '20s' },
        { target: 0, duration: __ENV.COOLDOWN || '10s' },
      ],
    },
  },
  thresholds: {
    http_req_failed: ['rate<0.05'],
    http_req_duration: ['p(95)<1000'],
  },
};

const startTime = Date.now();

function currentArrivalRate() {
  const elapsed = (Date.now() - startTime) / 1000;
  const baseline = Number(__ENV.NORMAL_RATE || 2);
  const amplitude = Number(__ENV.WAVE_AMPLITUDE || 0.5);
  // Add a smooth wave so the collected values are visibly time-varying
  // even during a flat k6 stage.
  return Math.max(0.1, baseline * (1 + amplitude * Math.sin(elapsed / 8)));
}

function postTelemetry(eventType, value, metadata = {}) {
  return http.post(`${BASE_URL}/telemetry`, JSON.stringify({
    source: SOURCE,
    event_type: eventType,
    value: value,
    metadata: { ...metadata, generated_at_ms: Date.now() },
  }), { headers: { 'Content-Type': 'application/json' } });
}

export default function () {
  const arrivalRate = currentArrivalRate();
  const telemetryResponse = postTelemetry('arrival_rate', arrivalRate, {
    k6_iteration: __ITER,
    vu: __VU,
  });
  check(telemetryResponse, {
    'telemetry accepted': (response) => response.status === 201,
  });

  // This endpoint reads the just-posted arrival_rate from SQLite and uses it
  // as lambda_1 in the CTMC model. Reduce frequency if solver load is high.
  if (__ITER % SOLVE_EVERY === 0) {
    const solveResponse = http.post(`${BASE_URL}/ctmc/solve-from-telemetry`, JSON.stringify({
      source: SOURCE,
      k: K,
      mu: MU,
      alpha: ALPHA,
      beta: BETA,
      duration: DURATION,
      points: POINTS,
    }), { headers: { 'Content-Type': 'application/json' } });
    check(solveResponse, {
      'CTMC solve succeeded': (response) => response.status === 200,
      'CTMC probability conserved': (response) => response.status === 200 &&
        response.json('probability_conservation_error') < 1e-8,
    });
  }

  sleep(Number(__ENV.THINK_TIME || 0.1));
}
