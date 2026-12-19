const $ = (id) => document.getElementById(id);
const colors = ['#57d3ff', '#65e6a2', '#ffb86b', '#ff7eb6', '#b79cff', '#f6e58d', '#7bed9f', '#70a1ff'];
let timer;
let settings = { k: 5, mu: 4 };

function resizeCanvas(canvas) {
  const ratio = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  canvas.width = Math.max(300, rect.width * ratio);
  canvas.height = Math.max(180, rect.height * ratio);
  const ctx = canvas.getContext('2d');
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  return { ctx, width: rect.width, height: rect.height };
}

function chartFrame(canvas, yMin = 0, yMax = 1) {
  const { ctx, width, height } = resizeCanvas(canvas);
  ctx.clearRect(0, 0, width, height);
  ctx.strokeStyle = '#233a59'; ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const y = 18 + (height - 40) * i / 4;
    ctx.beginPath(); ctx.moveTo(40, y); ctx.lineTo(width - 12, y); ctx.stroke();
    ctx.fillStyle = '#8fa7c3'; ctx.font = '11px ui-monospace';
    const value = yMax - (yMax - yMin) * i / 4;
    ctx.fillText(value.toFixed(yMax > 1 ? 0 : 2), 4, y + 4);
  }
  return { ctx, width, height, left: 42, right: width - 12, top: 18, bottom: height - 22, yMin, yMax };
}

function drawLines(canvas, series, labels, yMax = 1) {
  const f = chartFrame(canvas, 0, yMax);
  const n = Math.max(2, series[0]?.length || 2);
  series.forEach((values, index) => {
    f.ctx.strokeStyle = colors[index % colors.length]; f.ctx.lineWidth = 2; f.ctx.beginPath();
    values.forEach((value, i) => {
      const x = f.left + (f.right - f.left) * i / (n - 1);
      const y = f.bottom - (f.bottom - f.top) * (value - f.yMin) / (f.yMax - f.yMin || 1);
      i ? f.ctx.lineTo(x, y) : f.ctx.moveTo(x, y);
    });
    f.ctx.stroke();
  });
  let x = f.left;
  labels.slice(0, 8).forEach((label, i) => { f.ctx.fillStyle = colors[i % colors.length]; f.ctx.fillRect(x, 3, 9, 9); f.ctx.fillText(label, x + 13, 12); x += Math.min(130, 24 + label.length * 7); });
}

function drawBars(canvas, values, labels, yMax = 1) {
  const f = chartFrame(canvas, 0, yMax);
  const slot = (f.right - f.left) / Math.max(1, values.length);
  values.forEach((value, i) => {
    const barHeight = (f.bottom - f.top) * value / (f.yMax - f.yMin || 1);
    const x = f.left + slot * i + slot * .16;
    f.ctx.fillStyle = colors[i % colors.length]; f.ctx.fillRect(x, f.bottom - barHeight, slot * .68, barHeight);
    f.ctx.fillStyle = '#b8d3ee'; f.ctx.font = '11px ui-monospace'; f.ctx.fillText(labels[i], x + 3, f.bottom + 15);
  });
}

function setStatus(ok, text) { $('statusDot').classList.toggle('ok', ok); $('connectionStatus').textContent = text; }

function render(data) {
  const model = data.model;
  const latest = data.latest_arrival_rate;
  $('lambda1').textContent = latest?.value == null ? '—' : Number(latest.value).toFixed(2);
  $('lambdaSource').textContent = latest ? `${latest.source} · ${latest.received_at}` : 'No arrival_rate telemetry yet';
  $('mu').textContent = Number(model.parameters.mu).toFixed(2);
  $('error').textContent = Number(model.probability_conservation_error).toExponential(2);
  $('eventCount').textContent = data.recent_events.length;
  $('validation').textContent = model.validation;
  $('parameters').textContent = JSON.stringify(model.parameters, null, 2);
  $('stateLegend').textContent = `${model.states} states · final t=${Number(model.time.at(-1)).toFixed(1)}`;
  drawLines($('stateChart'), model.state_series, model.state_labels, 1);
  drawBars($('queueChart'), model.final_queue_probabilities, model.queue_labels, 1);
  drawLines($('regimeChart'), model.regime_series, ['Normal traffic', 'Peak traffic'], 1);
  const arrival = data.arrival_history;
  const arrivalMax = Math.max(1, ...arrival.map((x) => Number(x.value) || 0)) * 1.15;
  drawLines($('arrivalChart'), [arrival.map((x) => Number(x.value) || 0)], ['arrival_rate'], arrivalMax);
  $('events').innerHTML = data.recent_events.slice(0, 12).map((event) => `<div class="event"><strong>${event.event_type}</strong> · ${event.source}<time>${new Date(event.received_at).toLocaleTimeString()}</time><br>${event.value == null ? '' : `value=${Number(event.value).toFixed(3)}`}</div>`).join('') || 'No events yet.';
  $('lastUpdated').textContent = `Updated ${new Date().toLocaleTimeString()}`;
}

async function heartbeat() {
  try { await fetch('/telemetry', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({source: 'dashboard-browser', event_type: 'dashboard_heartbeat', value: 1, metadata: {page: 'ctmc-live-model'}}) }); } catch (_) { /* dashboard polling reports connection state */ }
}

async function refresh() {
  try {
    const response = await fetch(`/api/live?k=${settings.k}&mu=${settings.mu}&points=101`, { cache: 'no-store' });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    render(await response.json()); setStatus(true, 'Live · API connected');
  } catch (error) { setStatus(false, 'API unavailable'); $('lastUpdated').textContent = error.message; }
}

function startPolling() { clearInterval(timer); refresh(); timer = setInterval(refresh, Number($('refresh').value || 2) * 1000); }
$('apply').addEventListener('click', () => { settings = { k: Math.max(1, Math.min(30, Number($('capacity').value))), mu: Math.max(.01, Number($('serviceRate').value)) }; startPolling(); });
window.addEventListener('resize', () => refresh());
heartbeat(); setInterval(heartbeat, 15000); startPolling();
