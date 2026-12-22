'use strict';
const $ = (id) => document.getElementById(id);
const icons = {
  book: 'M12 6Q7 3 2 5v14q5-2 10 1 5-3 10-1V5q-5-2-10 1v14',
  download: 'M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5',
  reset: 'M3 4v6h6M3 10a9 9 0 1 1 1 7',
  tune: 'M3 7h4m4 0h10M3 17h10m4 0h4M11 7a2 2 0 1 1-4 0 2 2 0 1 1 4 0M17 17a2 2 0 1 1-4 0 2 2 0 1 1 4 0',
  chart: 'M3 3v18h18M7 15l4-5 4 2 6-8',
  target: 'M12 2v5m0 10v5M2 12h5m10 0h5M20 12a8 8 0 1 1-16 0 8 8 0 1 1 16 0',
  prev: 'M6 5v14M18 5 9 12l9 7z',
  next: 'M18 5v14M6 5l9 7-9 7z',
  play: 'M7 4v16l13-8z',
  pause: 'M7 5h3v14H7zM14 5h3v14h-3z',
  arrow: 'M4 12h16m-6-6 6 6-6 6',
  close: 'M6 6l12 12M6 18 18 6',
  star: 'M12 2l3 6.5 7 1-5 5 1 7-6-3.5-6 3.5 1-7-5-5 7-1z',
};
function icon(name, fill = 'none') {
  return `<svg width="17" height="17" viewBox="0 0 24 24" aria-hidden="true"><path stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" fill="${fill}" d="${icons[name]}"/></svg>`;
}
document.querySelectorAll('[data-icon]').forEach((i) => (i.innerHTML = icon(i.dataset.icon)));

const defaults = {
  shape: 'Moons',
  noise: 'Medium',
  depth: 3,
  rate: 0.3,
  view: 'Ensemble',
  round: 12,
};
let state = { ...defaults },
  gallery,
  data,
  trees,
  historyData,
  best,
  point,
  extent,
  timer;
const colors = ['#3165ed', '#fb6736'];
const fixed = (n) => n.toFixed(3);
const signed = (n) => (n >= 0 ? '+' : '') + fixed(n);
const percent = (n) => (n * 100).toFixed(1) + '%';

function miniature(name) {
  const rows = gallery[name + '/Low'].rows;
  const dots = [];
  // Thin the examples into an evenly spaced icon.
  const samples = name === 'XOR' ? rows.slice(0, 40) : rows.slice(0, 190);
  for (const [x, y, k] of samples) {
    const cx = 32 + x * (name === 'Moons' ? 17 : 13),
      cy = 21 - y * (name === 'Moons' ? 19 : 13);
    if (dots.every((d) => Math.hypot(cx - d.cx, cy - d.cy) > 3.8)) dots.push({ cx, cy, k });
  }
  return (
    '<svg width="64" height="42" viewBox="0 0 64 42" aria-hidden="true">' +
    dots.map((d) => `<circle cx="${d.cx}" cy="${d.cy}" r="1.65" fill="${colors[d.k]}"/>`).join('') +
    '</svg>'
  );
}

function buttons(key, values) {
  for (const value of values) {
    const b = document.createElement('button');
    b.innerHTML = (key === 'shape' ? miniature(value) : '') + value;
    b.value = value;
    b.onclick = () => {
      stop();
      if (state[key] === value) return;
      state[key] = value;
      if (key === 'view') render();
      else loadRun(key === 'shape' || key === 'noise');
    };
    $(key).append(b);
  }
}

function loadRun(resetPoint) {
  const { shape, noise, depth, rate } = state;
  data = gallery[shape + '/' + noise];
  trees = data.runs[depth + '/' + rate];
  historyData = Boost.history(trees, data.rows, data.ntrain);
  best = historyData.reduce((j, d, i) => (d.valid < historyData[j].valid ? i : j), 0) + 1;
  extent = Math.max(1.8, ...data.rows.flatMap(([x, y]) => [Math.abs(x) + 0.1, Math.abs(y) + 0.1]));
  if (resetPoint) point = [0.18, -0.16];
  $('best').innerHTML = 'Lowest validation loss · Round ' + best + icon('arrow');
  render();
}

function surface(id) {
  const c = $(id),
    w = c.clientWidth,
    h = c.clientHeight,
    dpr = Math.min(3, devicePixelRatio);
  c.width = Math.round(w * dpr);
  c.height = Math.round(h * dpr);
  const ctx = c.getContext('2d');
  ctx.scale(dpr, dpr);
  return { ctx, w, h };
}

function drawMap() {
  const { ctx, w, h } = surface('plot');
  const { round, view } = state;
  const ensemble = view === 'Ensemble';
  const current = trees[round - 1];
  const pos = (n, size) => ((1 + n / extent) * size) / 2;
  // All splits are axis-aligned. Evaluate once per distinct rectangular region.
  const edges = [new Set([0, w]), new Set([0, h])];
  function collect(node) {
    if (!Array.isArray(node)) return;
    const [f, t, l, r] = node;
    const px = Math.round(pos(f ? -t : t, f ? h : w));
    edges[f].add(px);
    collect(l);
    collect(r);
  }
  trees.slice(ensemble ? 0 : round - 1, round).forEach(collect);
  const [xs, ys] = edges.map((s) => Array.from(s).sort((a, b) => a - b));
  for (let j = 1; j < ys.length; j++) {
    for (let i = 1; i < xs.length; i++) {
      const row = [((xs[i] + xs[i - 1]) / w - 1) * extent, (1 - (ys[j] + ys[j - 1]) / h) * extent];
      const z = ensemble ? Boost.predict(trees, row, round) : Boost.leaf(current, row);
      const intensity = ensemble ? Math.tanh(Math.abs(z) / 2) : Math.tanh(Math.abs(z) / state.rate);
      const tint = z > 0 ? [255, 178, 134] : [126, 172, 255];
      const rgb = tint.map((v) => Math.round(249 + (v - 249) * intensity));
      ctx.fillStyle = 'rgb(' + rgb.join(',') + ')';
      ctx.fillRect(xs[i - 1], ys[j - 1], xs[i] - xs[i - 1] + 0.5, ys[j] - ys[j - 1] + 0.5);
    }
  }
  ctx.strokeStyle = '#ffffff52';
  ctx.lineWidth = 1;
  for (let a = -1.5; a <= 1.5; a += 0.5) {
    ctx.beginPath();
    ctx.moveTo(pos(a, w), 0);
    ctx.lineTo(pos(a, w), h);
    ctx.moveTo(0, pos(a, h));
    ctx.lineTo(w, pos(a, h));
    ctx.stroke();
  }
  const circle = (x, y, r, color, line, width) => {
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    if (color) {
      ctx.fillStyle = color;
      ctx.fill();
    }
    ctx.strokeStyle = line;
    ctx.lineWidth = width;
    ctx.stroke();
  };
  const radius = Math.min(4.8, w / 93);
  data.rows.forEach((row, i) => {
    const train = i < data.ntrain;
    if (train && $('validOnly').checked) return;
    const [x, y, k] = row,
      px = pos(x, w),
      py = pos(-y, h);
    if ($('errors').checked && Number(Boost.predict(trees, row, round) > 0) !== k)
      circle(px, py, radius + 2.5, null, '#152038', 1.8);
    circle(
      px,
      py,
      radius,
      train ? colors[k] : '#fff',
      train ? '#fff' : colors[k],
      train ? 1.05 : 2,
    );
  });
  const x = pos(point[0], w),
    y = pos(-point[1], h);
  circle(x, y, 9, '#fff', '#141e3c', 2.5);
  circle(x, y, 3.5, '#141e3c', '#141e3c', 1);
}

const pad = { left: 31, right: 9, top: 9, bottom: 22 };
function drawLoss() {
  const { ctx, w, h } = surface('chart');
  const max = Math.ceil(Math.max(...historyData.flatMap((d) => [d.valid, d.train])) * 10) / 10;
  const x = (i) => pad.left + (i * (w - pad.left - pad.right)) / (trees.length - 1);
  const y = (v) => h - pad.bottom - (v / max) * (h - pad.top - pad.bottom);
  ctx.font = '11px Arial';
  ctx.fillStyle = '#647089';
  for (const v of [0, max / 2, max]) {
    ctx.fillText(v.toFixed(2), 0, y(v) + 4);
    ctx.fillStyle = '#e6eaf3';
    ctx.fillRect(pad.left, y(v), w - pad.left, 1);
    ctx.fillStyle = '#647089';
  }
  ctx.textAlign = 'center';
  for (const i of [1, 15, 30, 45, 60]) ctx.fillText(i, x(i - 1), h - 3);
  const current = state.round - 1;
  ctx.setLineDash([3, 3]);
  ctx.strokeStyle = '#707b91';
  ctx.beginPath();
  ctx.moveTo(x(current), pad.top);
  ctx.lineTo(x(current), y(0));
  ctx.stroke();
  ctx.setLineDash([]);
  for (const [key, color] of [
    ['train', '#4056e9'],
    ['valid', '#eb692f'],
  ]) {
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    historyData.forEach((d, i) => ctx.lineTo(x(i), y(d[key])));
    ctx.stroke();
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(x(current), y(historyData[current][key]), 4, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = 'white';
    ctx.lineWidth = 1;
    ctx.stroke();
  }
}

function render() {
  for (const key of ['shape', 'noise', 'depth', 'rate', 'view']) {
    for (const b of $(key).children) b.setAttribute('aria-pressed', String(state[key]) === b.value);
  }
  const i = state.round - 1,
    d = historyData[i];
  $('round').value = state.round;
  $('number').textContent = state.round + ' / ' + trees.length;
  $('prev').disabled = !i;
  $('next').disabled = state.round === trees.length;
  $('acc').textContent = percent(d.accuracy);
  $('loss').textContent = fixed(d.valid);
  const misses = Math.round((1 - d.accuracy) * (data.rows.length - data.ntrain));
  $('summary').innerHTML =
    '<strong>' +
    misses +
    ' / ' +
    (data.rows.length - data.ntrain) +
    '</strong> validation points misclassified';
  const p = Boost.sigmoid(Boost.predict(trees, point, state.round));
  $('class0').textContent = 'Class 0 · ' + percent(1 - p);
  $('class1').textContent = 'Class 1 · ' + percent(p);
  $('bar').style.width = percent(1 - p);
  $('coords').textContent = point.map((x) => x.toFixed(2)).join(', ');
  $('tree').textContent = 'Tree ' + state.round + ' · log-odds';
  $('delta').textContent = signed(Boost.leaf(trees[i], point));
  drawMap();
  drawLoss();
}

function stop() {
  clearInterval(timer);
  timer = null;
  $('play').innerHTML = icon('play', 'white');
  $('play').setAttribute('aria-label', 'Play');
}
function play() {
  if (state.round === trees.length) state.round = 1;
  render();
  $('play').innerHTML = icon('pause', 'white');
  $('play').setAttribute('aria-label', 'Pause');
  timer = setInterval(
    () => {
      state.round++;
      if (state.round === trees.length) stop();
      render();
    },
    400 / Number($('speed').value),
  );
}
function seek(n) {
  stop();
  state.round = Math.max(1, Math.min(n, trees.length));
  render();
}

function dialog(title, html) {
  stop();
  $('title').textContent = title;
  $('content').innerHTML = html;
  $('dialog').showModal();
}

function trace() {
  const i = state.round - 1,
    path = [];
  const delta = Boost.leaf(trees[i], point, path);
  const before = Boost.predict(trees, point, i),
    after = Boost.predict(trees, point, i + 1);
  const steps = path
    .map(
      ({ feature: f, threshold: t, left }) =>
        `<li><code>${f ? 'y' : 'x'} = ${point[f].toPrecision(6)}</code> is ${left ? 'below' : 'at or above'} ${t.toPrecision(6)}. Go ${left ? 'left' : 'right'}.</li>`,
    )
    .join('');
  dialog(
    'Inside tree ' + state.round,
    `
    <p>Before this tree, the ensemble assigned class 1 a probability of <strong>${percent(Boost.sigmoid(before))}</strong>.</p>
    <h3>Path to the leaf</h3>
    ${steps ? '<ol>' + steps + '</ol>' : '<p>This tree has a single leaf.</p>'}
    <p>The leaf adds <strong>${signed(delta)}</strong> to the log-odds. Its weight already includes the learning rate.</p>
    <h3>Updated prediction</h3>
    <p><code>sigmoid(${fixed(before)} ${signed(delta)})</code> = <strong>${percent(Boost.sigmoid(after))}</strong> for class 1.</p>
    <p>Displayed values are rounded. The initial log-odds are zero.</p>`,
  );
}

function save(blob, ext) {
  const a = document.createElement('a');
  const { shape, noise, depth, rate, round } = state;
  a.href = URL.createObjectURL(blob);
  a.download = `boostlab-${shape}-${noise}-d${depth}-lr${rate}-r${round}.${ext}`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 10000);
}

function pythonRun() {
  const { shape, noise, depth, rate, round } = state;
  return `"""BoostLab | ${shape} | ${noise} noise | round ${round}
Install with: python -m pip install numpy==2.3.5 xgboost-cpu==3.1.3
"""
import numpy as np
import xgboost as xgb

# Feature x, feature y, label. The original training split comes first.
rows = np.array([
${data.rows.map((row) => '    ' + JSON.stringify(row) + ',').join('\n')}
], dtype=np.float32)
n = ${data.ntrain}
train = xgb.DMatrix(rows[:n,:2], label=rows[:n,2])
valid = xgb.DMatrix(rows[n:,:2], label=rows[n:,2])
params = dict(objective="binary:logistic", base_score=0.5, max_depth=${depth},
              eta=${rate}, tree_method="hist", seed=42, nthread=1)
model = xgb.train(params, train, num_boost_round=${round})
z = model.predict(valid, output_margin=True)
y = rows[n:,2]
print("Validation accuracy", ((z > 0) == y).mean())
print("Validation log loss", np.logaddexp(0, (1-2*y)*z).mean())
point = xgb.DMatrix(np.array([${JSON.stringify(point)}], dtype=np.float32))
print("Probe probability for class 1", model.predict(point)[0])
model.save_model("boostlab.json")
`;
}

function exportRun() {
  dialog(
    'Export run',
    `<p>${state.shape} · ${state.noise} noise · Depth ${state.depth} · Rate ${state.rate} · Round ${state.round}</p>
    <button id="py">Python script with data (.py)</button>
    <button id="csv">All 60 rounds of metrics (.csv)</button>
    <button id="png">Current decision surface (.png)</button>
    <p>The Python script trains the selected number of trees, prints validation scores and saves an XGBoost model.</p>`,
  );
  $('py').onclick = () => save(new Blob([pythonRun()], { type: 'text/plain' }), 'py');
  $('png').onclick = () => $('plot').toBlob((blob) => save(blob, 'png'));
  $('csv').onclick = () => {
    const rows = historyData.map((d, i) => [i + 1, d.train, d.valid, d.accuracy].join(','));
    save(
      new Blob(
        ['round,train_logloss,validation_logloss,validation_accuracy\n' + rows.join('\n') + '\n'],
        { type: 'text/csv' },
      ),
      'csv',
    );
  };
}

function guide() {
  dialog(
    'Explore gradient boosting',
    `
    <h3>1 · Start with one tree</h3>
    <p>Move the slider to round 1 and press Play. Every round adds a tree that corrects the current model. Change depth to allow more splits, or lower the learning rate to shrink each update.</p>
    <h3>2 · Read the surface</h3>
    <p>Blue favors class 0 and orange favors class 1. A stronger shade means a more confident ensemble. Last tree shows just the direction and relative size of the newest update, scaled by learning rate.</p>
    <p>Filled dots are training rows. Hollow dots are held out for validation. Black rings mark ensemble mistakes when enabled. Click anywhere to inspect an (x, y) coordinate. The horizontal axis increases rightward and the vertical axis upward.</p>
    <h3>3 · Look for overfitting</h3>
    <p>Try Moons with high noise and depth 5. Look for validation loss rising while training loss falls. Click the loss plot to jump to any round.</p>
    <p>Each configuration replays a real, pretrained XGBoost model. Scores and predictions are computed locally. The validation set helps choose a round and is not an independent test set.</p>`,
  );
}

async function init() {
  const bytes = Uint8Array.from(atob($('models').textContent), (c) => c.charCodeAt(0));
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
  gallery = await new Response(stream).json();
  buttons('shape', ['Moons', 'Circles', 'XOR', 'Spiral']);
  buttons('noise', ['Low', 'Medium', 'High']);
  buttons('depth', [1, 2, 3, 4, 5]);
  buttons('rate', [0.05, 0.1, 0.3, 0.5]);
  buttons('view', ['Ensemble', 'Last tree']);
  $('close').onclick = () => $('dialog').close();
  $('trace').onclick = trace;
  $('guide').onclick = guide;
  $('export').onclick = exportRun;
  $('best').onclick = () => seek(best);
  $('play').onclick = () => (timer ? stop() : play());
  $('prev').onclick = () => seek(state.round - 1);
  $('next').onclick = () => seek(state.round + 1);
  $('round').oninput = (e) => seek(Number(e.target.value));
  $('speed').onchange = () => {
    if (timer) {
      stop();
      play();
    }
  };
  $('validOnly').onchange = $('errors').onchange = drawMap;
  $('plot').onclick = (e) => {
    const box = $('plot').getBoundingClientRect();
    point = [
      ((2 * (e.clientX - box.left)) / box.width - 1) * extent,
      (1 - (2 * (e.clientY - box.top)) / box.height) * extent,
    ];
    render();
    if (matchMedia('(max-width:720px)').matches) trace();
  };
  $('plot').onkeydown = (e) => {
    const moves = { ArrowUp: [0, 1], ArrowDown: [0, -1], ArrowLeft: [-1, 0], ArrowRight: [1, 0] };
    if (!Object.hasOwn(moves, e.key)) return;
    e.preventDefault();
    point = point.map((x, i) => Math.min(extent, Math.max(-extent, x + moves[e.key][i] * 0.05)));
    render();
  };
  $('chart').onclick = (e) => {
    const box = $('chart').getBoundingClientRect();
    seek(
      1 +
        Math.round(
          ((trees.length - 1) * (e.clientX - box.left - pad.left)) /
            (box.width - pad.left - pad.right),
        ),
    );
  };
  $('reset').onclick = () => {
    stop();
    state = { ...defaults };
    $('validOnly').checked = $('errors').checked = false;
    $('speed').value = '1';
    loadRun(true);
  };
  $('lab').hidden = false;
  $('loading').hidden = true;
  stop();
  loadRun(true);
  new ResizeObserver(drawMap).observe($('plot'));
  new ResizeObserver(drawLoss).observe($('chart'));
}

init().catch((error) => {
  $('loading').hidden = false;
  $('loading').textContent =
    'Could not load the models. Open the complete page in a current browser with gzip stream support.';
  console.error(error);
});
