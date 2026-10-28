'use strict';

// ─── CONSTANTS ──────────────────────────────────────────────────────────────
const TERRA  = '#a2bffe';
const CHALK  = '#FAF9F5';
const CHARCOAL = '#141413';

const LAYER_DATA = [
  {
    id: 'L₁₂', type: 'MHA', heads: 12,
    tokens: ['The', 'quick', '[brown]', 'fox', 'jumps', 'over', 'the', 'lazy', 'dog'],
    anomaly: 2,
    attn: [0.02, 0.05, 0.71, 0.04, 0.06, 0.03, 0.04, 0.03, 0.02],
    note: 'Induction head pattern detected.\nStrong copy-suppression on "brown".',
  },
  {
    id: 'L₁₃', type: 'MLP', heads: null,
    tokens: ['The', 'quick', 'brown', 'fox', '[jumps]', 'over', 'the', 'lazy', 'dog'],
    anomaly: 4,
    attn: [0.03, 0.04, 0.05, 0.06, 0.60, 0.08, 0.05, 0.05, 0.04],
    note: 'MLP neuron 2841 activating.\nLikely encodes motion concept.',
  },
  {
    id: 'L₁₄', type: 'MHA', heads: 12,
    tokens: ['The', 'quick', 'brown', 'fox', 'jumps', 'over', 'the', '[lazy]', 'dog'],
    anomaly: 7,
    attn: [0.04, 0.03, 0.04, 0.05, 0.08, 0.06, 0.05, 0.61, 0.04],
    note: 'Attention sink: "lazy" ← "dog"\nNegative sentiment transfer.',
  },
  {
    id: 'L₁₅', type: 'MHA', heads: 12,
    tokens: ['The', 'quick', 'brown', 'fox', 'jumps', 'over', 'the', 'lazy', '[dog]'],
    anomaly: 8,
    attn: [0.03, 0.03, 0.04, 0.05, 0.07, 0.06, 0.05, 0.07, 0.60],
    note: 'Subject token "dog" absorbs\ncontextual adjective features.',
    computing: true,
  },
];

// ─── HELPERS ─────────────────────────────────────────────────────────────────
function heatColor(val) {
  // 0 → off-white, 1 → pastel blue
  const r = Math.round(250 + (162 - 250) * val);
  const g = Math.round(249 + (191 - 249) * val);
  const b = Math.round(245 + (254 - 245) * val);
  return `rgb(${r},${g},${b})`;
}

// ─── GAUGES ──────────────────────────────────────────────────────────────────
function buildGauge(container, fill) {
  const blocks = container.querySelector('.gauge-blocks');
  blocks.innerHTML = '';
  const total = 14;
  const filled = Math.round(fill / 100 * total);
  for (let i = 0; i < total; i++) {
    const b = document.createElement('div');
    b.className = 'gauge-block' + (i < filled ? ' filled' : '');
    blocks.appendChild(b);
  }
}

function initGauges() {
  document.querySelectorAll('.gauge-bar').forEach(bar => {
    const fill = parseInt(bar.querySelector('.gauge-blocks').dataset.fill);
    buildGauge(bar, fill);
  });
}

// ─── GRAVITY WELL (canvas) ───────────────────────────────────────────────────
function drawGravityWell(canvas) {
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  ctx.strokeStyle = TERRA;
  ctx.lineWidth = 0.8;

  // concentric ellipses that funnel down
  const cx = W / 2, cy = H * 0.38;
  const rings = 8;
  for (let i = 0; i < rings; i++) {
    const t = i / (rings - 1);
    const rx = W * 0.44 * (1 - t * 0.75);
    const ry = H * 0.12 * (1 - t * 0.6) + 2;
    const yoff = t * H * 0.52;
    ctx.globalAlpha = 0.3 + t * 0.5;
    ctx.beginPath();
    ctx.ellipse(cx, cy + yoff, rx, ry, 0, 0, Math.PI * 2);
    ctx.stroke();
  }

  // vertical funnel lines
  ctx.globalAlpha = 0.25;
  ctx.strokeStyle = TERRA;
  ctx.setLineDash([2, 3]);
  const lines = 9;
  for (let i = 0; i < lines; i++) {
    const t = i / (lines - 1);
    const x0 = W * t;
    const y0 = cy;
    const x1 = cx + (x0 - cx) * 0.08;
    const y1 = cy + H * 0.52;
    ctx.beginPath();
    ctx.moveTo(x0, y0);
    ctx.quadraticCurveTo(x0 * 0.5 + cx * 0.5, cy + H * 0.28, x1, y1);
    ctx.stroke();
  }
  ctx.setLineDash([]);
  ctx.globalAlpha = 1;

  // bright center dot
  ctx.fillStyle = TERRA;
  ctx.beginPath();
  ctx.arc(cx, cy + H * 0.52, 3, 0, Math.PI * 2);
  ctx.fill();
}

// ─── WIREFRAME GLOBE (canvas) ────────────────────────────────────────────────
function drawGlobe(canvas, activePatches, rotOffset) {
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  const cx = W / 2, cy = H / 2, r = W * 0.4;

  // grid lines: lat
  ctx.strokeStyle = TERRA;
  ctx.lineWidth = 0.7;
  const latLines = 7, lonLines = 8;

  for (let i = 0; i <= latLines; i++) {
    const lat = -Math.PI / 2 + i * Math.PI / latLines;
    const yr = r * Math.cos(lat);
    const yc = cy + r * Math.sin(lat);
    ctx.globalAlpha = 0.4;
    ctx.beginPath();
    ctx.ellipse(cx, yc, yr, yr * 0.28, 0, 0, Math.PI * 2);
    ctx.stroke();
  }

  // lon lines
  for (let j = 0; j < lonLines; j++) {
    const angle = rotOffset + j * Math.PI / lonLines;
    ctx.globalAlpha = 0.3;
    ctx.beginPath();
    for (let t = 0; t <= 60; t++) {
      const phi = -Math.PI / 2 + t * Math.PI / 60;
      const x = cx + r * Math.cos(phi) * Math.cos(angle);
      const y = cy + r * Math.sin(phi);
      t === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    }
    ctx.stroke();
  }

  // active patches (terracotta filled cells)
  activePatches.forEach(([lat, lon]) => {
    const phi = -Math.PI / 2 + lat * Math.PI / latLines;
    const theta = rotOffset + lon * Math.PI / lonLines;
    const px = cx + r * Math.cos(phi) * Math.cos(theta);
    const py = cy + r * Math.sin(phi);
    ctx.globalAlpha = 0.9;
    ctx.fillStyle = TERRA;
    ctx.fillRect(px - 4, py - 4, 8, 8);
  });

  ctx.globalAlpha = 1;
}

// ─── PANELS ──────────────────────────────────────────────────────────────────
function buildPanel(data, index) {
  const panel = document.createElement('div');
  panel.className = 'layer-panel';
  panel.dataset.index = index;

  // Staggered 3D cascade layout
  const offsetX = 60 + index * 38;
  const offsetY = 40 + index * 52;
  const rotY = -3 + index * 1.5;
  const rotX = 2;
  const opacity = 1 - index * 0.12;
  panel.style.cssText = `
    left: ${offsetX}px; top: ${offsetY}px;
    transform: rotateY(${rotY}deg) rotateX(${rotX}deg);
    opacity: ${opacity};
    z-index: ${30 - index};
  `;

  // header
  const header = document.createElement('div');
  header.className = 'panel-header';
  header.innerHTML = `
    <span class="panel-layer-id serif">${data.id}</span>
    <div class="panel-meta">
      <span class="panel-tag ${data.type === 'MHA' ? 'attn' : ''}">${data.type}</span>
      ${data.heads ? `<span class="panel-tag">${data.heads}h</span>` : ''}
    </div>
  `;
  panel.appendChild(header);

  // body
  const body = document.createElement('div');
  body.className = 'panel-body';

  // token row
  const tokenRow = document.createElement('div');
  tokenRow.className = 'token-row';
  data.tokens.forEach((tok, ti) => {
    const span = document.createElement('span');
    span.className = 'token';
    const isAnomaly = ti === data.anomaly;
    const isBracketed = tok.startsWith('[');
    const label = tok.replace(/[\[\]]/g, '');

    if (isAnomaly) span.classList.add('anomaly');
    if (isBracketed) span.classList.add('highlighted');
    span.textContent = label;
    span.dataset.ti = ti;
    span.dataset.layerIdx = index;
    tokenRow.appendChild(span);
  });
  body.appendChild(tokenRow);

  // attention heatmap bar
  const hmap = document.createElement('div');
  hmap.className = 'attn-heatmap';
  data.attn.forEach(v => {
    const cell = document.createElement('div');
    cell.className = 'heat-cell';
    cell.style.background = heatColor(v);
    hmap.appendChild(cell);
  });
  body.appendChild(hmap);

  panel.appendChild(body);

  // computing overlay
  if (data.computing) {
    const ov = document.createElement('div');
    ov.className = 'panel-computing';
    panel.appendChild(ov);
  }

  return panel;
}

// ─── LEADER LINES (SVG) ──────────────────────────────────────────────────────
function drawLeaderLines(svg, panels) {
  svg.innerHTML = '';

  for (let i = 0; i < panels.length - 1; i++) {
    const p1 = panels[i];
    const p2 = panels[i + 1];
    const r1 = p1.getBoundingClientRect();
    const r2 = p2.getBoundingClientRect();
    const svgRect = svg.getBoundingClientRect();

    // Connect anomaly token panel i → panel i+1
    const d1 = LAYER_DATA[i];
    const d2 = LAYER_DATA[i + 1];

    const x1 = r1.left + r1.width  * 0.55 - svgRect.left;
    const y1 = r1.top  + r1.height * 0.62 - svgRect.top;
    const x2 = r2.left + r2.width  * 0.35 - svgRect.left;
    const y2 = r2.top  + 12        - svgRect.top;

    if (x1 <= 0 || x2 <= 0) continue;

    const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    const mx = (x1 + x2) / 2;
    path.setAttribute('d', `M ${x1},${y1} C ${mx},${y1} ${mx},${y2} ${x2},${y2}`);
    path.setAttribute('class', 'leader-line');
    svg.appendChild(path);

    // Node diamonds
    [[x1, y1], [x2, y2]].forEach(([x, y], ni) => {
      const poly = document.createElementNS('http://www.w3.org/2000/svg', 'polygon');
      const s = 5;
      poly.setAttribute('points', `${x},${y-s} ${x+s},${y} ${x},${y+s} ${x-s},${y}`);
      poly.setAttribute('class', 'leader-diamond' + (ni === 1 ? ' terra' : ''));
      svg.appendChild(poly);
    });
  }
}

// ─── SKETCH CIRCLE ANNOTATION ────────────────────────────────────────────────
function addSketchAnnotation(svg, panel, data) {
  const anomalyEl = panel.querySelector(`.token[data-ti="${data.anomaly}"]`);
  if (!anomalyEl) return;

  const svgRect = svg.getBoundingClientRect();
  const tRect   = anomalyEl.getBoundingClientRect();

  const cx = tRect.left + tRect.width  / 2 - svgRect.left;
  const cy = tRect.top  + tRect.height / 2 - svgRect.top;
  const rx = tRect.width  / 2 + 10;
  const ry = tRect.height / 2 + 8;

  const ellipse = document.createElementNS('http://www.w3.org/2000/svg', 'ellipse');
  ellipse.setAttribute('cx', cx);
  ellipse.setAttribute('cy', cy);
  ellipse.setAttribute('rx', rx);
  ellipse.setAttribute('ry', ry);
  ellipse.setAttribute('class', 'sketch-circle');
  svg.appendChild(ellipse);

  // squiggly arrow (simple path)
  const ax = cx + rx + 4;
  const ay = cy - ry - 4;
  const arr = document.createElementNS('http://www.w3.org/2000/svg', 'path');
  arr.setAttribute('d',
    `M ${ax},${ay} c 6,-8 14,-4 10,4 s 8,6 4,-2`);
  arr.setAttribute('stroke', TERRA);
  arr.setAttribute('stroke-width', '1.5');
  arr.setAttribute('fill', 'none');
  arr.setAttribute('stroke-dasharray', '3 2');
  svg.appendChild(arr);
}

// ─── POINTING HAND ───────────────────────────────────────────────────────────
const hand      = document.getElementById('pointingHand');
const handTip   = document.getElementById('handTip');

function showHand(x, y, text) {
  hand.classList.add('visible');
  hand.style.left = (x + 24) + 'px';
  hand.style.top  = (y - 10) + 'px';
  handTip.textContent = text;
}

function hideHand() {
  hand.classList.remove('visible');
}

// ─── MAIN INIT ───────────────────────────────────────────────────────────────
let activePanelIdx = null;

function init() {
  initGauges();

  // Gravity well
  drawGravityWell(document.getElementById('gravityCanvas'));

  // Globes
  const globePatches = [
    [[2, 1], [4, 5], [6, 3]],
    [[1, 2], [3, 6], [5, 1]],
    [[2, 3], [4, 2], [5, 5]],
  ];
  [0, 1, 2].forEach(i => {
    drawGlobe(document.getElementById(`globe${i}`), globePatches[i], i * 0.4);
  });

  // Animate globes spinning
  let rot = [0, 0.4, 0.8];
  setInterval(() => {
    [0, 1, 2].forEach(i => {
      rot[i] += 0.012;
      drawGlobe(document.getElementById(`globe${i}`), globePatches[i], rot[i]);
    });
  }, 60);

  // Build panels
  const container = document.getElementById('panelsContainer');
  const svg = document.getElementById('annotationSvg');

  const panelEls = LAYER_DATA.map((data, i) => {
    const el = buildPanel(data, i);
    container.appendChild(el);
    return el;
  });

  // After a tick, draw SVG overlays
  requestAnimationFrame(() => {
    drawLeaderLines(svg, panelEls);
    panelEls.forEach((el, i) => addSketchAnnotation(svg, el, LAYER_DATA[i]));
  });

  // Panel click → activate
  panelEls.forEach((el, i) => {
    el.addEventListener('click', (e) => {
      if (e.target.classList.contains('token')) return; // handled below
      if (activePanelIdx === i) {
        el.classList.remove('active');
        activePanelIdx = null;
      } else {
        panelEls.forEach(p => p.classList.remove('active'));
        el.classList.add('active');
        activePanelIdx = i;
      }
      requestAnimationFrame(() => {
        drawLeaderLines(svg, panelEls);
        svg.querySelectorAll('.sketch-circle, path[stroke="#a2bffe"]').forEach(n => n.remove());
        panelEls.forEach((p, ii) => addSketchAnnotation(svg, p, LAYER_DATA[ii]));
      });
    });
  });

  // Token hover → pointing hand
  document.querySelectorAll('.token').forEach(tok => {
    tok.addEventListener('mouseenter', (e) => {
      const layerIdx = parseInt(e.target.dataset.layerIdx);
      const ti = parseInt(e.target.dataset.ti);
      const data = LAYER_DATA[layerIdx];
      const attnVal = (data.attn[ti] * 100).toFixed(0);
      const isAnomaly = ti === data.anomaly;
      const note = isAnomaly ? data.note : `Attention: ${attnVal}%\nLayer: ${data.id} · pos ${ti}`;
      const rect = e.target.getBoundingClientRect();
      const cascadeRect = document.getElementById('cascadeArea').getBoundingClientRect();
      showHand(rect.left - cascadeRect.left, rect.top - cascadeRect.top, note);
    });
    tok.addEventListener('mouseleave', hideHand);

    // Click token → toggle highlight
    tok.addEventListener('click', (e) => {
      e.stopPropagation();
      const wasHighlighted = e.target.classList.contains('highlighted');
      // dim all in same panel
      const layerIdx = e.target.dataset.layerIdx;
      document.querySelectorAll(`.token[data-layer-idx="${layerIdx}"]`).forEach(t => {
        t.classList.remove('highlighted');
        t.classList.add('dim');
      });
      document.querySelectorAll(`.token`).forEach(t => {
        if (t.dataset.layerIdx !== layerIdx) return;
        t.classList.remove('highlighted');
        t.classList.add('dim');
      });
      if (!wasHighlighted) e.target.classList.add('highlighted');
      else {
        // reset
        document.querySelectorAll('.token').forEach(t => {
          t.classList.remove('dim');
        });
      }
    });
  });

  // Controls
  const layerSlider = document.getElementById('layerSlider');
  const layerVal    = document.getElementById('layerVal');
  layerSlider.addEventListener('input', () => {
    const v = parseInt(layerSlider.value);
    layerVal.textContent = `L${toSubscript(v)}`;
    // pulse all panels
    panelEls.forEach(el => {
      el.style.transition = 'opacity 0.2s';
      el.style.opacity = '0.3';
      setTimeout(() => { el.style.opacity = ''; }, 220);
    });
  });

  const tempSlider = document.getElementById('tempSlider');
  const tempVal    = document.getElementById('tempVal');
  tempSlider.addEventListener('input', () => {
    tempVal.textContent = (tempSlider.value / 100).toFixed(2);
    // update heatmaps to reflect temperature scaling
    document.querySelectorAll('.attn-heatmap').forEach((hmap, li) => {
      const data = LAYER_DATA[li % LAYER_DATA.length];
      const t = tempSlider.value / 100;
      Array.from(hmap.children).forEach((cell, ti) => {
        const v = Math.min(1, data.attn[ti] * (0.5 + t * 1.5));
        cell.style.background = heatColor(v);
      });
    });
  });

  // Run button
  const runBtn = document.getElementById('runBtn');
  runBtn.addEventListener('click', () => {
    if (runBtn.classList.contains('running')) return;
    runBtn.classList.add('running');
    runBtn.textContent = '⏸ RUNNING…';

    // Animate gauge fills
    animateGauge(document.getElementById('sparsityGauge'), 72, randomBetween(55, 90));
    animateGauge(document.getElementById('memGauge'),      41, randomBetween(30, 75));
    animateGauge(document.getElementById('epochGauge'),    45, Math.min(100, 45 + randomBetween(5, 15)));

    setTimeout(() => {
      runBtn.classList.remove('running');
      runBtn.textContent = '▶ RUN PASS';

      // Shuffle anomaly attentions
      panelEls.forEach((el, li) => {
        const newAttn = LAYER_DATA[li].attn.map(v => Math.random() * 0.15 + v * 0.85);
        const sum = newAttn.reduce((a, b) => a + b, 0);
        const normed = newAttn.map(v => v / sum);
        const cells = el.querySelectorAll('.heat-cell');
        cells.forEach((cell, ti) => {
          cell.style.background = heatColor(normed[ti]);
        });
        LAYER_DATA[li].attn = normed;
      });
    }, 2400);
  });

  // Nav buttons
  document.querySelectorAll('.nav-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.nav-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
    });
  });

  // Redraw leader lines on window resize
  window.addEventListener('resize', () => {
    requestAnimationFrame(() => {
      drawLeaderLines(svg, panelEls);
      svg.querySelectorAll('.sketch-circle').forEach(n => n.remove());
      panelEls.forEach((p, ii) => addSketchAnnotation(svg, p, LAYER_DATA[ii]));
    });
  });
}

// ─── GAUGE ANIMATION ─────────────────────────────────────────────────────────
function animateGauge(container, from, to) {
  const steps = 20;
  let step = 0;
  const tick = setInterval(() => {
    const v = from + (to - from) * (step / steps);
    buildGauge(container, v);
    container.querySelector('.gauge-label') &&
      (container.parentElement.querySelector('.gauge-label').textContent = (v / 100).toFixed(2));
    step++;
    if (step > steps) clearInterval(tick);
  }, 80);
}

// ─── UTILS ───────────────────────────────────────────────────────────────────
function toSubscript(n) {
  return String(n).split('').map(d => '₀₁₂₃₄₅₆₇₈₉'[d]).join('');
}

function randomBetween(a, b) {
  return a + Math.random() * (b - a);
}

// ─── BOOT ────────────────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', init);
