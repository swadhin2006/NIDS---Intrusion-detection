// ══════════════════════════════════════════════
// NIDS-ML Web Dashboard — app.js
// ══════════════════════════════════════════════

Chart.register(ChartDataLabels);

// ── DATA ──────────────────────────────────────
const MODELS = [
  { name: "Logistic Regression", acc: 87.97, prec: 81.53, rec: 98.20, f1: 89.09, auc: 94.11, train: 38.18, pred: 0.07, icon: "📉" },
  { name: "Decision Tree",       acc: 99.33, prec: 99.67, rec: 98.98, f1: 99.33, auc: 99.75, train: 56.24, pred: 0.04, icon: "🌳" },
  { name: "Random Forest",       acc: 99.51, prec: 99.74, rec: 99.27, f1: 99.51, auc: 99.96, train: 64.09, pred: 0.51, icon: "🌲" },
  { name: "KNN",                 acc: 99.06, prec: 99.18, rec: 98.93, f1: 99.05, auc: 99.64, train:  1.74, pred: 143.6, icon: "📍" },
  { name: "Naive Bayes",         acc: 75.08, prec: 87.36, rec: 58.66, f1: 70.19, auc: 82.96, train:  1.74, pred: 0.42, icon: "📊" },
  { name: "Gradient Boosting",   acc: 96.92, prec: 96.81, rec: 97.04, f1: 96.93, auc: 99.51, train: 248.14,pred: 0.31, icon: "🚀" },
  { name: "XGBoost",             acc: 99.42, prec: 99.65, rec: 99.18, f1: 99.41, auc: 99.97, train: 10.27, pred: 0.28, icon: "⚡" },
];

const COLORS = [
  "#58a6ff","#3fb950","#f78166","#d2a8ff",
  "#ffa657","#79c0ff","#56d364"
];

const CHART_DEFAULTS = {
  plugins: { legend: { labels: { color: "#c9d1d9", font: { size: 12 } } },
             datalabels: { display: false } },
  scales: {
    x: { grid: { color: "#21262d" }, ticks: { color: "#8b949e" } },
    y: { grid: { color: "#21262d" }, ticks: { color: "#8b949e" } }
  }
};

// ── Sort state ─────────────────────────────────
let sortKey = 'f1';
let sortedModels = [...MODELS].sort((a, b) => b.f1 - a.f1);

// ── UTILS ──────────────────────────────────────
function grade(f1) {
  if (f1 >= 99)  return { label: "A+", cls: "grade-A" };
  if (f1 >= 95)  return { label: "A",  cls: "grade-A" };
  if (f1 >= 88)  return { label: "B",  cls: "grade-B" };
  return               { label: "C",  cls: "grade-C" };
}

function barWidth(val, min = 70, max = 100) {
  return Math.max(0, Math.min(100, ((val - min) / (max - min)) * 100));
}

function rankClass(i) {
  if (i === 0) return "rank-1";
  if (i === 1) return "rank-2";
  if (i === 2) return "rank-3";
  return "rank-n";
}

function fmt(n, dec = 2) { return n.toFixed(dec) + "%"; }

// ── TABLE ──────────────────────────────────────
function buildTable() {
  const tbody = document.getElementById("tableBody");
  const bestF1 = Math.max(...sortedModels.map(m => m.f1));
  tbody.innerHTML = sortedModels.map((m, i) => {
    const g = grade(m.f1);
    const isBest = m.f1 === bestF1;
    return `
    <tr class="${isBest ? 'best-row' : ''}">
      <td><span class="rank-badge ${rankClass(i)}">${i + 1}</span></td>
      <td>${m.name}</td>
      <td>
        <div class="metric-bar-wrap">
          <div class="metric-bar" style="width:${barWidth(m.acc)}px; min-width:30px; max-width:80px;"></div>
          <span>${fmt(m.acc)}</span>
        </div>
      </td>
      <td>${fmt(m.prec)}</td>
      <td>${fmt(m.rec)}</td>
      <td><strong style="color:${isBest ? '#3fb950' : '#58a6ff'}">${fmt(m.f1)}</strong></td>
      <td>${fmt(m.auc)}</td>
      <td>${m.train < 10 ? '⚡ ' : ''}${m.train.toFixed(1)}s</td>
      <td>${m.pred < 1 ? m.pred.toFixed(2) + 's' : (m.pred.toFixed(1) + 's')}</td>
      <td><span class="grade ${g.cls}">${g.label}</span></td>
    </tr>`;
  }).join('');
}

function sortTable(key) {
  sortKey = key;
  document.querySelectorAll('.sort-btn').forEach(b => b.classList.remove('active'));
  event.target.classList.add('active');
  if (key === 'f1')  sortedModels.sort((a, b) => b.f1  - a.f1);
  if (key === 'acc') sortedModels.sort((a, b) => b.acc - a.acc);
  if (key === 'auc') sortedModels.sort((a, b) => b.auc - a.auc);
  buildTable();
}

function filterTable() {
  const q = document.getElementById('tableSearch').value.toLowerCase();
  sortedModels = MODELS.filter(m => m.name.toLowerCase().includes(q));
  sortTable_internal();
}
function sortTable_internal() {
  if (sortKey === 'f1')  sortedModels.sort((a, b) => b.f1  - a.f1);
  if (sortKey === 'acc') sortedModels.sort((a, b) => b.acc - a.acc);
  if (sortKey === 'auc') sortedModels.sort((a, b) => b.auc - a.auc);
  buildTable();
}

// ── CHARTS ─────────────────────────────────────
let groupedChartInst, radarChartInst, trainingChartInst;
let aucChartInst, scatterChartInst, featureChartInst;

function initGroupedChart() {
  const ctx = document.getElementById('groupedChart').getContext('2d');
  const labels = MODELS.map(m => m.name);
  groupedChartInst = new Chart(ctx, {
    type: 'bar',
    data: {
      labels,
      datasets: [
        { label: 'Accuracy',  data: MODELS.map(m => m.acc),  backgroundColor: '#58a6ff44', borderColor: '#58a6ff', borderWidth: 2 },
        { label: 'Precision', data: MODELS.map(m => m.prec), backgroundColor: '#3fb95044', borderColor: '#3fb950', borderWidth: 2 },
        { label: 'Recall',    data: MODELS.map(m => m.rec),  backgroundColor: '#ffa65744', borderColor: '#ffa657', borderWidth: 2 },
        { label: 'F1-Score',  data: MODELS.map(m => m.f1),   backgroundColor: '#d2a8ff44', borderColor: '#d2a8ff', borderWidth: 2 },
      ]
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: {
        legend: { labels: { color: '#c9d1d9' } },
        datalabels: { display: false }
      },
      scales: {
        x: { grid: { color: '#21262d' }, ticks: { color: '#8b949e', maxRotation: 30 } },
        y: { grid: { color: '#21262d' }, ticks: { color: '#8b949e', callback: v => v + '%' },
             min: 55, max: 102 }
      }
    }
  });
}

function initRadarChart() {
  const ctx = document.getElementById('radarChart').getContext('2d');
  const categories = ['Accuracy','Precision','Recall','F1-Score','ROC-AUC'];
  radarChartInst = new Chart(ctx, {
    type: 'radar',
    data: {
      labels: categories,
      datasets: MODELS.map((m, i) => ({
        label: m.name,
        data: [m.acc, m.prec, m.rec, m.f1, m.auc],
        borderColor: COLORS[i],
        backgroundColor: COLORS[i] + '15',
        borderWidth: 2,
        pointBackgroundColor: COLORS[i],
        pointRadius: 3,
      }))
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: {
        legend: { labels: { color: '#c9d1d9', font: { size: 11 } }, position: 'bottom' },
        datalabels: { display: false }
      },
      scales: {
        r: {
          min: 60, max: 100,
          grid: { color: '#30363d' },
          angleLines: { color: '#30363d' },
          pointLabels: { color: '#c9d1d9', font: { size: 12 } },
          ticks: { color: '#8b949e', backdropColor: 'transparent', stepSize: 10 }
        }
      }
    }
  });
}

function initTrainingChart() {
  const ctx = document.getElementById('trainingChart').getContext('2d');
  const sorted = [...MODELS].sort((a, b) => b.train - a.train);
  trainingChartInst = new Chart(ctx, {
    type: 'bar',
    data: {
      labels: sorted.map(m => m.name),
      datasets: [{
        label: 'Training Time (s)',
        data: sorted.map(m => m.train),
        backgroundColor: sorted.map((_, i) => COLORS[i % COLORS.length] + 'aa'),
        borderColor:     sorted.map((_, i) => COLORS[i % COLORS.length]),
        borderWidth: 2,
        borderRadius: 6,
      }]
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        datalabels: {
          display: true,
          color: '#c9d1d9', font: { size: 11, weight: 'bold' },
          anchor: 'end', align: 'top',
          formatter: v => v.toFixed(1) + 's'
        }
      },
      scales: {
        x: { grid: { color: '#21262d' }, ticks: { color: '#8b949e', maxRotation: 30 } },
        y: { grid: { color: '#21262d' }, ticks: { color: '#8b949e', callback: v => v + 's' } }
      }
    }
  });
}

function initAUCChart() {
  const ctx = document.getElementById('aucChart').getContext('2d');
  const sorted = [...MODELS].sort((a, b) => b.auc - a.auc);
  aucChartInst = new Chart(ctx, {
    type: 'bar',
    data: {
      labels: sorted.map(m => m.name),
      datasets: [{
        label: 'ROC-AUC %',
        data: sorted.map(m => m.auc),
        backgroundColor: sorted.map((m, i) => COLORS[i % COLORS.length] + 'bb'),
        borderColor:     sorted.map((m, i) => COLORS[i % COLORS.length]),
        borderWidth: 2, borderRadius: 8,
      }]
    },
    options: {
      indexAxis: 'y',
      responsive: true, maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        datalabels: {
          display: true,
          color: '#c9d1d9', font: { size: 11, weight: 'bold' },
          anchor: 'end', align: 'right',
          formatter: v => v.toFixed(2) + '%'
        }
      },
      scales: {
        x: { min: 78, max: 101, grid: { color: '#21262d' },
             ticks: { color: '#8b949e', callback: v => v + '%' } },
        y: { grid: { color: '#21262d' }, ticks: { color: '#c9d1d9' } }
      }
    }
  });
}

function initScatterChart() {
  const ctx = document.getElementById('scatterChart').getContext('2d');
  scatterChartInst = new Chart(ctx, {
    type: 'scatter',
    data: {
      datasets: MODELS.map((m, i) => ({
        label: m.name,
        data: [{ x: m.acc, y: m.f1 }],
        backgroundColor: COLORS[i] + 'cc',
        borderColor: COLORS[i],
        borderWidth: 2,
        pointRadius: 10,
        pointHoverRadius: 13,
      }))
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: {
        legend: { labels: { color: '#c9d1d9', font: { size: 11 } }, position: 'right' },
        datalabels: {
          display: true,
          color: '#c9d1d9', font: { size: 10 },
          formatter: (_, ctx2) => ctx2.dataset.label.split(' ')[0],
          anchor: 'end', align: 'top', offset: 4,
        },
        tooltip: {
          callbacks: {
            label: (ctx2) => `${ctx2.dataset.label}: Acc=${ctx2.raw.x}%, F1=${ctx2.raw.y}%`
          }
        }
      },
      scales: {
        x: { min: 70, max: 101,
             title: { display: true, text: 'Accuracy %', color: '#8b949e' },
             grid: { color: '#21262d' }, ticks: { color: '#8b949e', callback: v => v + '%' } },
        y: { min: 65, max: 101,
             title: { display: true, text: 'F1-Score %', color: '#8b949e' },
             grid: { color: '#21262d' }, ticks: { color: '#8b949e', callback: v => v + '%' } }
      }
    }
  });
}

function initFeatureChart() {
  const ctx = document.getElementById('featureChart').getContext('2d');
  const features = [
    ["Flow IAT Mean", 61665], ["Flow Duration", 98377], ["Fwd IAT Total", 98714],
    ["Flow IAT Std", 177458], ["Bwd Packet Length Min", 183674], ["Idle Min", 184015],
    ["Min Packet Length", 187685], ["Idle Mean", 199589], ["Fwd IAT Max", 205884],
    ["Flow IAT Max", 206297], ["Idle Max", 207491], ["Fwd IAT Std", 220895],
    ["Packet Length Variance", 232889], ["Average Packet Size", 278369],
    ["Packet Length Mean", 285605], ["Max Packet Length", 309349],
    ["Packet Length Std", 323976], ["Bwd Packet Length Max", 342567],
    ["Bwd Packet Length Std", 344294], ["Bwd Packet Length Mean", 358307],
  ];
  featureChartInst = new Chart(ctx, {
    type: 'bar',
    data: {
      labels: features.map(f => f[0]),
      datasets: [{
        label: 'F-Score',
        data: features.map(f => f[1]),
        backgroundColor: features.map((_, i) => {
          const t = i / features.length;
          return `hsla(${200 + t * 80}, 80%, ${45 + t * 25}%, 0.8)`;
        }),
        borderRadius: 5,
        borderWidth: 0,
      }]
    },
    options: {
      indexAxis: 'y',
      responsive: true, maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        datalabels: {
          display: true,
          color: '#c9d1d9', font: { size: 10 },
          anchor: 'end', align: 'right',
          formatter: v => (v / 1000).toFixed(0) + 'K'
        }
      },
      scales: {
        x: { grid: { color: '#21262d' }, ticks: { color: '#8b949e', callback: v => (v/1000).toFixed(0)+'K' } },
        y: { grid: { color: '#21262d' }, ticks: { color: '#c9d1d9', font: { size: 11 } } }
      }
    }
  });
}

// ── CHART TABS ─────────────────────────────────
function showChart(type) {
  document.querySelectorAll('.chart-tab').forEach(t => t.classList.remove('active'));
  event.target.classList.add('active');
  document.getElementById('grouped-chart').classList.add('hidden');
  document.getElementById('radar-chart').classList.add('hidden');
  document.getElementById('training-chart').classList.add('hidden');
  document.getElementById(type + '-chart').classList.remove('hidden');
}

// ── CONFUSION MATRICES ─────────────────────────
function buildConfusionMatrices() {
  const perClass = 85139;
  const grid = document.getElementById('cmGrid');
  grid.innerHTML = MODELS.map(m => {
    const TP = Math.round(m.rec / 100 * perClass);
    const FN = perClass - TP;
    const p  = m.prec / 100;
    const FP = p > 0 ? Math.round(TP * (1 - p) / p) : 0;
    const TN = perClass - FP;
    const fmt2 = n => n >= 1000 ? (n/1000).toFixed(1)+'K' : n;
    return `
    <div class="cm-card fade-in">
      <div class="cm-card-title">${m.icon} ${m.name}</div>
      <div class="cm-card-sub">Accuracy: ${m.acc}% · F1: ${m.f1}%</div>
      <div style="text-align:center; font-size:0.72rem; color:var(--text-muted); margin-bottom:8px;">
        ← Predicted →
      </div>
      <div style="display:grid; grid-template-columns: auto 1fr; gap:6px;">
        <div></div>
        <div style="display:grid; grid-template-columns:1fr 1fr; gap:4px; text-align:center; font-size:0.7rem; color:var(--text-muted); font-weight:600; text-transform:uppercase; letter-spacing:0.05em; margin-bottom:4px;">
          <div>BENIGN</div><div>ATTACK</div>
        </div>
        <div style="display:flex; align-items:center; justify-content:flex-end; padding-right:8px; font-size:0.7rem; color:var(--text-muted); font-weight:600; text-transform:uppercase; writing-mode:vertical-rl; transform:rotate(180deg); letter-spacing:0.05em;">Actual</div>
        <div style="display:grid; grid-template-columns:1fr 1fr; grid-template-rows:1fr 1fr; gap:4px;">
          <div class="cm-cell tn">
            <div class="cm-cell-val">${fmt2(TN)}</div>
            <div class="cm-cell-lbl">TN</div>
          </div>
          <div class="cm-cell fp">
            <div class="cm-cell-val">${fmt2(FP)}</div>
            <div class="cm-cell-lbl">FP</div>
          </div>
          <div class="cm-cell fn">
            <div class="cm-cell-val">${fmt2(FN)}</div>
            <div class="cm-cell-lbl">FN</div>
          </div>
          <div class="cm-cell tp">
            <div class="cm-cell-val">${fmt2(TP)}</div>
            <div class="cm-cell-lbl">TP</div>
          </div>
        </div>
      </div>
    </div>`;
  }).join('');
}

// ── MODEL DETAIL CARDS ─────────────────────────
function buildModelCards() {
  const bestF1 = Math.max(...MODELS.map(m => m.f1));
  document.getElementById('modelCards').innerHTML = MODELS.map(m => {
    const isBest = m.f1 === bestF1;
    const metrics = [
      { name: 'Accuracy',  val: m.acc },
      { name: 'Precision', val: m.prec },
      { name: 'Recall',    val: m.rec },
      { name: 'F1-Score',  val: m.f1 },
      { name: 'ROC-AUC',   val: m.auc },
    ];
    return `
    <div class="model-card ${isBest ? 'best-card' : ''} fade-in">
      <div class="model-card-header">
        <div class="model-icon">${m.icon}</div>
        <div>
          <div class="model-name">${m.name}</div>
          ${isBest ? '<span class="model-best-tag">🏆 Best Model</span>' : ''}
        </div>
      </div>
      <div class="model-metrics">
        ${metrics.map(mt => `
          <div>
            <div class="model-metric-row">
              <span class="model-metric-name">${mt.name}</span>
              <span class="model-metric-val">${mt.val.toFixed(2)}%</span>
            </div>
            <div class="model-metric-bar-bg">
              <div class="model-metric-bar-fill" style="width:${barWidth(mt.val)}%"></div>
            </div>
          </div>
        `).join('')}
        <div class="model-metric-row" style="margin-top:0.4rem; padding-top:0.6rem; border-top:1px solid var(--border);">
          <span class="model-metric-name">Train Time</span>
          <span class="model-metric-val" style="color:var(--orange)">${m.train.toFixed(1)}s</span>
        </div>
      </div>
    </div>`;
  }).join('');
}

// ── INTERSECTION OBSERVER (fade-in) ───────────
function setupObserver() {
  const io = new IntersectionObserver((entries) => {
    entries.forEach(e => {
      if (e.isIntersecting) { e.target.classList.add('visible'); }
    });
  }, { threshold: 0.1 });
  document.querySelectorAll('.fade-in').forEach(el => io.observe(el));
}

// ── COUNTER ANIMATION ──────────────────────────
function animateCounters() {
  document.querySelectorAll('[data-target]').forEach(el => {
    const target = parseInt(el.getAttribute('data-target'));
    const suffix = el.getAttribute('data-suffix') || '';
    let start = 0;
    const duration = 1800;
    const step = target / (duration / 16);
    const timer = setInterval(() => {
      start = Math.min(start + step, target);
      el.textContent = Math.floor(start).toLocaleString() + suffix;
      if (start >= target) clearInterval(timer);
    }, 16);
  });
}

// ── NAVBAR ACTIVE ON SCROLL ─────────────────────
function setupNavScroll() {
  window.addEventListener('scroll', () => {
    const sections = document.querySelectorAll('section[id]');
    let current = '';
    sections.forEach(sec => {
      if (window.scrollY >= sec.offsetTop - 100) current = sec.id;
    });
    document.querySelectorAll('.nav-links a').forEach(a => {
      a.style.color = a.getAttribute('href') === '#' + current ? '#58a6ff' : '';
    });
  });
}

// ── INIT ───────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  buildTable();
  buildConfusionMatrices();
  buildModelCards();
  initGroupedChart();
  initRadarChart();
  initTrainingChart();
  initAUCChart();
  initScatterChart();
  initFeatureChart();
  setupObserver();
  setupNavScroll();

  // Run counter after a short delay
  setTimeout(animateCounters, 300);

  // Re-observe dynamically added .fade-in elements
  setTimeout(() => {
    const io = new IntersectionObserver((entries) => {
      entries.forEach(e => { if (e.isIntersecting) e.target.classList.add('visible'); });
    }, { threshold: 0.1 });
    document.querySelectorAll('.fade-in').forEach(el => io.observe(el));
  }, 100);
});
