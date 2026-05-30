// =============================================================================
// QuantumForecast AI — dashboard.js
// Sparklines, search/filter, Chart.js wrappers, API helpers
// =============================================================================

/* ─── Sparkline renderer (Canvas) ──────────────────────────────────────────── */
function drawSparkline(canvasId, data, colorUp = '#00ff88', colorDown = '#ff4d6d') {
  const canvas = document.getElementById(canvasId);
  if (!canvas || !data || data.length < 2) return;

  const ctx = canvas.getContext('2d');
  const W = canvas.offsetWidth  || 90;
  const H = canvas.offsetHeight || 36;
  canvas.width  = W;
  canvas.height = H;

  const min = Math.min(...data);
  const max = Math.max(...data);
  const range = max - min || 1;

  const color = data[data.length - 1] >= data[0] ? colorUp : colorDown;

  const toX = (i) => (i / (data.length - 1)) * W;
  const toY = (v) => H - ((v - min) / range) * H * 0.85 - H * 0.05;

  // Gradient fill
  const grad = ctx.createLinearGradient(0, 0, 0, H);
  grad.addColorStop(0, color + '44');
  grad.addColorStop(1, color + '00');

  ctx.clearRect(0, 0, W, H);

  // Fill area
  ctx.beginPath();
  ctx.moveTo(toX(0), H);
  data.forEach((v, i) => ctx.lineTo(toX(i), toY(v)));
  ctx.lineTo(toX(data.length - 1), H);
  ctx.closePath();
  ctx.fillStyle = grad;
  ctx.fill();

  // Line
  ctx.beginPath();
  ctx.moveTo(toX(0), toY(data[0]));
  data.forEach((v, i) => ctx.lineTo(toX(i), toY(v)));
  ctx.strokeStyle = color;
  ctx.lineWidth   = 2;
  ctx.lineJoin    = 'round';
  ctx.stroke();
}

/* ─── Init all sparklines on page ──────────────────────────────────────────── */
function initSparklines() {
  document.querySelectorAll('[data-sparkline]').forEach(canvas => {
    const raw = canvas.getAttribute('data-sparkline');
    try {
      const data = JSON.parse(raw);
      drawSparkline(canvas.id, data);
    } catch (e) { /* ignore */ }
  });
}

/* ─── Stock table search/filter ─────────────────────────────────────────────── */
function initTableSearch(inputId, tableId) {
  const input = document.getElementById(inputId);
  const table = document.getElementById(tableId);
  if (!input || !table) return;

  input.addEventListener('input', () => {
    const q = input.value.toLowerCase();
    table.querySelectorAll('tbody tr').forEach(row => {
      const text = row.textContent.toLowerCase();
      row.style.display = text.includes(q) ? '' : 'none';
    });
  });
}

/* ─── Chart.js: Price history line chart ────────────────────────────────────── */
function renderPriceChart(canvasId, labels, data) {
  const ctx = document.getElementById(canvasId);
  if (!ctx) return;

  const grad = ctx.getContext('2d').createLinearGradient(0, 0, 0, 350);
  grad.addColorStop(0, 'rgba(0, 212, 255, 0.25)');
  grad.addColorStop(1, 'rgba(0, 212, 255, 0)');

  return new Chart(ctx, {
    type: 'line',
    data: {
      labels,
      datasets: [{
        label: 'Close Price',
        data,
        borderColor: '#00d4ff',
        backgroundColor: grad,
        borderWidth: 2,
        pointRadius: 0,
        pointHoverRadius: 5,
        pointHoverBackgroundColor: '#00d4ff',
        fill: true,
        tension: 0.3,
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      plugins: {
        legend: { display: false },
        tooltip: {
          backgroundColor: '#1c2128',
          borderColor: '#30363d',
          borderWidth: 1,
          titleColor: '#8b949e',
          bodyColor: '#e6edf3',
          padding: 12,
          callbacks: {
            label: ctx => ` $${ctx.parsed.y.toFixed(2)}`
          }
        }
      },
      scales: {
        x: {
          grid: { color: '#21262d', drawBorder: false },
          ticks: { color: '#484f58', maxTicksLimit: 8, font: { size: 11 } }
        },
        y: {
          grid: { color: '#21262d', drawBorder: false },
          ticks: {
            color: '#8b949e',
            font: { size: 11 },
            callback: v => `$${v.toFixed(0)}`
          }
        }
      }
    }
  });
}

/* ─── Chart.js: RMSE Bar chart (model comparison) ──────────────────────────── */
function renderRMSEBar(canvasId, labels, data) {
  const ctx = document.getElementById(canvasId);
  if (!ctx) return;

  const colors = ['#00d4ff', '#00ff88', '#ff9f43', '#7c3aed'];

  return new Chart(ctx, {
    type: 'bar',
    data: {
      labels,
      datasets: [{
        label: 'RMSE',
        data,
        backgroundColor: labels.map((_, i) => colors[i % colors.length] + 'aa'),
        borderColor:     labels.map((_, i) => colors[i % colors.length]),
        borderWidth: 1,
        borderRadius: 6,
        borderSkipped: false,
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        tooltip: {
          backgroundColor: '#1c2128',
          borderColor: '#30363d',
          borderWidth: 1,
          callbacks: { label: c => ` RMSE: ${c.parsed.y.toFixed(4)}` }
        }
      },
      scales: {
        x: {
          grid: { display: false },
          ticks: { color: '#8b949e', font: { size: 12, weight: '600' } }
        },
        y: {
          grid: { color: '#21262d' },
          ticks: { color: '#8b949e', font: { size: 11 } },
          beginAtZero: false,
        }
      }
    }
  });
}

/* ─── Chart.js: Multi-stock RMSE comparison grouped bar ─────────────────────── */
function renderGroupedBar(canvasId, labels, datasets) {
  const ctx = document.getElementById(canvasId);
  if (!ctx) return;

  return new Chart(ctx, {
    type: 'bar',
    data: { labels, datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: {
          labels: { color: '#8b949e', font: { size: 12 } }
        },
        tooltip: {
          backgroundColor: '#1c2128',
          borderColor: '#30363d',
          borderWidth: 1,
        }
      },
      scales: {
        x: {
          grid: { display: false },
          ticks: { color: '#8b949e', font: { size: 11 }, maxRotation: 45 }
        },
        y: {
          grid: { color: '#21262d' },
          ticks: { color: '#8b949e', font: { size: 11 } },
          beginAtZero: false,
        }
      }
    }
  });
}

/* ─── Forecast chart with actual + prediction lines ─────────────────────────── */
function renderForecastChart(canvasId, histLabels, histData, fcastLabels, fcastData) {
  const ctx = document.getElementById(canvasId);
  if (!ctx) return;

  return new Chart(ctx, {
    type: 'line',
    data: {
      labels: [...histLabels, ...fcastLabels],
      datasets: [
        {
          label: 'Historical',
          data: [...histData, ...new Array(fcastLabels.length).fill(null)],
          borderColor: '#e6edf3',
          backgroundColor: 'transparent',
          borderWidth: 1.5,
          pointRadius: 0,
          tension: 0.2,
        },
        {
          label: 'Forecast',
          data: [...new Array(histLabels.length).fill(null), ...fcastData],
          borderColor: '#00d4ff',
          backgroundColor: 'rgba(0,212,255,0.08)',
          borderWidth: 2,
          pointRadius: 3,
          pointBackgroundColor: '#00d4ff',
          borderDash: [6, 3],
          fill: true,
          tension: 0.3,
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      plugins: {
        legend: { labels: { color: '#8b949e', font: { size: 12 } } },
        tooltip: {
          backgroundColor: '#1c2128',
          borderColor: '#30363d',
          borderWidth: 1,
          callbacks: { label: c => c.parsed.y != null ? ` $${c.parsed.y.toFixed(2)}` : '' }
        }
      },
      scales: {
        x: {
          grid: { color: '#21262d' },
          ticks: { color: '#484f58', maxTicksLimit: 10, font: { size: 11 } }
        },
        y: {
          grid: { color: '#21262d' },
          ticks: { color: '#8b949e', callback: v => `$${v.toFixed(0)}` }
        }
      }
    }
  });
}

/* ─── API helpers ────────────────────────────────────────────────────────────── */
async function fetchJSON(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

/* ─── DOM ready ──────────────────────────────────────────────────────────────── */
document.addEventListener('DOMContentLoaded', () => {
  initSparklines();
  initTableSearch('stock-search', 'stocks-table');
  initTableSearch('compare-search', 'compare-table');

  // Highlight active nav link
  const currentPath = window.location.pathname;
  document.querySelectorAll('.nav-link').forEach(link => {
    if (link.getAttribute('href') === currentPath) {
      link.classList.add('active');
    }
  });
});
