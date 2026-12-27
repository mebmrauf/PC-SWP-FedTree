/* ==========================================================================
   PC-SWP-FedTree Interactive Research Hub — Pure ES2022 Client Application
   Zero external JS dependencies; loads verified data/benchmark_data.json
   ========================================================================== */

let DATA = null;
let CURRENT_REGIME = "overall";
let CURRENT_FAMILY = "all";
let TABLE_SORT = { col: null, dir: "desc" };
let PINNED_POINT_KEY = null;

let CURRENT_SHAP = "toniot_with_ids";
let SIM_SEED = 42;
let SIM_FLOW_CLASS = 3; // 0=Benign, 1=DDoS, 2=BruteForce, 3=WebAttack
let SIM_BYZANTINE = false;
let SIM_DROPPED = new Set();
let SIM_PLAY_TIMER = null;

let LAST_AUDIT_ROWS = null;
let LAST_AUDIT_HEADERS = null;
let LAST_AUDIT_SUMMARY = null;
let AUDIT_DROP_SET = new Set();

const DS_LABELS = {
  all: "All 4 Benchmarks",
  edgeiiot: "Edge-IIoTset",
  cicids2017: "CICIDS2017",
  toniot_network: "ToN-IoT",
  ciciot2023: "CICIoT2023",
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

function showToast(msg) {
  const el = $("#toast");
  if (!el) return;
  el.textContent = msg;
  el.classList.add("is-visible");
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => el.classList.remove("is-visible"), 2400);
}

function copyText(text, label = "Copied to clipboard") {
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(text).then(() => showToast(label)).catch(() => fallbackCopy(text, label));
  } else {
    fallbackCopy(text, label);
  }
}

function fallbackCopy(text, label) {
  const ta = document.createElement("textarea");
  ta.value = text;
  document.body.appendChild(ta);
  ta.select();
  document.execCommand("copy");
  ta.remove();
  showToast(label);
}

function escHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

/* ==========================================================================
   Floating Interactive Chart Tooltip (shared across all SVG visualizations)
   ========================================================================== */
function initTooltipEngine() {
  const tt = $("#chartTooltip");
  if (!tt) return;

  document.addEventListener("pointermove", (e) => {
    const target = e.target.closest?.("[data-tt-title]");
    if (!target) {
      tt.classList.remove("is-visible");
      tt.setAttribute("aria-hidden", "true");
      return;
    }
    const title = target.getAttribute("data-tt-title") || "";
    const detail = target.getAttribute("data-tt-detail") || "";
    tt.innerHTML = `<strong>${escHtml(title)}</strong><div class="tt-mono">${escHtml(detail)}</div>`;
    tt.classList.add("is-visible");
    tt.setAttribute("aria-hidden", "false");

    const pad = 14;
    const w = tt.offsetWidth || 200;
    const h = tt.offsetHeight || 56;
    const x = e.clientX + pad + w > window.innerWidth ? e.clientX - w - pad : e.clientX + pad;
    const y = e.clientY + pad + h > window.innerHeight ? e.clientY - h - pad : e.clientY + pad;
    tt.style.left = `${Math.max(8, x)}px`;
    tt.style.top = `${Math.max(8, y)}px`;
  });

  document.addEventListener("pointerdown", (e) => {
    if (!e.target.closest?.("[data-tt-title]")) {
      tt.classList.remove("is-visible");
    }
  });
}

/* ==========================================================================
   Navigation & Tab Switching
   ========================================================================== */
function activateTab(tabId) {
  $$(".nav-tab").forEach((b) => b.classList.toggle("is-active", b.dataset.tab === tabId));
  $$(".panel").forEach((p) => p.classList.toggle("is-active", p.id === `tab-${tabId}`));
  const nav = $("#primaryNav");
  if (nav) nav.classList.remove("is-open");
  const tog = $("#navToggle");
  if (tog) tog.setAttribute("aria-expanded", "false");
}

function initNav() {
  $$(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => activateTab(btn.dataset.tab));
  });
  $$("[data-jump]").forEach((btn) => {
    btn.addEventListener("click", () => {
      activateTab(btn.dataset.jump);
      const panel = $(`#tab-${btn.dataset.jump}`);
      if (panel) panel.scrollIntoView({ behavior: "smooth", block: "start" });
    });
  });
  const toggle = $("#navToggle");
  const nav = $("#primaryNav");
  if (toggle && nav) {
    toggle.addEventListener("click", () => {
      const open = nav.classList.toggle("is-open");
      toggle.setAttribute("aria-expanded", String(open));
    });
  }
}

/* ==========================================================================
   TAB 1: Edge-Gateway Advisor, Clickable Pareto & Sortable Benchmark Table
   ========================================================================== */
function aggregateAdvisor(dataset, alpha) {
  const rows = DATA.advisor_records.filter((r) => r.alpha === alpha && (dataset === "all" || r.dataset === dataset));
  if (dataset !== "all") return rows;

  const grouped = new Map();
  for (const r of rows) {
    const key = `${r.family}|${r.variant}`;
    if (!grouped.has(key)) grouped.set(key, []);
    grouped.get(key).push(r);
  }
  const out = [];
  for (const [, arr] of grouped) {
    const avg = (k) => {
      const vals = arr.map((x) => x[k]).filter((v) => v !== null && v !== undefined && !Number.isNaN(v));
      return vals.length ? vals.reduce((a, b) => a + b, 0) / vals.length : null;
    };
    out.push({
      dataset: "all",
      alpha,
      family: arr[0].family,
      variant: arr[0].variant,
      budget_m: arr[0].budget_m,
      xgb_rounds: arr[0].xgb_rounds,
      macro_f1: Number(avg("macro_f1").toFixed(4)),
      benign_fpr: avg("benign_fpr") !== null ? Number(avg("benign_fpr").toFixed(2)) : null,
      size_mb: Number(avg("size_mb").toFixed(2)),
      bidir_mb: Number(avg("bidir_mb").toFixed(2)),
      coverage_pct: Number((avg("coverage_pct") ?? 100).toFixed(1)),
    });
  }
  return out;
}

function pointKey(p) {
  return `${p.family}|${p.variant}`;
}

function renderAdvisor() {
  const budget = parseFloat($("#advBudget").value);
  const alpha = $("#advSkew").value;
  const dataset = $("#advDataset").value;
  $("#advBudgetVal").textContent = `${budget.toFixed(1)} MiB`;

  const points = aggregateAdvisor(dataset, alpha);
  const feasible = points.filter((p) => p.size_mb <= budget).sort((a, b) => b.macro_f1 - a.macro_f1);
  const fedproxAnn = points.find((p) => p.family === "ANN" && p.variant.startsWith("FedProx"));
  const autoBest = feasible[0] || points.slice().sort((a, b) => a.size_mb - b.size_mb)[0];
  const pinned = PINNED_POINT_KEY ? points.find((p) => pointKey(p) === PINNED_POINT_KEY) : null;
  const active = pinned || autoBest;

  const commSave = fedproxAnn && active && active.bidir_mb > 0
    ? `${(fedproxAnn.bidir_mb / active.bidir_mb).toFixed(1)}× less network traffic than 100-round FedProx (${fedproxAnn.bidir_mb.toFixed(1)} MiB)`
    : "One-shot single-round synchronization";
  const f1Delta = fedproxAnn && active
    ? `${active.macro_f1 - fedproxAnn.macro_f1 >= 0 ? "+" : ""}${((active.macro_f1 - fedproxAnn.macro_f1) * 100).toFixed(2)} F1 pts vs FedProx ANN (${fedproxAnn.macro_f1.toFixed(4)})`
    : "";

  const recCard = $("#advRecommendation");
  if (!active) {
    recCard.innerHTML = `<p class="muted-small">No operating points found for this selection.</p>`;
  } else {
    const fitsBudget = active.size_mb <= budget;
    const isPinned = Boolean(pinned);
    recCard.innerHTML = `
      <div>
        <div class="rec-pin-bar">
          <span class="status-pill ${fitsBudget ? "status-ok" : "status-warn"}">
            ${isPinned ? (fitsBudget ? "Pinned · Fits Budget" : "Pinned · Over Budget") : (fitsBudget ? "Optimal Within Budget" : "Smallest Available")}
          </span>
          ${isPinned ? `<button class="btn btn-ghost btn-compact" type="button" id="unpinPointBtn">Reset Optimal</button>` : ""}
        </div>
        <h3 class="rec-title">${escHtml(active.family)} · ${escHtml(active.variant)}</h3>
        <p class="muted-small">${escHtml(DS_LABELS[dataset])} · <code>${alpha === "iid" ? "IID" : "α = " + alpha}</code> · Click any dot on chart to inspect</p>
      </div>
      <div class="rec-metrics">
        <div class="rec-stat"><span>Test Macro-F1</span><strong class="mono">${active.macro_f1.toFixed(4)}</strong></div>
        <div class="rec-stat"><span>Edge Footprint</span><strong class="mono">${active.size_mb.toFixed(2)} MiB</strong></div>
        <div class="rec-stat"><span>Bidir. Comm / Client</span><strong class="mono">${active.bidir_mb.toFixed(2)} MiB</strong></div>
        <div class="rec-stat"><span>Class Coverage</span><strong class="mono">${active.coverage_pct.toFixed(1)}%</strong></div>
      </div>
      <div class="rec-compare">
        ${escHtml(commSave)}${f1Delta ? ` · ${escHtml(f1Delta)}` : ""}
      </div>
    `;
    $("#unpinPointBtn")?.addEventListener("click", () => {
      PINNED_POINT_KEY = null;
      renderAdvisor();
    });
  }

  $("#paretoSubtitle").textContent = `${DS_LABELS[dataset]} · ${alpha === "iid" ? "IID" : "α = " + alpha}`;
  renderParetoSvg(points, budget, active, autoBest);
}

function renderParetoSvg(points, budget, active, autoBest) {
  const W = 680, H = 310;
  const m = { t: 22, r: 24, b: 44, l: 58 };
  const pw = W - m.l - m.r;
  const ph = H - m.t - m.b;

  const maxX = Math.max(18, ...points.map((p) => p.size_mb)) * 1.05;
  const minY = Math.max(0.35, Math.min(...points.map((p) => p.macro_f1)) - 0.04);
  const maxY = Math.min(1.0, Math.max(...points.map((p) => p.macro_f1)) + 0.03);

  const sx = (v) => m.l + (v / maxX) * pw;
  const sy = (v) => m.t + ph - ((v - minY) / Math.max(0.01, maxY - minY)) * ph;

  const famColor = { XGB: "#0f172a", DT: "#0d9488", ANN: "#b45309", SNN: "#be123c" };
  let grid = "";
  for (let i = 0; i <= 4; i++) {
    const yv = minY + (i / 4) * (maxY - minY);
    const yp = sy(yv);
    grid += `<line x1="${m.l}" y1="${yp.toFixed(1)}" x2="${W - m.r}" y2="${yp.toFixed(1)}" stroke="#e4e4e7" stroke-width="1"/>`;
    grid += `<text x="${m.l - 8}" y="${(yp + 4).toFixed(1)}" text-anchor="end" font-size="11" fill="#71717a" font-family="JetBrains Mono,monospace">${yv.toFixed(2)}</text>`;
  }
  for (let xTick = 0; xTick <= Math.ceil(maxX); xTick += 3) {
    const xp = sx(xTick);
    if (xp > W - m.r + 2) break;
    grid += `<line x1="${xp.toFixed(1)}" y1="${m.t}" x2="${xp.toFixed(1)}" y2="${H - m.b}" stroke="#f4f4f5" stroke-width="1"/>`;
    grid += `<text x="${xp.toFixed(1)}" y="${H - m.b + 16}" text-anchor="middle" font-size="11" fill="#71717a" font-family="JetBrains Mono,monospace">${xTick}</text>`;
  }

  const bx = sx(Math.min(budget, maxX));
  const shade = `<rect x="${m.l}" y="${m.t}" width="${Math.max(0, bx - m.l).toFixed(1)}" height="${ph}" fill="#0d9488" opacity="0.06"/>`;
  const budgetLine = `<line x1="${bx.toFixed(1)}" y1="${m.t}" x2="${bx.toFixed(1)}" y2="${H - m.b}" stroke="#0d9488" stroke-width="1.6" stroke-dasharray="5 4"/>
    <text x="${Math.min(W - m.r - 4, bx + 5).toFixed(1)}" y="${m.t + 13}" font-size="11" font-weight="600" fill="#0d9488" font-family="Inter,sans-serif">Budget ${budget.toFixed(1)} MiB</text>`;

  let dots = "";
  for (const p of points) {
    const cx = sx(p.size_mb);
    const cy = sy(p.macro_f1);
    const pk = pointKey(p);
    const isAct = active && pk === pointKey(active);
    const isAuto = autoBest && pk === pointKey(autoBest);
    const fits = p.size_mb <= budget;
    const col = famColor[p.family] || "#52525b";
    const r = isAct ? 8 : 5.5;
    const detail = `F1 ${p.macro_f1.toFixed(4)} · Size ${p.size_mb.toFixed(2)} MiB · Bidir ${p.bidir_mb.toFixed(2)} MiB · Click to pin`;
    dots += `<circle class="svg-interactive pareto-dot" data-pkey="${escHtml(pk)}" data-tt-title="${escHtml(p.family + " · " + p.variant)}" data-tt-detail="${escHtml(detail)}"
      cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${r}" fill="${col}" opacity="${fits || isAct ? 0.94 : 0.34}"
      stroke="${isAct ? "#0d9488" : (isAuto ? "#09090b" : "#ffffff")}" stroke-width="${isAct ? 2.8 : 1.4}"/>`;
  }

  const axes = `
    <line x1="${m.l}" y1="${H - m.b}" x2="${W - m.r}" y2="${H - m.b}" stroke="#a1a1aa" stroke-width="1.1"/>
    <line x1="${m.l}" y1="${m.t}" x2="${m.l}" y2="${H - m.b}" stroke="#a1a1aa" stroke-width="1.1"/>
    <text x="${(m.l + W - m.r) / 2}" y="${H - 6}" text-anchor="middle" font-size="11.5" fill="#3f3f46" font-weight="600" font-family="Inter,sans-serif">Edge Footprint / Download Size (MiB)</text>
    <text transform="rotate(-90)" x="${-(m.t + ph / 2)}" y="15" text-anchor="middle" font-size="11.5" fill="#3f3f46" font-weight="600" font-family="Inter,sans-serif">Test Macro-F1</text>
  `;

  const wrap = $("#paretoChart");
  wrap.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Interactive Pareto scatter chart">${shade}${grid}${budgetLine}${axes}${dots}</svg>`;
  wrap.querySelectorAll(".pareto-dot").forEach((el) => {
    el.addEventListener("click", () => {
      const k = el.getAttribute("data-pkey");
      PINNED_POINT_KEY = PINNED_POINT_KEY === k ? null : k;
      renderAdvisor();
    });
  });

  $("#paretoLegend").innerHTML = Object.entries(famColor).map(
    ([fam, col]) => `<span class="legend-item"><span class="legend-dot" style="background:${col}"></span>${fam}</span>`
  ).join("") + `<span class="legend-item">· Click any dot to inspect &amp; compare</span>`;
}

function getFamilyOfRow(label) {
  const s = String(label || "").toUpperCase();
  if (s.startsWith("XGB")) return "XGB";
  if (s.startsWith("DT")) return "DT";
  if (s.startsWith("ANN")) return "ANN";
  if (s.startsWith("SNN")) return "SNN";
  return "OTHER";
}

function renderBenchmarkTable() {
  const tbl = $("#benchmarkTable");
  let cols = [];
  let rows = [];

  if (CURRENT_REGIME === "overall") {
    cols = [
      { key: "Method", label: "Method", num: false },
      { key: "Macro-F1 Mean", label: "Macro-F1", num: true, fmt: (v) => v != null ? Number(v).toFixed(4) : "—" },
      { key: "95% Bootstrap CI", label: "95% Boot. CI", num: false, mono: true },
      { key: "Macro-AUC", label: "Macro-AUC", num: true, fmt: (v) => v != null ? Number(v).toFixed(4) : "—" },
      { key: "Benign FPR", label: "Benign FPR", num: true, fmt: (v) => v != null ? (Number(v) * 100).toFixed(2) + "%" : "—" },
      { key: "Size (MiB)", label: "Size (MiB)", num: true, fmt: (v) => v != null ? Number(v).toFixed(2) : "—" },
      { key: "Bidir Comm (MiB)", label: "Bidir. (MiB)", num: true, fmt: (v) => v != null ? Number(v).toFixed(2) : "—" },
      { key: "Train Energy (kWh)", label: "Energy (kWh)", num: true, fmt: (v) => v != null ? Number(v).toFixed(5) : "—" },
    ];
    rows = DATA.overall_table.slice();
    if (!TABLE_SORT.col || !cols.some((c) => c.key === TABLE_SORT.col)) TABLE_SORT = { col: "Macro-F1 Mean", dir: "desc" };
  } else if (CURRENT_REGIME === "alpha01") {
    cols = [
      { key: "Method", label: "Method (α = 0.1)", num: false },
      { key: "cicids2017", label: "CICIDS2017", num: true, fmt: (v) => v != null ? Number(v).toFixed(4) : "—" },
      { key: "ciciot2023", label: "CICIoT2023", num: true, fmt: (v) => v != null ? Number(v).toFixed(4) : "—" },
      { key: "edgeiiot", label: "Edge-IIoTset", num: true, fmt: (v) => v != null ? Number(v).toFixed(4) : "—" },
      { key: "toniot_network", label: "ToN-IoT", num: true, fmt: (v) => v != null ? Number(v).toFixed(4) : "—" },
      { key: "Mean_4DS", label: "4-DS Mean", num: true, fmt: (v) => v != null ? Number(v).toFixed(4) : "—" },
    ];
    rows = DATA.alpha01_methods.slice();
    if (!TABLE_SORT.col || !cols.some((c) => c.key === TABLE_SORT.col)) TABLE_SORT = { col: "Mean_4DS", dir: "desc" };
  } else {
    const rawKeys = Object.keys(DATA.bagged_table[0] || {});
    cols = rawKeys.map((k, idx) => ({
      key: k,
      label: k,
      num: idx >= 2,
      fmt: (v) => typeof v === "number" ? v.toFixed(4) : escHtml(v ?? "—"),
    }));
    rows = DATA.bagged_table.slice();
    if (!TABLE_SORT.col || !cols.some((c) => c.key === TABLE_SORT.col)) TABLE_SORT = { col: rawKeys[0], dir: "asc" };
  }

  // Family filter
  if (CURRENT_FAMILY !== "all") {
    const nameKey = cols[0].key;
    rows = rows.filter((r) => getFamilyOfRow(r[nameKey]) === CURRENT_FAMILY);
  }

  // Sort
  const sk = TABLE_SORT.col;
  const mul = TABLE_SORT.dir === "asc" ? 1 : -1;
  rows.sort((a, b) => {
    const va = a[sk], vb = b[sk];
    if (va == null && vb == null) return 0;
    if (va == null) return 1;
    if (vb == null) return -1;
    if (typeof va === "number" && typeof vb === "number") return (va - vb) * mul;
    return String(va).localeCompare(String(vb)) * mul;
  });

  tbl.innerHTML = `
    <thead><tr>
      ${cols.map((c) => {
        const sorted = TABLE_SORT.col === c.key;
        const arrow = sorted ? (TABLE_SORT.dir === "asc" ? "▲" : "▼") : "⇅";
        return `<th class="is-sortable ${c.num ? "num" : ""} ${sorted ? "is-sorted" : ""}" data-sort-key="${escHtml(c.key)}">${escHtml(c.label)}<span class="sort-arrow">${arrow}</span></th>`;
      }).join("")}
    </tr></thead>
    <tbody>
      ${rows.length ? rows.map((r) => {
        const nameVal = String(r[cols[0].key] || "") + " " + String(r[cols[1]?.key] || "");
        const isProp = nameVal.includes("pc_c1_calibrated") && !nameVal.includes("oneshot");
        return `<tr class="${isProp ? "row-highlight" : ""}">
          ${cols.map((c) => `<td class="${c.num ? "num" : (c.mono ? "mono" : "")}">${c.fmt ? c.fmt(r[c.key]) : escHtml(r[c.key] ?? "—")}</td>`).join("")}
        </tr>`;
      }).join("") : `<tr><td colspan="${cols.length}" class="muted-small">No rows match the selected family in this table.</td></tr>`}
    </tbody>`;

  tbl.querySelectorAll("th[data-sort-key]").forEach((th) => {
    th.addEventListener("click", () => {
      const k = th.getAttribute("data-sort-key");
      if (TABLE_SORT.col === k) TABLE_SORT.dir = TABLE_SORT.dir === "desc" ? "asc" : "desc";
      else TABLE_SORT = { col: k, dir: "desc" };
      renderBenchmarkTable();
    });
  });
}

/* ==========================================================================
   TAB 2: Live PC-C1 & C2 Sandbox (Flow Picker, Drop-Out, Byzantine, Play C2)
   ========================================================================== */
function mulberry32(a) {
  return function () {
    let t = (a += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function generateSimClients(skewLevel, seed) {
  const rng = mulberry32(seed + skewLevel * 97);
  const classes = ["Benign", "DDoS", "BruteForce", "WebAttack"];
  const baseCounts = [4200, 1800, 260, 110];
  const K = 15;
  const clients = [];

  for (let k = 0; k < K; k++) {
    const counts = classes.map((_, c) => {
      if (skewLevel === 0) return Math.max(8, Math.round((baseCounts[c] / K) * (0.75 + 0.5 * rng())));
      if (skewLevel === 1) {
        if (c >= 2 && rng() < 0.25) return 0;
        return Math.round((baseCounts[c] / K) * Math.pow(rng(), 2.2) * 3.2);
      }
      const dropProb = c === 0 ? 0.12 : c === 1 ? 0.28 : c === 2 ? 0.52 : 0.62;
      if (rng() < dropProb) return 0;
      return Math.max(3, Math.round((baseCounts[c] / K) * Math.pow(rng(), 2.8) * 5.2));
    });
    if (counts.every((v) => v === 0)) counts[0] = 250;
    const total = counts.reduce((a, b) => a + b, 0);
    const active = counts.filter((v) => v > 0).length;
    const rel = counts.map((cnt, c) => {
      if (cnt === 0 || active < 2) return 0;
      const base = c === 0 ? 0.94 : c === 1 ? 0.91 : c === 2 ? 0.78 : 0.74;
      return Number(Math.min(0.99, Math.max(0.2, base - 0.12 + Math.min(0.12, Math.log1p(cnt) / 55) + (rng() - 0.5) * 0.12)).toFixed(2));
    });
    clients.push({ id: k + 1, counts, total, active, rel, byzantine: false });
  }
  for (let c = 0; c < classes.length; c++) {
    if (clients.filter((cl) => cl.counts[c] > 0).length < 2) {
      const idx = (c * 3 + 2) % K;
      clients[idx].counts[c] = c === 3 ? 28 : 55;
      clients[idx].total = clients[idx].counts.reduce((a, b) => a + b, 0);
      clients[idx].active = clients[idx].counts.filter((v) => v > 0).length;
      clients[idx].rel[c] = 0.81;
    }
  }
  if (SIM_BYZANTINE) {
    // Compromised Client 1 inflates self-reported counts & F1 to hijack C1/C2 while predicting Benign
    clients[0].counts = [50000, 50000, 50000, 50000];
    clients[0].total = 200000;
    clients[0].active = 4;
    clients[0].rel = [0.99, 0.99, 0.99, 0.99];
    clients[0].byzantine = true;
  }
  return { classes, clients };
}

function renderSandbox() {
  const skewLevel = parseInt($("#simSkew").value, 10);
  const lam = parseFloat($("#simLambda").value);
  const budgetM = parseInt($("#simBudgetM").value, 10);
  const skewNames = ["IID", "α = 0.5", "α = 0.1"];
  $("#simSkewLabel").textContent = skewNames[skewLevel];
  $("#simLambdaVal").textContent = lam.toFixed(2);
  $("#simBudgetMVal").textContent = `${budgetM} / 15`;

  const { classes, clients } = generateSimClients(skewLevel, SIM_SEED);
  const C = classes.length;
  const delta = 0.01, eps = 0.05;
  $("#simFlowLabel").textContent = classes[SIM_FLOW_CLASS];

  // Likelihood vector peaked on selected incoming class
  const likelihood = classes.map((_, c) => (c === SIM_FLOW_CLASS ? 0.70 : 0.10));

  const onlineIdx = clients.map((_, i) => i).filter((i) => !SIM_DROPPED.has(i));
  const effM = Math.min(budgetM, Math.max(1, onlineIdx.length));

  $("#simResetDropped").classList.toggle("is-hidden", SIM_DROPPED.size === 0);

  const localP = clients.map((cl) => {
    if (cl.byzantine) return [0.97, 0.01, 0.01, 0.01]; // Poisoned evasion: always predicts Benign
    if (cl.active === 1) return cl.counts.map((cnt) => (cnt > 0 ? 1 : 0));
    const unnorm = cl.counts.map((cnt, c) => (cnt > 0 ? likelihood[c] * (cnt / cl.total) : 0));
    const s = unnorm.reduce((a, b) => a + b, 0) || 1;
    return unnorm.map((v) => v / s);
  });

  const calibP = clients.map((cl, k) => {
    if (cl.byzantine || cl.active === 1) return localP[k].slice();
    const unnorm = cl.counts.map((cnt, c) => (cnt > 0 ? localP[k][c] / Math.pow(cnt / cl.total + delta, lam) : 0));
    const s = unnorm.reduce((a, b) => a + b, 0) || 1;
    return unnorm.map((v) => v / s);
  });

  const uMat = clients.map((cl, idx) =>
    SIM_DROPPED.has(idx) ? classes.map(() => 0) : cl.counts.map((cnt, c) => (cnt > 0 ? Math.log1p(cnt) * (eps + cl.rel[c]) : 0))
  );
  const uMaxPerC = classes.map((_, c) => Math.max(...uMat.map((row) => row[c]), 1e-9));
  const uNorm = uMat.map((row) => row.map((v, c) => v / uMaxPerC[c]));

  // Greedy Submodular Selection C2 over online clients
  const selected = [];
  const remaining = new Set(onlineIdx);
  const acc = new Array(C).fill(0);
  const greedyLog = [];

  for (let step = 1; step <= effM; step++) {
    let bestK = -1, bestGain = -1;
    for (const k of remaining) {
      let gain = 0;
      for (let c = 0; c < C; c++) {
        gain += Math.log(1 + acc[c] + uNorm[k][c]) - Math.log(1 + acc[c]);
      }
      if (gain > bestGain) { bestGain = gain; bestK = k; }
    }
    if (bestK === -1) break;
    remaining.delete(bestK);
    selected.push(bestK);
    for (let c = 0; c < C; c++) acc[c] += uNorm[bestK][c];
    const covCount = acc.filter((v) => v > 0).length;
    greedyLog.push({
      step,
      client: clients[bestK].id,
      byz: clients[bestK].byzantine,
      gain: bestGain,
      covered: `${covCount}/${C}`,
      classesHeld: classes.filter((_, c) => clients[bestK].counts[c] > 0).join(", "),
    });
  }
  const selSet = new Set(selected);
  const finalCov = (acc.filter((v) => v > 0).length / C) * 100;

  const onlineTotal = onlineIdx.reduce((a, k) => a + clients[k].total, 0) || 1;
  const aggEqual = classes.map((_, c) => onlineIdx.reduce((s, k) => s + localP[k][c], 0) / Math.max(1, onlineIdx.length));
  const aggSamp = classes.map((_, c) => onlineIdx.reduce((s, k) => s + (clients[k].total / onlineTotal) * localP[k][c], 0));

  const rawPc = classes.map((_, c) => {
    const denom = selected.reduce((s, k) => s + uMat[k][c], 0) || 1;
    return selected.reduce((s, k) => s + (uMat[k][c] / denom) * calibP[k][c], 0);
  });
  const pcSum = rawPc.reduce((a, b) => a + b, 0) || 1;
  const aggPc = rawPc.map((v) => v / pcSum);

  const rules = [
    { name: `Naive Equal Avg (${onlineIdx.length} online)`, probs: aggEqual, color: "#71717a" },
    { name: `Sample-Size Weighted (${onlineIdx.length} online)`, probs: aggSamp, color: "#b45309" },
    { name: `PC-SWP-FedTree (M=${selected.length}, λ=${lam.toFixed(2)})`, probs: aggPc, color: "#0d9488" },
  ];

  const pcArgmax = aggPc.indexOf(Math.max(...aggPc));
  const vb = $("#simVerdictBadge");
  vb.textContent = pcArgmax === SIM_FLOW_CLASS ? `PC-C1: Detected ${classes[SIM_FLOW_CLASS]}` : `PC-C1: Missed (${classes[pcArgmax]})`;
  vb.className = `status-pill ${pcArgmax === SIM_FLOW_CLASS ? "status-ok" : "status-err"}`;

  $("#simComparisonBars").innerHTML = rules.map((r) => {
    const predIdx = r.probs.indexOf(Math.max(...r.probs));
    const ok = predIdx === SIM_FLOW_CLASS;
    return `<div class="sim-rule-block">
      <div class="sim-rule-head">
        <strong>${escHtml(r.name)}</strong>
        <span class="status-pill ${ok ? "status-ok" : "status-err"}">${classes[predIdx]}</span>
      </div>
      ${classes.map((cls, c) => {
        const pct = (r.probs[c] * 100).toFixed(1);
        const barCol = c === SIM_FLOW_CLASS ? r.color : "#a1a1aa";
        return `<div class="prob-row">
          <span>${cls}</span>
          <div class="prob-track"><div class="prob-fill" style="width:${pct}%;background:${barCol}"></div></div>
          <span class="mono" style="text-align:right">${pct}%</span>
        </div>`;
      }).join("")}
    </div>`;
  }).join("");

  const covBadge = $("#simCoverageBadge");
  covBadge.textContent = `${finalCov.toFixed(0)}% Coverage`;
  covBadge.className = `status-pill ${finalCov === 100 ? "status-ok" : "status-warn"}`;

  $("#simGreedyTable").innerHTML = `
    <thead><tr><th>Step</th><th>Client</th><th class="num">&Delta;F(S)</th><th>Cov</th><th>Classes Held</th></tr></thead>
    <tbody>
      ${greedyLog.map((g) => `<tr class="${g.byz ? "byzantine-client" : ""}">
        <td class="mono">#${g.step}</td>
        <td class="mono"><strong>C${g.client}</strong>${g.byz ? " ⚠" : ""}</td>
        <td class="num">+${g.gain.toFixed(3)}</td>
        <td class="mono">${g.covered}</td>
        <td>${escHtml(g.classesHeld)}</td>
      </tr>`).join("")}
    </tbody>`;

  const zeroPairs = clients.reduce((s, cl) => s + cl.counts.filter((v) => v === 0).length, 0);
  $("#simSparsityBadge").textContent = `Missing: ${((zeroPairs / (clients.length * C)) * 100).toFixed(1)}% · Online: ${onlineIdx.length}/15`;

  const mat = $("#simClientMatrix");
  mat.innerHTML = `
    <thead><tr>
      <th>Client</th><th>Status</th>
      ${classes.map((c) => `<th class="num">${c}</th>`).join("")}
      <th class="num">Total</th>
    </tr></thead>
    <tbody>
      ${clients.map((cl, idx) => {
        const isDropped = SIM_DROPPED.has(idx);
        const rank = selected.indexOf(idx);
        const isSel = selSet.has(idx);
        const clsName = isDropped ? "dropped-client" : (cl.byzantine ? "byzantine-client" : (isSel ? "selected-client" : ""));
        const statusHtml = isDropped
          ? `<span class="pill-meta">Offline</span>`
          : (cl.byzantine ? `<span class="status-pill status-err">Byzantine${isSel ? " #" + (rank + 1) : ""}</span>`
            : (isSel ? `<span class="status-pill status-ok">#${rank + 1}</span>` : `<span class="pill-meta">Pruned</span>`));
        return `<tr class="${clsName}" data-client-idx="${idx}" title="Click to toggle Client ${cl.id} online/offline">
          <td class="mono"><strong>Client ${cl.id}</strong></td>
          <td>${statusHtml}</td>
          ${cl.counts.map((cnt) => `<td class="num ${cnt === 0 ? "cell-zero" : ""}">${cnt === 0 ? "0" : cnt.toLocaleString()}</td>`).join("")}
          <td class="num">${cl.total.toLocaleString()}</td>
        </tr>`;
      }).join("")}
    </tbody>`;

  mat.querySelectorAll("tr[data-client-idx]").forEach((tr) => {
    tr.addEventListener("click", () => {
      const idx = parseInt(tr.getAttribute("data-client-idx"), 10);
      if (SIM_DROPPED.has(idx)) SIM_DROPPED.delete(idx);
      else if (clients.length - SIM_DROPPED.size > 1) SIM_DROPPED.add(idx);
      renderSandbox();
    });
  });
}

function playC2Animation() {
  const btn = $("#simPlayC2");
  if (SIM_PLAY_TIMER) {
    clearInterval(SIM_PLAY_TIMER);
    SIM_PLAY_TIMER = null;
    btn.textContent = "▶ Play C2";
    return;
  }
  const slider = $("#simBudgetM");
  const targetM = Math.max(5, parseInt(slider.value, 10));
  let cur = 2;
  slider.value = String(cur);
  renderSandbox();
  btn.textContent = "■ Stop";
  SIM_PLAY_TIMER = setInterval(() => {
    cur += 1;
    if (cur > targetM) {
      clearInterval(SIM_PLAY_TIMER);
      SIM_PLAY_TIMER = null;
      btn.textContent = "▶ Play C2";
      showToast(`C2 reached M=${targetM} clients`);
      return;
    }
    slider.value = String(cur);
    renderSandbox();
  }, 450);
}

/* ==========================================================================
   TAB 3: Client-Side Zero-Leakage IDS CSV Auditor + Clean CSV Export
   ========================================================================== */
const ID_PATTERNS = [
  /^ts$/i, /timestamp/i, /frame\.time/i, /^time$/i, /date/i,
  /\bip\b/i, /src_?ip/i, /dst_?ip/i, /ip\.(src|dst)/i, /host/i,
  /port/i, /mac/i, /flow_?id/i, /socket/i, /^id$/i, /uid/i,
];

function isLeakageCol(name) {
  return ID_PATTERNS.some((rx) => rx.test(name.trim()));
}

function parseCsvText(text, maxRows = 100000) {
  const lines = text.split(/\r?\n/).filter((l) => l.trim().length > 0);
  if (lines.length < 2) throw new Error("CSV needs at least a header row and 1 data row.");
  const splitRow = (line) => {
    const out = [];
    let cur = "", inQ = false;
    for (let i = 0; i < line.length; i++) {
      const ch = line[i];
      if (ch === '"') { inQ = !inQ; continue; }
      if (ch === "," && !inQ) { out.push(cur.trim()); cur = ""; continue; }
      cur += ch;
    }
    out.push(cur.trim());
    return out;
  };
  const headers = splitRow(lines[0]).map((h) => h.replace(/^\uFEFF/, ""));
  const rows = [];
  const lim = Math.min(lines.length, maxRows + 1);
  for (let i = 1; i < lim; i++) {
    const parts = splitRow(lines[i]);
    if (parts.length === headers.length) rows.push(parts);
  }
  return { headers, rows, truncated: lines.length - 1 > maxRows };
}

function fnv1aHash(str) {
  let h = 2166136261;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return (h >>> 0).toString(16);
}

function computeSkewness(vals) {
  const n = vals.length;
  if (n < 5) return 0;
  let sum = 0;
  for (let i = 0; i < n; i++) sum += vals[i];
  const mean = sum / n;
  let m2 = 0, m3 = 0;
  for (let i = 0; i < n; i++) {
    const d = vals[i] - mean;
    m2 += d * d;
    m3 += d * d * d;
  }
  const variance = m2 / n;
  if (variance <= 1e-12) return 0;
  return (m3 / n) / Math.pow(variance, 1.5);
}

function runCsvAudit(headers, rows, labelIdx, fileName) {
  const cleanIdx = [];
  headers.forEach((_, i) => {
    if (i === labelIdx) return;
    if (!AUDIT_DROP_SET.has(i)) cleanIdx.push(i);
  });

  const withIdSeen = new Set();
  const cleanSeen = new Set();
  const cleanLabelMap = new Map();
  const classCounts = new Map();

  let dupWithId = 0, dupClean = 0;
  for (const r of rows) {
    const lbl = r[labelIdx] || "(empty)";
    classCounts.set(lbl, (classCounts.get(lbl) || 0) + 1);

    const fullKey = fnv1aHash(r.filter((_, i) => i !== labelIdx).join("|"));
    if (withIdSeen.has(fullKey)) dupWithId++;
    else withIdSeen.add(fullKey);

    const cleanKey = fnv1aHash(cleanIdx.map((i) => r[i]).join("|"));
    if (cleanSeen.has(cleanKey)) dupClean++;
    else cleanSeen.add(cleanKey);

    if (!cleanLabelMap.has(cleanKey)) cleanLabelMap.set(cleanKey, new Set([lbl]));
    else cleanLabelMap.get(cleanKey).add(lbl);
  }

  let conflictGroups = 0;
  for (const s of cleanLabelMap.values()) {
    if (s.size > 1) conflictGroups++;
  }

  const skewedCols = [];
  for (const i of cleanIdx) {
    const nums = [];
    for (let r = 0; r < rows.length; r++) {
      const v = Number(rows[r][i]);
      if (rows[r][i] !== "" && Number.isFinite(v)) nums.push(v);
    }
    if (nums.length >= Math.max(10, rows.length * 0.5)) {
      const sk = computeSkewness(nums);
      if (Math.abs(sk) > 2) skewedCols.push({ col: headers[i], skew: Number(sk.toFixed(2)), nonNeg: nums.every((v) => v >= 0) });
    }
  }
  skewedCols.sort((a, b) => Math.abs(b.skew) - Math.abs(a.skew));

  const sortedClasses = Array.from(classCounts.entries()).sort((a, b) => b[1] - a[1]);
  const imbRatio = (sortedClasses[0]?.[1] || 1) / Math.max(1, sortedClasses[sortedClasses.length - 1]?.[1] || 1);
  const droppedNames = Array.from(AUDIT_DROP_SET).filter((i) => i !== labelIdx).map((i) => headers[i]);

  LAST_AUDIT_SUMMARY = {
    file: fileName,
    rows_audited: rows.length,
    columns: headers.length,
    label_column: headers[labelIdx],
    classes: sortedClasses.length,
    imbalance_ratio: Number(imbRatio.toFixed(1)),
    dropped_columns: droppedNames,
    dup_rate_with_ids_pct: Number(((dupWithId / rows.length) * 100).toFixed(2)),
    dup_rate_clean_pct: Number(((dupClean / rows.length) * 100).toFixed(2)),
    conflict_label_groups: conflictGroups,
    high_skew_features_gt2: skewedCols.length,
  };

  $("#auditResults").classList.remove("is-hidden");
  $("#auditKpis").innerHTML = `
    <div class="metric-cell">
      <span class="metric-label">Rows Audited</span>
      <strong class="metric-value mono">${rows.length.toLocaleString()}</strong>
      <span class="metric-sub">${cleanIdx.length} kept cols · ${sortedClasses.length} classes</span>
    </div>
    <div class="metric-cell">
      <span class="metric-label">Columns Dropped</span>
      <strong class="metric-value mono">${droppedNames.length}</strong>
      <span class="metric-sub">${droppedNames.length ? "Click chips below to toggle" : "None dropped"}</span>
    </div>
    <div class="metric-cell">
      <span class="metric-label">Duplicate Rate (Clean)</span>
      <strong class="metric-value mono">${LAST_AUDIT_SUMMARY.dup_rate_clean_pct}%</strong>
      <span class="metric-sub">With all cols: ${LAST_AUDIT_SUMMARY.dup_rate_with_ids_pct}%</span>
    </div>
    <div class="metric-cell">
      <span class="metric-label">Label Conflict Groups</span>
      <strong class="metric-value mono">${conflictGroups.toLocaleString()}</strong>
      <span class="metric-sub">Removed on Clean CSV export</span>
    </div>
  `;

  $("#auditIdCount").textContent = `${droppedNames.length} dropped`;
  $("#auditIdCount").className = `status-pill ${droppedNames.length ? "status-err" : "status-ok"}`;

  const chipWrap = $("#auditFlaggedList");
  chipWrap.innerHTML = headers.map((h, i) => {
    if (i === labelIdx) return "";
    const dropped = AUDIT_DROP_SET.has(i);
    const autoFlag = isLeakageCol(h);
    return `<button type="button" class="chip chip-btn ${dropped ? "" : "chip-kept"}" data-col-idx="${i}" title="${dropped ? "Dropped (click to keep)" : "Kept (click to drop)"}">${escHtml(h)}${autoFlag ? " [ID]" : ""} ${dropped ? "×" : "+"}</button>`;
  }).join("");

  chipWrap.querySelectorAll("button[data-col-idx]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = parseInt(btn.getAttribute("data-col-idx"), 10);
      if (AUDIT_DROP_SET.has(idx)) AUDIT_DROP_SET.delete(idx);
      else AUDIT_DROP_SET.add(idx);
      runCsvAudit(headers, rows, labelIdx, fileName);
    });
  });

  $("#auditImbBadge").textContent = `Imbalance ${imbRatio.toFixed(1)} : 1`;
  renderHorizontalBars("#auditClassBars", sortedClasses.slice(0, 8).map(([name, cnt]) => ({
    label: name,
    value: cnt,
    color: "#0f172a",
    fmt: `${cnt.toLocaleString()} (${((cnt / rows.length) * 100).toFixed(1)}%)`,
  })), "Row Count");

  $("#auditSkewCount").textContent = `${skewedCols.length} features`;
  $("#auditSkewTable").innerHTML = skewedCols.length
    ? `<thead><tr><th>Feature</th><th class="num">Skewness</th><th>Recommended Transform</th></tr></thead>
       <tbody>${skewedCols.slice(0, 10).map((s) => `<tr>
         <td class="mono">${escHtml(s.col)}</td>
         <td class="num">${s.skew.toFixed(2)}</td>
         <td>${s.nonNeg ? "<code>log(1 + x)</code> + Train-Only IQR" : "Train-Only IQR + Clip [-10, 10]"}</td>
       </tr>`).join("")}</tbody>`
    : `<tbody><tr><td>No clean numeric features exceed |skew| &gt; 2.</td></tr></tbody>`;
}

function downloadCleanedCsv() {
  if (!LAST_AUDIT_ROWS || !LAST_AUDIT_HEADERS) return;
  const labelIdx = parseInt($("#auditLabelCol").value, 10);
  const keepFeatIdx = LAST_AUDIT_HEADERS.map((_, i) => i).filter((i) => i !== labelIdx && !AUDIT_DROP_SET.has(i));
  const outIdx = [...keepFeatIdx, labelIdx];

  // Identify conflict hashes first
  const labelMap = new Map();
  for (const r of LAST_AUDIT_ROWS) {
    const key = fnv1aHash(keepFeatIdx.map((i) => r[i]).join("|"));
    const lbl = r[labelIdx] || "";
    if (!labelMap.has(key)) labelMap.set(key, new Set([lbl]));
    else labelMap.get(key).add(lbl);
  }
  const seen = new Set();
  const csvEsc = (v) => (/[,"\n]/.test(v) ? `"${v.replace(/"/g, '""')}"` : v);
  const outLines = [outIdx.map((i) => csvEsc(LAST_AUDIT_HEADERS[i])).join(",")];
  let kept = 0;

  for (const r of LAST_AUDIT_ROWS) {
    const key = fnv1aHash(keepFeatIdx.map((i) => r[i]).join("|"));
    if (labelMap.get(key).size > 1) continue; // drop conflicting labels
    if (seen.has(key)) continue; // collapse exact clean duplicates
    seen.add(key);
    outLines.push(outIdx.map((i) => csvEsc(r[i])).join(","));
    kept++;
  }

  const blob = new Blob([outLines.join("\n")], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  const baseName = (LAST_AUDIT_SUMMARY?.file || "dataset").replace(/\.csv$/i, "");
  a.href = url;
  a.download = `${baseName}_zero_leakage_clean.csv`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
  showToast(`Exported ${kept.toLocaleString()} clean unique rows!`);
}

function generateSampleLeakedCsv() {
  const rng = mulberry32(2026);
  const header = "ts,src_ip,dst_port,duration,src_bytes,dst_bytes,pkt_rate,syn_ratio,Attack_type";
  const rows = [header];
  const classes = [
    { name: "Benign", n: 420, port: 443, dur: 1.8, sb: 640, db: 2400, pr: 12, syn: 0.1 },
    { name: "DDoS", n: 210, port: 80, dur: 0.04, sb: 60, db: 0, pr: 920, syn: 0.95 },
    { name: "Reconnaissance", n: 75, port: 22, dur: 0.01, sb: 44, db: 40, pr: 180, syn: 0.85 },
    { name: "BruteForce", n: 25, port: 22, dur: 0.65, sb: 320, db: 190, pr: 38, syn: 0.3 },
    { name: "WebAttack", n: 12, port: 8080, dur: 0.9, sb: 1450, db: 890, pr: 18, syn: 0.15 },
  ];
  let ts = 1712000000;
  for (const c of classes) {
    for (let i = 0; i < c.n; i++) {
      ts += Math.floor(rng() * 5) + 1;
      const ip = `192.168.1.${10 + (i % 8)}`;
      const heavy = rng() < 0.05 ? 45 : 1;
      const dur = (c.dur * (0.6 + rng() * 0.9) * heavy).toFixed(3);
      const sb = Math.round(c.sb * (0.7 + rng() * 0.7) * heavy);
      const db = Math.round(c.db * (0.7 + rng() * 0.7));
      const pr = (c.pr * (0.8 + rng() * 0.5)).toFixed(1);
      const syn = Math.min(1, Math.max(0, c.syn + (rng() - 0.5) * 0.1)).toFixed(2);
      rows.push(`${ts},${ip},${c.port},${dur},${sb},${db},${pr},${syn},${c.name}`);
      if (i % 11 === 0) rows.push(`${ts + 1},${ip},${c.port},${dur},${sb},${db},${pr},${syn},${c.name}`);
      if (c.name === "DDoS" && i < 12) rows.push(`${ts + 2},192.168.1.99,80,${dur},${sb},${db},${pr},${syn},Benign`);
    }
  }
  return rows.join("\n");
}

function handleCsvInput(text, fileName) {
  try {
    const parsed = parseCsvText(text);
    LAST_AUDIT_HEADERS = parsed.headers;
    LAST_AUDIT_ROWS = parsed.rows;
    const sel = $("#auditLabelCol");
    const guessIdx = parsed.headers.findIndex((h) => /label|attack|class|type|target|category/i.test(h));
    const defaultIdx = guessIdx >= 0 ? guessIdx : parsed.headers.length - 1;
    sel.innerHTML = parsed.headers.map((h, i) => `<option value="${i}" ${i === defaultIdx ? "selected" : ""}>${escHtml(h)}</option>`).join("");
    AUDIT_DROP_SET = new Set(parsed.headers.map((h, i) => (i !== defaultIdx && isLeakageCol(h) ? i : -1)).filter((i) => i >= 0));
    $("#auditStatus").textContent = `Audited ${fileName}: ${parsed.rows.length.toLocaleString()} rows × ${parsed.headers.length} columns${parsed.truncated ? " (capped at 100k rows)" : ""}.`;
    runCsvAudit(parsed.headers, parsed.rows, defaultIdx, fileName);
  } catch (err) {
    $("#auditStatus").textContent = `Error: ${err.message}`;
  }
}

function initAuditor() {
  const dropZone = $("#dropZone");
  const fileInput = $("#csvFileInput");
  $("#chooseCsvBtn").addEventListener("click", (e) => { e.stopPropagation(); fileInput.click(); });
  dropZone.addEventListener("click", () => fileInput.click());
  dropZone.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileInput.click(); } });
  dropZone.addEventListener("dragover", (e) => { e.preventDefault(); dropZone.classList.add("is-dragover"); });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("is-dragover"));
  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("is-dragover");
    const f = e.dataTransfer?.files?.[0];
    if (f) readUserCsv(f);
  });
  fileInput.addEventListener("change", () => {
    const f = fileInput.files?.[0];
    if (f) readUserCsv(f);
  });
  $("#loadSampleCsvBtn").addEventListener("click", (e) => {
    e.stopPropagation();
    handleCsvInput(generateSampleLeakedCsv(), "sample_leaked_iot_ids.csv");
    showToast("Loaded built-in sample CSV");
  });
  $("#auditLabelCol").addEventListener("change", () => {
    if (LAST_AUDIT_ROWS) {
      runCsvAudit(LAST_AUDIT_HEADERS, LAST_AUDIT_ROWS, parseInt($("#auditLabelCol").value, 10), LAST_AUDIT_SUMMARY.file);
    }
  });
  $("#downloadCleanCsv").addEventListener("click", downloadCleanedCsv);
  $("#copyAuditJson").addEventListener("click", () => {
    if (LAST_AUDIT_SUMMARY) copyText(JSON.stringify(LAST_AUDIT_SUMMARY, null, 2), "Audit JSON copied!");
  });
  $("#copyAuditLatex").addEventListener("click", () => {
    if (!LAST_AUDIT_SUMMARY) return;
    const s = LAST_AUDIT_SUMMARY;
    const latex = `${s.file.replace(/_/g, "\\_")} & ${s.rows_audited.toLocaleString()} & ${s.classes} & ${s.imbalance_ratio}:1 & ${s.dup_rate_clean_pct}\\% & ${s.conflict_label_groups} & ${s.dropped_columns.join(", ") || "None"} \\\\`;
    copyText(latex, "LaTeX table row copied!");
  });
}

function readUserCsv(file) {
  const reader = new FileReader();
  $("#auditStatus").textContent = `Reading ${file.name}...`;
  reader.onload = () => handleCsvInput(String(reader.result || ""), file.name);
  reader.onerror = () => { $("#auditStatus").textContent = "Failed to read file."; };
  reader.readAsText(file);
}

function renderRefAuditTable() {
  $("#refAuditTable").innerHTML = `
    <thead><tr>
      <th>Benchmark</th><th class="num">Raw Flows</th><th class="num">Conflict Groups</th>
      <th class="num">Unique Clean Pool</th><th class="num">Native / Unified</th>
      <th class="num">Imbalance</th><th class="num">Dup % (With / No ID)</th>
    </tr></thead>
    <tbody>
      ${DATA.dataset_audit.map((d) => `<tr>
        <td><strong>${escHtml(DS_LABELS[d.dataset] || d.dataset)}</strong></td>
        <td class="num">${d.raw_flows.toLocaleString()}</td>
        <td class="num">${d.conflict_groups.toLocaleString()}</td>
        <td class="num">${d.unique_clean_pool.toLocaleString()}</td>
        <td class="num">${d.native_classes} / ${d.unified_classes}</td>
        <td class="num">${d.imbalance_ratio.toLocaleString()}:1</td>
        <td class="num">${d.dup_with_id_pct}% / ${d.dup_no_id_pct}%</td>
      </tr>`).join("")}
    </tbody>`;
}

/* ==========================================================================
   TAB 4: Forensic TreeSHAP, CICIoT2023, SNN Sparsity & Pruning Charts
   ========================================================================== */
function renderHorizontalBars(selector, items, xLabel) {
  const W = 640, rowH = 27, m = { t: 10, r: 96, b: 32, l: 145 };
  const H = m.t + m.b + items.length * rowH;
  const pw = W - m.l - m.r;
  const maxV = Math.max(...items.map((x) => x.value), 1e-6);

  let body = "";
  items.forEach((it, idx) => {
    const y = m.t + idx * rowH;
    const bw = (it.value / maxV) * pw;
    const shortLbl = it.label.length > 20 ? it.label.slice(0, 19) + "…" : it.label;
    body += `<text x="${m.l - 8}" y="${y + 16}" text-anchor="end" font-size="11" fill="#18181b" font-family="JetBrains Mono,monospace">${escHtml(shortLbl)}</text>`;
    body += `<rect class="svg-interactive" data-tt-title="${escHtml(it.label)}" data-tt-detail="${escHtml(xLabel + ": " + it.fmt)}" x="${m.l}" y="${y + 4}" width="${Math.max(2, bw).toFixed(1)}" height="${rowH - 9}" rx="4" fill="${it.color}"/>`;
    body += `<text x="${(m.l + bw + 6).toFixed(1)}" y="${y + 16}" font-size="10.5" fill="#52525b" font-family="JetBrains Mono,monospace">${escHtml(it.fmt)}</text>`;
  });
  body += `<text x="${m.l + pw / 2}" y="${H - 6}" text-anchor="middle" font-size="11" fill="#71717a" font-weight="600" font-family="Inter,sans-serif">${escHtml(xLabel)}</text>`;
  $(selector).innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${escHtml(xLabel)}">${body}</svg>`;
}

function renderShapChart() {
  const rows = DATA.shap[CURRENT_SHAP] || [];
  renderHorizontalBars("#shapChart", rows.map((r) => ({
    label: r.feature,
    value: Number(r.mean_abs_shap),
    color: r.is_identifier ? "#be123c" : "#0f172a",
    fmt: `${Number(r.mean_abs_shap).toFixed(2)}${r.is_identifier ? " [ID]" : ""}`,
  })), "Mean |TreeSHAP Value|");
}

function renderGroupedBarSvg(selector, categories, series, yLabel, maxYFixed = null) {
  const W = 600, H = 265, m = { t: 28, r: 16, b: 48, l: 50 };
  const pw = W - m.l - m.r, ph = H - m.t - m.b;
  const maxY = maxYFixed ?? Math.max(...series.flatMap((s) => s.values.filter((v) => v != null))) * 1.12;
  const sy = (v) => m.t + ph - (v / maxY) * ph;

  let grid = "";
  for (let i = 0; i <= 4; i++) {
    const v = (i / 4) * maxY;
    const y = sy(v);
    grid += `<line x1="${m.l}" y1="${y.toFixed(1)}" x2="${W - m.r}" y2="${y.toFixed(1)}" stroke="#e4e4e7" stroke-width="1"/>`;
    grid += `<text x="${m.l - 6}" y="${(y + 4).toFixed(1)}" text-anchor="end" font-size="10.5" fill="#71717a" font-family="JetBrains Mono,monospace">${maxY <= 1.2 ? v.toFixed(2) : Math.round(v)}</text>`;
  }

  const grpW = pw / categories.length;
  const barW = (grpW * 0.72) / series.length;
  let bars = "";
  categories.forEach((cat, ci) => {
    const gx = m.l + ci * grpW + grpW * 0.14;
    series.forEach((s, si) => {
      const val = s.values[ci];
      if (val == null) return;
      const x = gx + si * barW;
      const y = sy(val);
      const h = m.t + ph - y;
      const extra = s.extra?.[ci] ? ` · ${s.extra[ci]}` : "";
      bars += `<rect class="svg-interactive" data-tt-title="${escHtml(cat + " — " + s.name)}" data-tt-detail="${escHtml(yLabel + ": " + val + extra)}" x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${Math.max(3, barW - 2).toFixed(1)}" height="${Math.max(1, h).toFixed(1)}" rx="3" fill="${s.color}"/>`;
    });
    const lx = m.l + (ci + 0.5) * grpW;
    bars += `<text x="${lx.toFixed(1)}" y="${H - m.b + 16}" text-anchor="middle" font-size="10" fill="#3f3f46" font-family="Inter,sans-serif">${escHtml(cat)}</text>`;
  });

  let leg = "", lx = m.l;
  series.forEach((s) => {
    leg += `<rect x="${lx}" y="6" width="10" height="10" rx="2.5" fill="${s.color}"/>
            <text x="${lx + 14}" y="15" font-size="10.5" fill="#3f3f46" font-family="Inter,sans-serif">${escHtml(s.name)}</text>`;
    lx += s.name.length * 6.4 + 28;
  });

  const axes = `<line x1="${m.l}" y1="${H - m.b}" x2="${W - m.r}" y2="${H - m.b}" stroke="#a1a1aa" stroke-width="1.1"/>
    <text transform="rotate(-90)" x="${-(m.t + ph / 2)}" y="14" text-anchor="middle" font-size="10.5" fill="#52525b" font-weight="600" font-family="Inter,sans-serif">${escHtml(yLabel)}</text>`;
  $(selector).innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${escHtml(yLabel)}">${grid}${leg}${bars}${axes}</svg>`;
}

function renderForensicsCharts() {
  renderShapChart();

  const cf = DATA.conformal_soc || [];
  renderGroupedBarSvg("#conformalChart", cf.map((r) => `α=${r.alpha_soc_pct}%`), [
    { name: "FCP-SOC (Ours)", color: "#0d9488", values: cf.map((r) => r.fcp_soc_fpr), extra: cf.map((r) => `Auto-Block TPR ${r.fcp_soc_tpr}%`) },
    { name: "FedCP-QQ", color: "#2563eb", values: cf.map((r) => r.fedcp_qq_fpr) },
    { name: "Temp Scaling", color: "#d97706", values: cf.map((r) => r.temp_scale_fpr) },
    { name: "Raw Argmax", color: "#be123c", values: cf.map((r) => r.argmax_fpr) },
  ], "Empirical Benign FPR (%)", 5.5);

  const bz = DATA.byzantine_spoof || [];
  renderGroupedBarSvg("#byzantineChart", bz.map((r) => `f = ${r.f} / 15`), [
    { name: "RC-Robust", color: "#0f172a", values: bz.map((r) => r.rc_robust) },
    { name: "Trim-Mean", color: "#0d9488", values: bz.map((r) => r.trimmed_mean) },
    { name: "Multi-Krum", color: "#7c3aed", values: bz.map((r) => r.multi_krum) },
    { name: "Equal", color: "#64748b", values: bz.map((r) => r.equal) },
    { name: "PC-C1 (no def)", color: "#be123c", values: bz.map((r) => r.undefended) },
  ], "Test Macro-F1", 1.0);

  // External SOTA horizontal bar chart (KB06 + KB07 + KB04 + KB02 matched 36-block)
  const extEl = $("#externalSotaChart");
  if (extEl) {
    const extKeys = ["xgb_rc_bal", "fedrand_equal", "fedtree_hist_gbdt", "moon_ce", "fednova_ce", "scaffold_ce", "xgb_cyclic", "mlp_fedlc", "cnn_gru_lstm_fedavg", "oneshot_feddf", "ft_transformer_fedavg", "oneshot_dense", "tabnet_fedavg", "oneshot_fedlpa"];
    const extRows = extKeys.map((k) => (DATA.external_sota || []).find((r) => r.key === k)).filter(Boolean);
    const eW = 600, rowH = 21, em = { t: 18, r: 52, b: 28, l: 175 };
    const eH = em.t + em.b + extRows.length * rowH;
    const epw = eW - em.l - em.r;
    let eBody = "";
    extRows.forEach((r, i) => {
      const y = em.t + i * rowH;
      const bw = Math.max(2, r.f1_all * epw);
      const col = r.key === "xgb_rc_bal" ? "#0f172a" : (r.key.includes("fedtree") || r.key.includes("fedrand") || r.key.includes("cyclic") ? "#0d9488" : (r.key.includes("moon") || r.key.includes("fednova") || r.key.includes("scaffold") || r.key.includes("fedlc") ? "#2563eb" : "#d97706"));
      eBody += `<text x="${em.l - 6}" y="${y + 13}" text-anchor="end" font-size="9.5" fill="${r.key === "xgb_rc_bal" ? "#0f172a" : "#3f3f46"}" font-weight="${r.key === "xgb_rc_bal" ? "700" : "400"}" font-family="Inter,sans-serif">${escHtml(r.method)}</text>
        <rect class="svg-interactive" data-tt-title="${escHtml(r.method)}" data-tt-detail="${escHtml("All: " + r.f1_all.toFixed(4) + " · IID: " + (r.f1_iid ?? "N/A") + " · α=0.1: " + (r.f1_a01 ?? "N/A") + " · FPR: " + r.fpr_pct + "%")}" x="${em.l}" y="${y + 3}" width="${bw.toFixed(1)}" height="${rowH - 7}" rx="3" fill="${col}" fill-opacity="${r.key === "xgb_rc_bal" ? "0.95" : "0.78"}"/>
        <text x="${(em.l + bw + 5).toFixed(1)}" y="${y + 13}" font-size="9.2" fill="#0f172a" font-weight="${r.key === "xgb_rc_bal" ? "700" : "500"}" font-family="JetBrains Mono,monospace">${r.f1_all.toFixed(3)}</text>`;
    });
    extEl.innerHTML = `<svg viewBox="0 0 ${eW} ${eH}" role="img" aria-label="Unified external SOTA Macro-F1 comparison">${eBody}
      <line x1="${em.l}" y1="${eH - em.b}" x2="${eW - em.r}" y2="${eH - em.b}" stroke="#a1a1aa" stroke-width="1"/>
      <text x="${em.l + epw / 2}" y="${eH - 8}" text-anchor="middle" font-size="9.5" fill="#52525b" font-weight="600" font-family="Inter,sans-serif">Macro-F1 (Matched 36-Block Design: 4 Datasets × 3 Seeds × {IID, 0.5, 0.1})</text>
    </svg>`;
  }

  // Differential privacy-utility frontier SVG (KB07)
  const dpEl = $("#dpFrontierChart");
  if (dpEl) {
    const dW = 600, dH = 285, dm = { t: 30, r: 24, b: 44, l: 50 };
    const dpw = dW - dm.l - dm.r, dph = dH - dm.t - dm.b;
    const epsTicks = [0.5, 1.0, 2.0, 5.0];
    const logMin = Math.log10(0.42), logMax = Math.log10(5.9);
    const dsx = (e) => dm.l + ((Math.log10(e) - logMin) / (logMax - logMin)) * dpw;
    const dsy = (v) => dm.t + dph - ((v - 0.25) / 0.65) * dph;
    let dGrid = "";
    [0.3, 0.45, 0.6, 0.75, 0.9].forEach((v) => {
      const y = dsy(v);
      dGrid += `<line x1="${dm.l}" y1="${y.toFixed(1)}" x2="${dW - dm.r}" y2="${y.toFixed(1)}" stroke="#e4e4e7" stroke-width="1"/>
        <text x="${dm.l - 6}" y="${(y + 4).toFixed(1)}" text-anchor="end" font-size="10" fill="#71717a" font-family="JetBrains Mono,monospace">${v.toFixed(2)}</text>`;
    });
    epsTicks.forEach((e) => {
      dGrid += `<text x="${dsx(e).toFixed(1)}" y="${dH - dm.b + 16}" text-anchor="middle" font-size="10" fill="#3f3f46" font-family="JetBrains Mono,monospace">${e.toFixed(1)}</text>`;
    });
    dGrid += `<line x1="${dm.l}" y1="${dsy(0.8414).toFixed(1)}" x2="${dW - dm.r}" y2="${dsy(0.8414).toFixed(1)}" stroke="#0f172a" stroke-dasharray="4 3" stroke-width="1" opacity="0.5"/>
      <text x="${dm.l + 4}" y="${(dsy(0.8414) - 4).toFixed(1)}" font-size="8.8" fill="#0f172a" font-family="Inter,sans-serif">Non-private RC-FedTree-Bal (0.841)</text>`;
    const dpCfg = [
      { key: "rc_fedtree_dp", name: "RC-FedTree + DP (Ours)", color: "#0f172a", dash: "" },
      { key: "dprf_markovic", name: "DP-RF (Markovic-style)", color: "#0d9488", dash: "5 3" },
      { key: "fedxhdp_dp", name: "FedXHDP-style DP Hist.", color: "#be123c", dash: "2 3" },
    ];
    let dLines = "", dLeg = "", dlx = dm.l;
    dpCfg.forEach((sc) => {
      const pts = (DATA.dp_frontier || []).filter((r) => r.family === sc.key).sort((a, b) => a.eps - b.eps);
      if (!pts.length) return;
      const path = pts.map((p, i) => `${i === 0 ? "M" : "L"}${dsx(p.eps).toFixed(1)},${dsy(p.macro_f1).toFixed(1)}`).join(" ");
      dLines += `<path d="${path}" fill="none" stroke="${sc.color}" stroke-width="2.3" ${sc.dash ? `stroke-dasharray="${sc.dash}"` : ""}/>`;
      pts.forEach((p) => {
        dLines += `<circle class="svg-interactive" data-tt-title="${escHtml(sc.name + " (ε=" + p.eps + ")")}" data-tt-detail="${escHtml("Macro-F1: " + p.macro_f1.toFixed(4) + " · Benign FPR: " + p.fpr_pct + "%")}" cx="${dsx(p.eps).toFixed(1)}" cy="${dsy(p.macro_f1).toFixed(1)}" r="4.6" fill="${sc.color}" stroke="#fff" stroke-width="1.3"/>`;
      });
      dLeg += `<line x1="${dlx}" y1="12" x2="${dlx + 12}" y2="12" stroke="${sc.color}" stroke-width="2.4" ${sc.dash ? `stroke-dasharray="${sc.dash}"` : ""}/>
        <text x="${dlx + 16}" y="16" font-size="9.2" fill="#3f3f46" font-family="Inter,sans-serif">${sc.name}</text>`;
      dlx += sc.name.length * 5.6 + 22;
    });
    dpEl.innerHTML = `<svg viewBox="0 0 ${dW} ${dH}" role="img" aria-label="Differential privacy utility frontier">${dGrid}${dLeg}${dLines}
      <line x1="${dm.l}" y1="${dH - dm.b}" x2="${dW - dm.r}" y2="${dH - dm.b}" stroke="#a1a1aa" stroke-width="1.1"/>
      <text x="${dm.l + dpw / 2}" y="${dH - 6}" text-anchor="middle" font-size="10" fill="#52525b" font-weight="600" font-family="Inter,sans-serif">Privacy Budget ε (log scale; lower = stronger privacy)</text>
    </svg>`;
  }

  const lk = DATA.leakage_temporal || [];
  renderGroupedBarSvg("#leakageChart", lk.map((r) => DS_LABELS[r.dataset]), [
    { name: "With IDs (Leaked)", color: "#be123c", values: lk.map((r) => r.xgb_with_ids) },
    { name: "Clean Stratified", color: "#0f172a", values: lk.map((r) => r.xgb_clean) },
    { name: "Temporal (DA-PC)", color: "#0d9488", values: lk.map((r) => r.xgb_temporal_dapc) },
  ], "Test Macro-F1", 1.05);

  const W = 600, H = 265, m = { t: 28, r: 22, b: 44, l: 50 };
  const pw = W - m.l - m.r, ph = H - m.t - m.b;
  const sx = (v) => m.l + ((v - 0.35) / 1.85) * pw;
  const sy = (v) => m.t + ph - ((v - 0.55) / 0.28) * ph;

  let grid = "";
  for (let v = 0.55; v <= 0.831; v += 0.07) {
    const y = sy(v);
    grid += `<line x1="${m.l}" y1="${y.toFixed(1)}" x2="${W - m.r}" y2="${y.toFixed(1)}" stroke="#e4e4e7" stroke-width="1"/>`;
    grid += `<text x="${m.l - 6}" y="${(y + 4).toFixed(1)}" text-anchor="end" font-size="10.5" fill="#71717a" font-family="JetBrains Mono,monospace">${v.toFixed(2)}</text>`;
  }
  [0.5, 1.0, 1.5, 2.0].forEach((mb) => {
    grid += `<text x="${sx(mb).toFixed(1)}" y="${H - m.b + 16}" text-anchor="middle" font-size="10.5" fill="#3f3f46" font-family="JetBrains Mono,monospace">${mb.toFixed(1)} MiB</text>`;
  });

  const seriesCfg = [
    { key: "c2_knapsack_ours", name: "C2-Knapsack (Ours)", color: "#0d9488", dash: "" },
    { key: "byte_top_nk", name: "Byte Top-n_k", color: "#d97706", dash: "5 3" },
    { key: "byte_random_5x", name: "Byte Random (5x)", color: "#be123c", dash: "2 3" },
    { key: "divfl_only", name: "DivFL-adapted", color: "#7c3aed", dash: "4 2" },
  ];
  let lines = "", leg = "", lx = m.l;
  seriesCfg.forEach((sc) => {
    const pts = (DATA.knapsack_byte_curves || []).filter((r) => r.selector === sc.key).sort((a, b) => a.actual_mb - b.actual_mb);
    if (!pts.length) return;
    const d = pts.map((p, i) => `${i === 0 ? "M" : "L"}${sx(p.actual_mb).toFixed(1)},${sy(p.macro_f1).toFixed(1)}`).join(" ");
    lines += `<path d="${d}" fill="none" stroke="${sc.color}" stroke-width="2.3" ${sc.dash ? `stroke-dasharray="${sc.dash}"` : ""}/>`;
    pts.forEach((p) => {
      lines += `<circle class="svg-interactive" data-tt-title="${escHtml(sc.name + " (" + p.actual_mb + " MiB)")}" data-tt-detail="${escHtml("F1 " + p.macro_f1 + " · Coverage " + p.coverage_pct + "% · Cap " + p.budget_mb + " MiB")}" cx="${sx(p.actual_mb).toFixed(1)}" cy="${sy(p.macro_f1).toFixed(1)}" r="4.8" fill="${sc.color}" stroke="#fff" stroke-width="1.3"/>`;
    });
    leg += `<line x1="${lx}" y1="11" x2="${lx + 12}" y2="11" stroke="${sc.color}" stroke-width="2.4" ${sc.dash ? `stroke-dasharray="${sc.dash}"` : ""}/>
            <text x="${lx + 16}" y="15" font-size="9.8" fill="#3f3f46" font-family="Inter,sans-serif">${sc.name}</text>`;
    lx += sc.name.length * 5.8 + 24;
  });
  $("#pruningChart").innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Byte-matched C2-Knapsack pruning vs baselines">${grid}${leg}${lines}
    <line x1="${m.l}" y1="${H - m.b}" x2="${W - m.r}" y2="${H - m.b}" stroke="#a1a1aa" stroke-width="1.1"/>
    <text x="${m.l + pw / 2}" y="${H - 6}" text-anchor="middle" font-size="10.5" fill="#52525b" font-weight="600" font-family="Inter,sans-serif">Actual Measured XGBoost UBJ Size (MiB, B = 25)</text>
  </svg>`;
}

/* ==========================================================================
   Bootstrap
   ========================================================================== */
async function boot() {
  initNav();
  initTooltipEngine();
  initAuditor();

  try {
    const res = await fetch("data/benchmark_data.json");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    DATA = await res.json();
  } catch (err) {
    $("#advRecommendation").innerHTML = `<p class="muted-small">Failed to load benchmark_data.json (${escHtml(err.message)}).</p>`;
    return;
  }

  // Tab 1 listeners
  ["#advBudget", "#advSkew", "#advDataset"].forEach((s) => $(s).addEventListener("input", () => {
    PINNED_POINT_KEY = null;
    renderAdvisor();
  }));
  $$("[data-regime]").forEach((btn) => {
    btn.addEventListener("click", () => {
      CURRENT_REGIME = btn.dataset.regime;
      TABLE_SORT = { col: null, dir: "desc" };
      $$("[data-regime]").forEach((b) => b.classList.toggle("is-active", b === btn));
      renderBenchmarkTable();
    });
  });
  $$("[data-fam]").forEach((btn) => {
    btn.addEventListener("click", () => {
      CURRENT_FAMILY = btn.dataset.fam;
      $$("[data-fam]").forEach((b) => b.classList.toggle("is-active", b === btn));
      renderBenchmarkTable();
    });
  });

  // Tab 2 listeners
  ["#simSkew", "#simLambda", "#simBudgetM"].forEach((s) => $(s).addEventListener("input", renderSandbox));
  $("#simResample").addEventListener("click", () => {
    SIM_SEED += 13;
    SIM_DROPPED.clear();
    renderSandbox();
  });
  $("#simPlayC2").addEventListener("click", playC2Animation);
  $("#simByzantine").addEventListener("change", (e) => {
    SIM_BYZANTINE = e.target.checked;
    renderSandbox();
  });
  $("#simResetDropped").addEventListener("click", () => {
    SIM_DROPPED.clear();
    renderSandbox();
  });
  $$("[data-flow]").forEach((btn) => {
    btn.addEventListener("click", () => {
      SIM_FLOW_CLASS = parseInt(btn.dataset.flow, 10);
      $$("[data-flow]").forEach((b) => b.classList.toggle("is-active", b === btn));
      renderSandbox();
    });
  });

  // Tab 4 listeners
  $$("[data-shap]").forEach((btn) => {
    btn.addEventListener("click", () => {
      CURRENT_SHAP = btn.dataset.shap;
      $$("[data-shap]").forEach((b) => b.classList.toggle("is-active", b === btn));
      renderShapChart();
    });
  });

  // Initial renders
  renderAdvisor();
  renderBenchmarkTable();
  renderSandbox();
  renderRefAuditTable();
  renderForensicsCharts();
}

document.addEventListener("DOMContentLoaded", boot);
