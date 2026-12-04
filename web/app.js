"use strict";

(() => {
  const MANIFEST_URL = "./data/manifest.json";
  const DATA_DIR = "./data";

  // Accessible, theme-aware strategy palettes across all 27 strategies
  const PALETTE_DARK = {
    equal_weight: "#e2e8f0",
    ftl_best_asset: "#f59e0b",
    ftl_simplex_bcrp: "#fbbf24",
    simplex_ftrl_entropic: "#38bdf8",
    simplex_ftrl_euclidean: "#22d3ee",
    exponentiated_gradient: "#60a5fa",
    log_barrier_ftrl: "#f97316",
    composite_lb_ftrl: "#fb7185",
    dynamic_lb_ftrl: "#f472b6",
    soft_bayes: "#93c5fd",
    damped_ons: "#fb923c",
    lb_ons: "#fdba74",
    vb_ftrl: "#818cf8",
    online_erc: "#34d399",
    adahedge_meta: "#e879f9",
    fixed_share_adahedge: "#c084fc",
    ftrl_opg: "#ec4899",
    turnover_reg_ftrl_opg: "#f43f5e",
    ftrl_rda: "#fda4af",
    ftrl_xiao_rda: "#a3e635",
    ftrl_fobos: "#facc15",
    risk_managed_eg: "#10b981",
    risk_managed_ftrl_entropic: "#059669",
    aci_risk_eg: "#2dd4bf",
    aci_cvar_eg: "#14b8a6",
    "epsilon_greedy_0.1": "#f87171",
    tsallis_inf_bandit: "#ef4444",
  };

  const PALETTE_LIGHT = {
    equal_weight: "#1e293b",
    ftl_best_asset: "#b45309",
    ftl_simplex_bcrp: "#d97706",
    simplex_ftrl_entropic: "#0284c7",
    simplex_ftrl_euclidean: "#0891b2",
    exponentiated_gradient: "#2563eb",
    log_barrier_ftrl: "#ea580c",
    composite_lb_ftrl: "#be123c",
    dynamic_lb_ftrl: "#db2777",
    soft_bayes: "#3b82f6",
    damped_ons: "#c2410c",
    lb_ons: "#9a3412",
    vb_ftrl: "#4f46e5",
    online_erc: "#059669",
    adahedge_meta: "#a21caf",
    fixed_share_adahedge: "#7e22ce",
    ftrl_opg: "#9d174d",
    turnover_reg_ftrl_opg: "#e11d48",
    ftrl_rda: "#9f1239",
    ftrl_xiao_rda: "#4d7c0f",
    ftrl_fobos: "#a16207",
    risk_managed_eg: "#047857",
    risk_managed_ftrl_entropic: "#065f46",
    aci_risk_eg: "#0f766e",
    aci_cvar_eg: "#0d9488",
    "epsilon_greedy_0.1": "#dc2626",
    tsallis_inf_bandit: "#991b1b",
  };

  const ALLOC_BANDS_DARK = [
    "#60a5fa",
    "#34d399",
    "#fbbf24",
    "#f472b6",
    "#22d3ee",
    "#fb923c",
    "#94a3b8",
    "#334155",
  ];

  const ALLOC_BANDS_LIGHT = [
    "#2563eb",
    "#059669",
    "#d97706",
    "#db2777",
    "#0891b2",
    "#ea580c",
    "#64748b",
    "#cbd5e1",
  ];

  const state = {
    manifest: null,
    datasetCache: new Map(), // dsId -> ds JSON
    weightsCache: new Map(), // dsId -> weights JSON
    decodedTraceCache: new Map(), // `${dsId}:${bps}:${stratId}` -> Float64Array
    drawdownCache: new Map(), // `${dsId}:${bps}:${stratId}` -> Float64Array
    rollingSharpeCache: new Map(), // `${dsId}:${bps}:${stratId}` -> Float64Array
    dataset: "big",
    bps: "10",
    view: "returns",
    theme: "dark",
    isEmbed: false,
    activePreset: "featured",
    activeRegime: "full",
    visible: new Set(),
    allocStrategy: "aci_risk_eg",
    highlighted: null,
    hoverIndex: null,
    hoverFrontierId: null,
    zoomRange: null, // [startIdx, endIdx]
    dragStartX: null,
    dragCurrentX: null,
    sortKey: "sharpe_ratio",
    sortAsc: false,
    frontierPoints: [],
    plotBox: null,
  };

  const dom = {
    root: document.getElementById("app-root"),
    themeToggle: document.getElementById("theme-toggle"),
    themeToggleLabel: document.getElementById("theme-toggle-label"),
    datasetTabs: document.getElementById("dataset-tabs"),
    bpsControls: document.getElementById("bps-controls"),
    datasetWindow: document.getElementById("dataset-window"),
    datasetTickers: document.getElementById("dataset-tickers"),
    regimePresets: document.getElementById("regime-presets"),
    resetZoomBtn: document.getElementById("reset-zoom-btn"),
    interactionHint: document.getElementById("interaction-hint"),
    kpiBestReturn: document.getElementById("kpi-best-return"),
    kpiBestReturnSub: document.getElementById("kpi-best-return-sub"),
    kpiBestSharpe: document.getElementById("kpi-best-sharpe"),
    kpiBestSharpeSub: document.getElementById("kpi-best-sharpe-sub"),
    kpiRiskDd: document.getElementById("kpi-risk-dd"),
    kpiRiskDdSub: document.getElementById("kpi-risk-dd-sub"),
    kpiMcMedian: document.getElementById("kpi-mc-median"),
    kpiMcMedianSub: document.getElementById("kpi-mc-median-sub"),
    strategyControls: document.getElementById("strategy-controls"),
    strategyChips: document.getElementById("strategy-chips"),
    allocationControls: document.getElementById("allocation-controls"),
    allocationSelect: document.getElementById("allocation-select"),
    allocationMeta: document.getElementById("allocation-meta"),
    allocationLegend: document.getElementById("allocation-legend"),
    chartStage: document.getElementById("chart-stage"),
    canvas: document.getElementById("main-chart"),
    tooltip: document.getElementById("chart-tooltip"),
    loading: document.getElementById("chart-loading"),
    tableStage: document.getElementById("table-stage"),
    metricsTbody: document.getElementById("metrics-tbody"),
  };

  function getColor(strategyId) {
    const palette = state.theme === "light" ? PALETTE_LIGHT : PALETTE_DARK;
    return palette[strategyId] || "#7ab3ff";
  }

  function getAllocBandColor(index, label) {
    const colors =
      state.theme === "light" ? ALLOC_BANDS_LIGHT : ALLOC_BANDS_DARK;
    if (label === "Cash") return colors[7];
    if (label === "Other") return colors[6];
    return colors[index % 6];
  }

  function cssVar(name) {
    return getComputedStyle(document.documentElement)
      .getPropertyValue(name)
      .trim();
  }

  function fmtPct(val, decimals = 1, signed = true) {
    if (val === null || val === undefined || !Number.isFinite(val)) {
      return "n/a";
    }
    const pct = val * 100;
    const sign = signed && pct > 0 ? "+" : "";
    return `${sign}${pct.toFixed(decimals)}%`;
  }

  function fmtNum(val, decimals = 2) {
    if (val === null || val === undefined || !Number.isFinite(val)) {
      return "n/a";
    }
    return val.toFixed(decimals);
  }

  function getCurrentDataset() {
    return state.datasetCache.get(state.dataset) || null;
  }

  function getCurrentSnapshot() {
    const ds = getCurrentDataset();
    if (!ds) return null;
    return ds.by_bps[state.bps] || ds.by_bps[ds.default_bps] || null;
  }

  function getDecodedTrace(dsId, bpsKey, strategyId) {
    const cacheKey = `${dsId}:${bpsKey}:${strategyId}`;
    if (state.decodedTraceCache.has(cacheKey)) {
      return state.decodedTraceCache.get(cacheKey);
    }
    const ds = state.datasetCache.get(dsId);
    if (!ds) return [];
    const snap = ds.by_bps[bpsKey];
    if (!snap) return [];
    const scale = ds.trace_scale || 10000;
    const rawInt = snap.traces_bps[strategyId] || [];
    const out = new Float64Array(rawInt.length);
    for (let i = 0; i < rawInt.length; i += 1) {
      out[i] = rawInt[i] / scale;
    }
    state.decodedTraceCache.set(cacheKey, out);
    return out;
  }

  function getDrawdownSeries(dsId, bpsKey, strategyId) {
    const key = `${dsId}:${bpsKey}:${strategyId}`;
    if (state.drawdownCache.has(key)) {
      return state.drawdownCache.get(key);
    }
    const trace = getDecodedTrace(dsId, bpsKey, strategyId);
    let peak = 1.0;
    const dd = new Float64Array(trace.length);
    for (let i = 0; i < trace.length; i += 1) {
      const wealth = 1.0 + trace[i];
      if (wealth > peak) peak = wealth;
      dd[i] = peak > 0 ? wealth / peak - 1.0 : -1.0;
    }
    state.drawdownCache.set(key, dd);
    return dd;
  }

  function getRollingSharpeSeries(dsId, bpsKey, strategyId, windowSize = 63) {
    const key = `${dsId}:${bpsKey}:${strategyId}:${windowSize}`;
    if (state.rollingSharpeCache.has(key)) {
      return state.rollingSharpeCache.get(key);
    }
    const trace = getDecodedTrace(dsId, bpsKey, strategyId);
    const n = trace.length;
    const daily = new Float64Array(n);
    let prevW = 1.0;
    for (let i = 0; i < n; i += 1) {
      const w = Math.max(1e-9, 1.0 + trace[i]);
      daily[i] = w / prevW - 1.0;
      prevW = w;
    }

    const sharpe = new Float64Array(n);
    const sqrt252 = Math.sqrt(252);
    let sum = 0;
    let sumSq = 0;
    for (let i = 0; i < n; i += 1) {
      const r = daily[i];
      sum += r;
      sumSq += r * r;
      if (i >= windowSize) {
        const old = daily[i - windowSize];
        sum -= old;
        sumSq -= old * old;
      }
      if (i < windowSize - 1) {
        sharpe[i] = Number.NaN;
      } else {
        const mean = sum / windowSize;
        const varNum = Math.max(0, sumSq - windowSize * mean * mean);
        const std = Math.sqrt(varNum / (windowSize - 1));
        sharpe[i] = std > 1e-10 ? (mean / std) * sqrt252 : 0;
      }
    }
    state.rollingSharpeCache.set(key, sharpe);
    return sharpe;
  }

  function applyTheme(nextTheme) {
    const clean = nextTheme === "light" ? "light" : "dark";
    state.theme = clean;
    document.documentElement.setAttribute("data-theme", clean);
    document.documentElement.style.colorScheme = clean;
    if (dom.themeToggleLabel) {
      dom.themeToggleLabel.textContent =
        clean === "dark" ? "Light Mode" : "Dark Mode";
    }
    if (state.manifest) {
      renderChips();
      renderAllocationLegend();
      renderChart();
    }
  }

  function notifyParentHeight() {
    if (!state.isEmbed || window.parent === window) return;
    const height = Math.ceil(
      document.documentElement.getBoundingClientRect().height,
    );
    if (height > 0) {
      window.parent.postMessage(
        { type: "portfolio-risk-resize", height },
        "*",
      );
    }
  }

  function renderManifestControls() {
    if (!state.manifest) return;
    dom.datasetTabs.innerHTML = "";
    state.manifest.dataset_order.forEach((dsId) => {
      const meta = state.manifest.datasets[dsId];
      const btn = document.createElement("button");
      btn.type = "button";
      btn.role = "tab";
      btn.className = "seg-btn";
      btn.dataset.dataset = dsId;
      btn.setAttribute("aria-selected", String(dsId === state.dataset));
      btn.textContent = meta.short_label;
      btn.addEventListener("click", () => setDataset(dsId));
      dom.datasetTabs.appendChild(btn);
    });

    dom.bpsControls.innerHTML = "";
    state.manifest.bps_presets.forEach((bpsKey) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.role = "radio";
      btn.className = "seg-btn";
      btn.dataset.bps = bpsKey;
      btn.setAttribute("aria-checked", String(bpsKey === state.bps));
      btn.textContent = `${bpsKey} bps`;
      btn.addEventListener("click", () => setBps(bpsKey));
      dom.bpsControls.appendChild(btn);
    });

    // Populate single-strategy selector for Allocation view
    dom.allocationSelect.innerHTML = "";
    state.manifest.strategies.forEach((s) => {
      const opt = document.createElement("option");
      opt.value = s.id;
      opt.textContent = `${s.label} (${s.family})`;
      if (s.id === state.allocStrategy) opt.selected = true;
      dom.allocationSelect.appendChild(opt);
    });
  }

  function renderRegimePresets() {
    const ds = getCurrentDataset();
    dom.regimePresets.innerHTML = "";
    const isTimeView =
      state.view === "returns" ||
      state.view === "drawdown" ||
      state.view === "rolling_sharpe";
    if (!ds || !isTimeView || !Array.isArray(ds.regime_presets)) {
      dom.regimePresets.classList.add("hidden");
      return;
    }
    dom.regimePresets.classList.remove("hidden");

    ds.regime_presets.forEach((preset) => {
      if (
        (preset.start && ds.end_date && preset.start > ds.end_date) ||
        (preset.end && ds.start_date && preset.end < ds.start_date)
      ) {
        return;
      }
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `regime-btn${
        state.activeRegime === preset.id ? " is-active" : ""
      }`;
      btn.textContent = preset.label;
      btn.addEventListener("click", () => applyRegimePreset(preset));
      dom.regimePresets.appendChild(btn);
    });
  }

  function applyRegimePreset(preset) {
    const ds = getCurrentDataset();
    if (!ds) return;
    state.activeRegime = preset.id;
    if (!preset.start && !preset.end) {
      state.zoomRange = null;
      dom.resetZoomBtn.classList.add("hidden");
    } else {
      const dates = ds.dates;
      let sIdx = 0;
      let eIdx = dates.length - 1;
      if (preset.start) {
        const found = dates.findIndex((d) => d >= preset.start);
        if (found >= 0) sIdx = found;
      }
      if (preset.end) {
        for (let i = dates.length - 1; i >= 0; i -= 1) {
          if (dates[i] <= preset.end) {
            eIdx = i;
            break;
          }
        }
      }
      if (eIdx - sIdx >= 10) {
        state.zoomRange = [sIdx, eIdx];
        dom.resetZoomBtn.classList.remove("hidden");
      } else {
        state.zoomRange = null;
        dom.resetZoomBtn.classList.add("hidden");
      }
    }
    renderRegimePresets();
    renderChart();
  }

  function updateDatasetMetaAndKpis() {
    const ds = getCurrentDataset();
    const snap = getCurrentSnapshot();
    if (!ds || !snap) return;

    const rfSuffix = ds.has_risk_free ? " · FRED 3M T-Bill RF" : "";
    dom.datasetWindow.textContent = `${ds.start_date} → ${ds.end_date} · ${ds.n_periods}d · ${snap.cost_bps} bps${rfSuffix}`;
    const tickerPreview =
      ds.tickers.length <= 6
        ? ds.tickers.join(", ")
        : `${ds.tickers.slice(0, 6).join(", ")} +${ds.tickers.length - 6} more`;
    dom.datasetTickers.textContent = tickerPreview;
    dom.datasetTickers.title = ds.tickers.join(", ");

    const bestRet = [...snap.strategies].sort(
      (a, b) => b.cumulative_return - a.cumulative_return,
    )[0];
    const bestSharpe = [...snap.strategies].sort(
      (a, b) => b.sharpe_ratio - a.sharpe_ratio,
    )[0];
    const ew = snap.strategies.find((s) => s.id === "equal_weight");
    const aci = snap.strategies.find((s) => s.id === "aci_risk_eg");
    const rm = snap.strategies.find((s) => s.id === "risk_managed_eg");

    dom.kpiBestReturn.textContent = fmtPct(bestRet.cumulative_return, 1, true);
    dom.kpiBestReturn.className = `kpi-value ${
      bestRet.cumulative_return >= 0 ? "is-positive" : "is-negative"
    }`;
    dom.kpiBestReturnSub.textContent = bestRet.label;

    dom.kpiBestSharpe.textContent = fmtNum(bestSharpe.sharpe_ratio, 2);
    dom.kpiBestSharpe.className = `kpi-value ${
      bestSharpe.sharpe_ratio >= 0 ? "is-positive" : "is-negative"
    }`;
    dom.kpiBestSharpeSub.textContent = `${bestSharpe.short_label} · DSR ${fmtNum(
      bestSharpe.deflated_sharpe_ratio,
      2,
    )} (EW ${fmtNum(ew ? ew.sharpe_ratio : 0, 2)})`;

    const riskLead = aci || rm;
    if (riskLead && ew) {
      dom.kpiRiskDd.textContent = `-${(riskLead.max_drawdown * 100).toFixed(1)}%`;
      dom.kpiRiskDd.className = "kpi-value is-positive";
      dom.kpiRiskDdSub.textContent = `${riskLead.short_label} vs EW -${(
        ew.max_drawdown * 100
      ).toFixed(1)}%`;
    }

    dom.kpiMcMedian.textContent = fmtPct(snap.mc_median_return, 1, true);
    dom.kpiMcMedian.className = `kpi-value ${
      snap.mc_median_return >= 0 ? "is-positive" : "is-negative"
    }`;
    const neffText =
      snap.effective_trials !== null && snap.effective_trials !== undefined
        ? ` · N_eff=${fmtNum(snap.effective_trials, 2)}`
        : "";
    dom.kpiMcMedianSub.textContent = `${ds.mc_trials} trials · ${snap.cost_bps} bps${neffText}`;
  }

  function renderChips() {
    const snap = getCurrentSnapshot();
    if (!snap) return;
    dom.strategyChips.innerHTML = "";

    document.querySelectorAll(".preset-btn").forEach((btn) => {
      btn.classList.toggle(
        "is-active",
        btn.getAttribute("data-preset") === state.activePreset,
      );
    });

    snap.strategies.forEach((s) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "strategy-chip";
      const isOn = state.visible.has(s.id);
      btn.setAttribute("aria-pressed", String(isOn));
      btn.dataset.strategy = s.id;

      const swatch = document.createElement("span");
      swatch.className = `chip-swatch${s.dashed ? " is-dashed" : ""}`;
      swatch.style.backgroundColor = getColor(s.id);

      const label = document.createElement("span");
      label.textContent = s.short_label;

      btn.appendChild(swatch);
      btn.appendChild(label);

      btn.addEventListener("click", () => {
        if (state.visible.has(s.id)) {
          if (state.visible.size > 1) state.visible.delete(s.id);
        } else {
          state.visible.add(s.id);
        }
        state.activePreset = null;
        renderChips();
        renderChart();
      });

      btn.addEventListener("mouseenter", () => {
        state.highlighted = s.id;
        renderChart();
      });

      btn.addEventListener("mouseleave", () => {
        state.highlighted = null;
        renderChart();
      });

      dom.strategyChips.appendChild(btn);
    });
  }

  function renderAllocationLegend() {
    const wData = state.weightsCache.get(state.dataset);
    dom.allocationLegend.innerHTML = "";
    if (!wData || !wData.strategies[state.allocStrategy]) return;
    const obj = wData.strategies[state.allocStrategy];
    obj.labels.forEach((lbl, idx) => {
      const item = document.createElement("span");
      item.className = "alloc-legend-item";
      const sw = document.createElement("span");
      sw.className = "chip-swatch";
      sw.style.backgroundColor = getAllocBandColor(idx, lbl);
      const txt = document.createElement("span");
      txt.textContent = lbl;
      item.appendChild(sw);
      item.appendChild(txt);
      dom.allocationLegend.appendChild(item);
    });
  }

  function renderTable() {
    const snap = getCurrentSnapshot();
    if (!snap) return;

    const sorted = [...snap.strategies].sort((a, b) => {
      const av = a[state.sortKey];
      const bv = b[state.sortKey];
      if (typeof av === "string" && typeof bv === "string") {
        return state.sortAsc ? av.localeCompare(bv) : bv.localeCompare(av);
      }
      const na = av === null || av === undefined ? -Infinity : Number(av);
      const nb = bv === null || bv === undefined ? -Infinity : Number(bv);
      return state.sortAsc ? na - nb : nb - na;
    });

    document.querySelectorAll(".metrics-table thead th").forEach((th) => {
      const key = th.getAttribute("data-sort");
      th.classList.toggle("is-sorted", key === state.sortKey);
    });

    dom.metricsTbody.innerHTML = "";
    sorted.forEach((s) => {
      const tr = document.createElement("tr");
      const retClass = s.cumulative_return >= 0 ? "val-pos" : "val-neg";
      const sharpeClass = s.sharpe_ratio >= 0 ? "val-pos" : "val-neg";
      const dragPp = -(s.total_cost_drag * 100);
      const excessSign =
        s.excess_return_vs_ew !== null && s.excess_return_vs_ew < 0
          ? " (-)"
          : s.excess_return_vs_ew !== null && s.excess_return_vs_ew > 0
            ? " (+)"
            : "";

      tr.innerHTML = `
        <td>
          <span class="table-strat-cell">
            <span class="chip-swatch${s.dashed ? " is-dashed" : ""}" style="background:${getColor(
              s.id,
            )}"></span>
            <span>${s.label}</span>
          </span>
        </td>
        <td>${s.family}</td>
        <td class="num ${retClass}">${fmtPct(s.cumulative_return, 2, true)}</td>
        <td class="num">${fmtPct(s.cagr, 2, true)}</td>
        <td class="num">${fmtPct(s.annualized_volatility, 2, false)}</td>
        <td class="num ${sharpeClass}">${fmtNum(s.sharpe_ratio, 2)}</td>
        <td class="num">${fmtNum(s.deflated_sharpe_ratio, 2)}</td>
        <td class="num val-neg">-${(s.max_drawdown * 100).toFixed(2)}%</td>
        <td class="num">${(s.mean_daily_turnover * 100).toFixed(2)}%</td>
        <td class="num">${dragPp.toFixed(2)}pp</td>
        <td class="num" title="Sign indicates excess return vs Equal-Weight">${fmtNum(
          s.newey_west_p_value_vs_ew,
          3,
        )}${s.id !== "equal_weight" && s.newey_west_p_value_vs_ew !== null && s.newey_west_p_value_vs_ew < 0.05 ? excessSign : ""}</td>
        <td class="num">${fmtNum(s.bh_q_value_vs_ew, 3)}</td>
        <td class="num">${fmtNum(s.mc_random_p_value, 3)}</td>
      `;
      dom.metricsTbody.appendChild(tr);
    });
  }

  function niceTicks(minVal, maxVal, targetCount = 5) {
    if (!Number.isFinite(minVal) || !Number.isFinite(maxVal)) return [0, 1];
    if (Math.abs(maxVal - minVal) < 1e-9) return [minVal - 1, minVal, minVal + 1];
    const rawStep = (maxVal - minVal) / Math.max(2, targetCount);
    const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
    const norm = rawStep / mag;
    let niceNorm = 1;
    if (norm <= 1.2) niceNorm = 1;
    else if (norm <= 2.5) niceNorm = 2;
    else if (norm <= 5.5) niceNorm = 5;
    else niceNorm = 10;
    const step = niceNorm * mag;
    const start = Math.floor(minVal / step) * step;
    const end = Math.ceil(maxVal / step) * step;
    const ticks = [];
    for (let v = start; v <= end + step * 0.25; v += step) {
      ticks.push(Number(v.toFixed(8)));
    }
    return ticks;
  }

  function setupCanvas() {
    const rect = dom.chartStage.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.max(300, Math.floor(rect.width));
    const height = Math.max(240, Math.floor(rect.height));
    dom.canvas.width = Math.floor(width * dpr);
    dom.canvas.height = Math.floor(height * dpr);
    const ctx = dom.canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, width, height };
  }

  function getSeriesForView(dsId, bpsKey, stratId) {
    if (state.view === "drawdown") {
      return getDrawdownSeries(dsId, bpsKey, stratId);
    }
    if (state.view === "rolling_sharpe") {
      return getRollingSharpeSeries(dsId, bpsKey, stratId, 63);
    }
    return getDecodedTrace(dsId, bpsKey, stratId);
  }

  function renderTimeSeries(ctx, width, height, ds, snap) {
    const isDrawdown = state.view === "drawdown";
    const isRolling = state.view === "rolling_sharpe";
    const scaleMult = isRolling ? 1 : 100;
    const dates = ds.dates;
    const n = dates.length;
    const [startIdx, endIdx] = state.zoomRange
      ? [Math.max(0, state.zoomRange[0]), Math.min(n - 1, state.zoomRange[1])]
      : [0, n - 1];
    const span = Math.max(1, endIdx - startIdx);

    const pad = { top: 20, right: 24, bottom: 34, left: 60 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;
    state.plotBox = { pad, plotW, plotH, startIdx, endIdx };

    const visibleStrats = snap.strategies.filter((s) => state.visible.has(s.id));
    let yMin = Infinity;
    let yMax = -Infinity;

    visibleStrats.forEach((s) => {
      const series = getSeriesForView(ds.id, state.bps, s.id);
      for (let i = startIdx; i <= endIdx; i += 1) {
        const raw = series[i];
        if (!Number.isFinite(raw)) continue;
        const v = raw * scaleMult;
        if (v < yMin) yMin = v;
        if (v > yMax) yMax = v;
      }
    });

    if (!Number.isFinite(yMin) || !Number.isFinite(yMax)) {
      yMin = -1;
      yMax = 1;
    }

    if (isDrawdown) {
      yMax = 2;
      yMin = Math.min(yMin - 4, -20);
    } else if (isRolling) {
      yMin = Math.min(yMin - 0.4, -1.5);
      yMax = Math.max(yMax + 0.4, 2.0);
    } else {
      const mcPct = snap.mc_median_return * 100;
      yMin = Math.min(yMin, 0, mcPct);
      yMax = Math.max(yMax, 0, mcPct);
      const margin = Math.max(6, (yMax - yMin) * 0.09);
      yMin -= margin;
      yMax += margin;
    }

    const ticks = niceTicks(yMin, yMax, 5);
    const domainMin = Math.min(yMin, ticks[0]);
    const domainMax = Math.max(yMax, ticks[ticks.length - 1]);

    const xOf = (idx) => pad.left + ((idx - startIdx) / span) * plotW;
    const yOf = (val) =>
      pad.top + ((domainMax - val) / (domainMax - domainMin)) * plotH;

    const gridColor =
      state.theme === "light"
        ? "rgba(16, 22, 34, 0.08)"
        : "rgba(255, 255, 255, 0.07)";
    const axisText = cssVar("--text-muted");
    const zeroColor =
      state.theme === "light"
        ? "rgba(16, 22, 34, 0.28)"
        : "rgba(255, 255, 255, 0.25)";

    ctx.font = `11px ${cssVar("--font-mono")}`;
    ctx.textBaseline = "middle";

    ticks.forEach((t) => {
      const y = yOf(t);
      if (y < pad.top - 4 || y > pad.top + plotH + 4) return;
      ctx.strokeStyle = Math.abs(t) < 1e-6 ? zeroColor : gridColor;
      ctx.lineWidth = Math.abs(t) < 1e-6 ? 1.15 : 1;
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(pad.left + plotW, y);
      ctx.stroke();

      ctx.fillStyle = axisText;
      ctx.textAlign = "right";
      const label = isRolling
        ? `${t > 0 ? "+" : ""}${t.toFixed(1)}`
        : `${t > 0 ? "+" : ""}${Math.round(t)}%`;
      ctx.fillText(label, pad.left - 8, y);
    });

    const xTickCount = Math.min(6, Math.max(3, Math.floor(plotW / 120)));
    ctx.textBaseline = "top";
    for (let k = 0; k <= xTickCount; k += 1) {
      const idx = Math.round(startIdx + (span * k) / xTickCount);
      const x = xOf(idx);
      ctx.strokeStyle = gridColor;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x, pad.top);
      ctx.lineTo(x, pad.top + plotH);
      ctx.stroke();

      ctx.fillStyle = axisText;
      ctx.textAlign = k === 0 ? "left" : k === xTickCount ? "right" : "center";
      ctx.fillText(dates[idx].slice(0, 7), x, pad.top + plotH + 9);
    }

    // Reference line on Returns (MC Median) or Drawdown (-15% trigger)
    if (!isRolling) {
      const refVal = isDrawdown ? -15 : snap.mc_median_return * 100;
      const refY = yOf(refVal);
      if (refY >= pad.top && refY <= pad.top + plotH) {
        ctx.save();
        ctx.strokeStyle = isDrawdown ? getColor("risk_managed_eg") : axisText;
        ctx.globalAlpha = 0.72;
        ctx.lineWidth = 1.2;
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.moveTo(pad.left, refY);
        ctx.lineTo(pad.left + plotW, refY);
        ctx.stroke();
        ctx.setLineDash([]);

        const refLabel = isDrawdown
          ? "Drawdown Brake (-15%)"
          : `MC Random Median (${fmtPct(snap.mc_median_return, 1, true)})`;
        ctx.font = `600 10.5px ${cssVar("--font-mono")}`;
        ctx.fillStyle = isDrawdown ? getColor("risk_managed_eg") : axisText;
        ctx.textAlign = "right";
        ctx.textBaseline = "bottom";
        ctx.fillText(refLabel, pad.left + plotW - 6, refY - 4);
        ctx.restore();
      }
    }

    // Shaded protection area for ACI Conformal EG in Drawdown mode
    if (isDrawdown && state.visible.has("aci_risk_eg")) {
      const ddAci = getDrawdownSeries(ds.id, state.bps, "aci_risk_eg");
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(xOf(startIdx), yOf(0));
      for (let i = startIdx; i <= endIdx; i += 1) {
        ctx.lineTo(xOf(i), yOf(ddAci[i] * 100));
      }
      ctx.lineTo(xOf(endIdx), yOf(0));
      ctx.closePath();
      ctx.fillStyle = getColor("aci_risk_eg");
      ctx.globalAlpha = state.theme === "light" ? 0.13 : 0.14;
      ctx.fill();
      ctx.restore();
    }

    // Clip and draw lines
    ctx.save();
    ctx.beginPath();
    ctx.rect(pad.left, pad.top, plotW, plotH);
    ctx.clip();

    visibleStrats.forEach((s) => {
      const series = getSeriesForView(ds.id, state.bps, s.id);
      const isHighlighted = state.highlighted === s.id;
      const isDimmed = state.highlighted !== null && !isHighlighted;

      ctx.save();
      ctx.strokeStyle = getColor(s.id);
      ctx.lineWidth = isHighlighted
        ? 2.9
        : s.id === "aci_risk_eg" || s.id === "equal_weight" || s.id === "log_barrier_ftrl"
          ? 2.1
          : 1.7;
      ctx.globalAlpha = isDimmed ? 0.18 : 0.96;
      if (s.dashed) ctx.setLineDash([6, 4]);
      ctx.lineJoin = "round";
      ctx.lineCap = "round";
      ctx.beginPath();
      let started = false;
      for (let i = startIdx; i <= endIdx; i += 1) {
        const raw = series[i];
        if (!Number.isFinite(raw)) continue;
        const px = xOf(i);
        const py = yOf(raw * scaleMult);
        if (!started) {
          ctx.moveTo(px, py);
          started = true;
        } else {
          ctx.lineTo(px, py);
        }
      }
      ctx.stroke();
      ctx.restore();
    });

    if (state.dragStartX !== null && state.dragCurrentX !== null) {
      const bx = Math.min(state.dragStartX, state.dragCurrentX);
      const bw = Math.abs(state.dragCurrentX - state.dragStartX);
      ctx.fillStyle = cssVar("--accent-soft");
      ctx.fillRect(bx, pad.top, bw, plotH);
      ctx.strokeStyle = cssVar("--accent");
      ctx.lineWidth = 1;
      ctx.strokeRect(bx, pad.top, bw, plotH);
    }
    ctx.restore();

    // Hover crosshair
    if (
      state.hoverIndex !== null &&
      state.hoverIndex >= startIdx &&
      state.hoverIndex <= endIdx
    ) {
      const hx = xOf(state.hoverIndex);
      ctx.save();
      ctx.strokeStyle = cssVar("--border-strong");
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(hx, pad.top);
      ctx.lineTo(hx, pad.top + plotH);
      ctx.stroke();
      ctx.setLineDash([]);

      visibleStrats.forEach((s) => {
        const series = getSeriesForView(ds.id, state.bps, s.id);
        const raw = series[state.hoverIndex];
        if (!Number.isFinite(raw)) return;
        const py = yOf(raw * scaleMult);
        ctx.beginPath();
        ctx.arc(hx, py, 3.5, 0, Math.PI * 2);
        ctx.fillStyle = getColor(s.id);
        ctx.fill();
        ctx.strokeStyle = cssVar("--bg-canvas");
        ctx.lineWidth = 1.3;
        ctx.stroke();
      });
      ctx.restore();
    }
  }

  function renderAllocationStacked(ctx, width, height) {
    const wData = state.weightsCache.get(state.dataset);
    if (!wData || !wData.strategies[state.allocStrategy]) return;

    const obj = wData.strategies[state.allocStrategy];
    const dates = wData.dates;
    const n = dates.length;
    const labels = obj.labels;
    const series = obj.series;
    const nBands = labels.length;

    const pad = { top: 20, right: 24, bottom: 34, left: 54 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;
    state.plotBox = { pad, plotW, plotH, startIdx: 0, endIdx: n - 1 };

    const xOf = (idx) => pad.left + (idx / Math.max(1, n - 1)) * plotW;
    const yOf = (permille) => pad.top + ((1000 - permille) / 1000) * plotH;

    // Stacked cumulative upper/lower bounds
    const cum = new Array(nBands + 1);
    cum[0] = new Float64Array(n);
    for (let b = 0; b < nBands; b += 1) {
      cum[b + 1] = new Float64Array(n);
      for (let t = 0; t < n; t += 1) {
        cum[b + 1][t] = Math.min(1000, cum[b][t] + series[b][t]);
      }
    }

    ctx.save();
    ctx.beginPath();
    ctx.rect(pad.left, pad.top, plotW, plotH);
    ctx.clip();

    for (let b = 0; b < nBands; b += 1) {
      ctx.beginPath();
      for (let t = 0; t < n; t += 1) {
        const px = xOf(t);
        const py = yOf(cum[b + 1][t]);
        if (t === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      for (let t = n - 1; t >= 0; t -= 1) {
        ctx.lineTo(xOf(t), yOf(cum[b][t]));
      }
      ctx.closePath();
      ctx.fillStyle = getAllocBandColor(b, labels[b]);
      ctx.globalAlpha = labels[b] === "Cash" ? 0.55 : 0.86;
      ctx.fill();
    }
    ctx.restore();

    // Gridlines & Y ticks (0%..100%)
    const gridColor =
      state.theme === "light"
        ? "rgba(16, 22, 34, 0.14)"
        : "rgba(255, 255, 255, 0.14)";
    const axisText = cssVar("--text-muted");
    ctx.font = `11px ${cssVar("--font-mono")}`;
    ctx.textBaseline = "middle";

    [0, 25, 50, 75, 100].forEach((pct) => {
      const y = yOf(pct * 10);
      ctx.strokeStyle = gridColor;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(pad.left + plotW, y);
      ctx.stroke();

      ctx.fillStyle = axisText;
      ctx.textAlign = "right";
      ctx.fillText(`${pct}%`, pad.left - 8, y);
    });

    // X ticks
    const xTickCount = Math.min(6, Math.max(3, Math.floor(plotW / 120)));
    ctx.textBaseline = "top";
    for (let k = 0; k <= xTickCount; k += 1) {
      const idx = Math.round(((n - 1) * k) / xTickCount);
      const x = xOf(idx);
      ctx.fillStyle = axisText;
      ctx.textAlign = k === 0 ? "left" : k === xTickCount ? "right" : "center";
      ctx.fillText(dates[idx].slice(0, 7), x, pad.top + plotH + 9);
    }

    if (
      state.hoverIndex !== null &&
      state.hoverIndex >= 0 &&
      state.hoverIndex < n
    ) {
      const hx = xOf(state.hoverIndex);
      ctx.save();
      ctx.strokeStyle = cssVar("--text-primary");
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      ctx.moveTo(hx, pad.top);
      ctx.lineTo(hx, pad.top + plotH);
      ctx.stroke();
      ctx.restore();
    }
  }

  function renderFrontier(ctx, width, height, snap) {
    const pad = { top: 24, right: 28, bottom: 42, left: 62 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    const strats = snap.strategies.filter((s) => state.visible.has(s.id));
    const allVols = strats.map((s) => s.annualized_volatility * 100);
    const allCagrs = strats.map((s) => s.cagr * 100);
    const xMin = Math.max(0, Math.min(...allVols) - 3.5);
    const xMax = Math.max(...allVols) + 4.5;
    const yMin = Math.min(...allCagrs) - 4.5;
    const yMax = Math.max(...allCagrs) + 5.5;

    const xTicks = niceTicks(xMin, xMax, 5);
    const yTicks = niceTicks(yMin, yMax, 5);
    const dXMin = Math.min(xMin, xTicks[0]);
    const dXMax = Math.max(xMax, xTicks[xTicks.length - 1]);
    const dYMin = Math.min(yMin, yTicks[0]);
    const dYMax = Math.max(yMax, yTicks[yTicks.length - 1]);

    const xOf = (vol) => pad.left + ((vol - dXMin) / (dXMax - dXMin)) * plotW;
    const yOf = (cagr) =>
      pad.top + ((dYMax - cagr) / (dYMax - dYMin)) * plotH;

    const gridColor =
      state.theme === "light"
        ? "rgba(16, 22, 34, 0.08)"
        : "rgba(255, 255, 255, 0.07)";
    const axisText = cssVar("--text-muted");

    ctx.font = `11px ${cssVar("--font-mono")}`;
    yTicks.forEach((t) => {
      const y = yOf(t);
      if (y < pad.top - 2 || y > pad.top + plotH + 2) return;
      ctx.strokeStyle =
        Math.abs(t) < 1e-6 ? cssVar("--border-strong") : gridColor;
      ctx.lineWidth = Math.abs(t) < 1e-6 ? 1.15 : 1;
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(pad.left + plotW, y);
      ctx.stroke();

      ctx.fillStyle = axisText;
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(`${t > 0 ? "+" : ""}${Math.round(t)}%`, pad.left - 8, y);
    });

    xTicks.forEach((t) => {
      const x = xOf(t);
      if (x < pad.left - 2 || x > pad.left + plotW + 2) return;
      ctx.strokeStyle = gridColor;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x, pad.top);
      ctx.lineTo(x, pad.top + plotH);
      ctx.stroke();

      ctx.fillStyle = axisText;
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillText(`${Math.round(t)}%`, x, pad.top + plotH + 8);
    });

    ctx.fillStyle = axisText;
    ctx.font = `500 10.5px ${cssVar("--font-sans")}`;
    ctx.textAlign = "center";
    ctx.fillText("Annualized Volatility (%)", pad.left + plotW / 2, height - 12);

    ctx.save();
    ctx.translate(14, pad.top + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText("CAGR (%)", 0, 0);
    ctx.restore();

    ctx.save();
    ctx.beginPath();
    ctx.rect(pad.left, pad.top, plotW, plotH);
    ctx.clip();

    [0.5, 1.0, 1.5].forEach((sr) => {
      ctx.strokeStyle = gridColor;
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(xOf(dXMin), yOf(sr * dXMin));
      ctx.lineTo(xOf(dXMax), yOf(sr * dXMax));
      ctx.stroke();
      ctx.setLineDash([]);

      const lx = dXMin + (dXMax - dXMin) * 0.56;
      const ly = sr * lx;
      if (ly > dYMin + 1 && ly < dYMax - 1.5) {
        ctx.fillStyle = axisText;
        ctx.font = `10px ${cssVar("--font-mono")}`;
        ctx.textAlign = "left";
        ctx.textBaseline = "bottom";
        ctx.fillText(`SR=${sr.toFixed(1)}`, xOf(lx), yOf(ly) - 3);
      }
    });
    ctx.restore();

    state.frontierPoints = [];
    strats.forEach((s) => {
      const px = xOf(s.annualized_volatility * 100);
      const py = yOf(s.cagr * 100);
      const radius = 5.5 + Math.sqrt(s.max_drawdown * 100) * 1.05;
      const isHovered =
        state.hoverFrontierId === s.id || state.highlighted === s.id;
      const isDimmed =
        (state.highlighted !== null && state.highlighted !== s.id) ||
        (state.hoverFrontierId !== null && state.hoverFrontierId !== s.id);

      state.frontierPoints.push({ s, px, py, radius, isHovered, isDimmed });

      ctx.save();
      ctx.globalAlpha = isDimmed ? 0.28 : 0.94;
      ctx.fillStyle = getColor(s.id);
      ctx.strokeStyle = isHovered
        ? cssVar("--text-primary")
        : cssVar("--bg-canvas");
      ctx.lineWidth = isHovered ? 2.4 : 1.5;

      ctx.beginPath();
      if (s.id === "equal_weight") {
        ctx.moveTo(px, py - radius - 1.5);
        ctx.lineTo(px + radius + 1.5, py);
        ctx.lineTo(px, py + radius + 1.5);
        ctx.lineTo(px - radius - 1.5, py);
        ctx.closePath();
      } else {
        ctx.arc(px, py, isHovered ? radius + 1.8 : radius, 0, Math.PI * 2);
      }
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    });

    // Collision-free labels
    const placedBoxes = [];
    const overlaps = (a, b) =>
      !(
        a.x + a.w + 4 < b.x ||
        b.x + b.w + 4 < a.x ||
        a.y + a.h + 2 < b.y ||
        b.y + b.h + 2 < a.y
      );
    const ordered = [...state.frontierPoints].sort(
      (a, b) => Number(b.isHovered) - Number(a.isHovered),
    );

    ordered.forEach(({ s, px, py, radius, isHovered, isDimmed }) => {
      if (!isHovered && !s.featured && strats.length > 9) return;
      ctx.save();
      ctx.font = `${isHovered ? "600" : "500"} 10.5px ${cssVar("--font-sans")}`;
      const textW = ctx.measureText(s.short_label).width;
      const textH = 13;
      const gap = radius + 6;
      const candidates = [
        { x: px + gap, y: py - textH / 2 },
        { x: px - gap - textW, y: py - textH / 2 },
        { x: px - textW / 2, y: py - gap - textH },
        { x: px - textW / 2, y: py + gap },
        { x: px + gap, y: py - gap - textH * 0.7 },
        { x: px - gap - textW, y: py + gap * 0.6 },
      ];
      let chosen = null;
      for (const cand of candidates) {
        const box = { x: cand.x, y: cand.y, w: textW, h: textH };
        const inBounds =
          box.x >= pad.left + 2 &&
          box.x + box.w <= pad.left + plotW - 2 &&
          box.y >= pad.top + 2 &&
          box.y + box.h <= pad.top + plotH - 2;
        if (!inBounds) continue;
        if (isHovered || !placedBoxes.some((b) => overlaps(box, b))) {
          chosen = box;
          break;
        }
      }
      if (chosen) {
        placedBoxes.push(chosen);
        ctx.globalAlpha = isDimmed ? 0.25 : 0.96;
        ctx.fillStyle = cssVar("--text-primary");
        ctx.textAlign = "left";
        ctx.textBaseline = "top";
        ctx.fillText(s.short_label, chosen.x, chosen.y);
      }
      ctx.restore();
    });
  }

  function renderChart() {
    const ds = getCurrentDataset();
    const snap = getCurrentSnapshot();
    if (!ds || !snap || state.view === "table") return;
    const { ctx, width, height } = setupCanvas();
    ctx.clearRect(0, 0, width, height);

    if (state.view === "frontier") {
      renderFrontier(ctx, width, height, snap);
    } else if (state.view === "weights") {
      renderAllocationStacked(ctx, width, height);
    } else {
      renderTimeSeries(ctx, width, height, ds, snap);
    }
  }

  function updateTimeSeriesTooltip(clientX, clientY) {
    const ds = getCurrentDataset();
    const snap = getCurrentSnapshot();
    if (!ds || !snap || !state.plotBox || state.hoverIndex === null) {
      dom.tooltip.classList.add("hidden");
      return;
    }

    const isDrawdown = state.view === "drawdown";
    const isRolling = state.view === "rolling_sharpe";
    const date = ds.dates[state.hoverIndex];

    const allRows = snap.strategies
      .filter((s) => state.visible.has(s.id))
      .map((s) => ({
        s,
        val: getSeriesForView(ds.id, state.bps, s.id)[state.hoverIndex],
      }))
      .filter((r) => Number.isFinite(r.val))
      .sort((a, b) => b.val - a.val);

    // Embed-safe cap: show at most 8 rows (prioritize highlighted, top 6, and Equal-Weight)
    const maxRows = 8;
    let displayRows = allRows;
    let hiddenCount = 0;
    if (allRows.length > maxRows) {
      const picked = new Set();
      const kept = [];
      const addRow = (row) => {
        if (row && !picked.has(row.s.id) && kept.length < maxRows) {
          picked.add(row.s.id);
          kept.push(row);
        }
      };
      if (state.highlighted) {
        addRow(allRows.find((r) => r.s.id === state.highlighted));
      }
      allRows.slice(0, maxRows - 1).forEach(addRow);
      addRow(allRows.find((r) => r.s.id === "equal_weight"));
      allRows.forEach(addRow);
      kept.sort((a, b) => b.val - a.val);
      displayRows = kept;
      hiddenCount = allRows.length - kept.length;
    }

    const htmlRows = displayRows
      .map(({ s, val }) => {
        const formatted = isRolling
          ? fmtNum(val, 2)
          : isDrawdown
            ? `${(val * 100).toFixed(1)}%`
            : fmtPct(val, 1, true);
        return `
          <div class="tooltip-row">
            <span class="tooltip-name">
              <span class="chip-swatch${s.dashed ? " is-dashed" : ""}" style="background:${getColor(
                s.id,
              )}"></span>
              <span>${s.short_label}</span>
            </span>
            <span class="tooltip-val">${formatted}</span>
          </div>
        `;
      })
      .join("");

    const extraNote =
      hiddenCount > 0
        ? `<div class="tooltip-row"><span class="tooltip-sub">+${hiddenCount} more visible</span></div>`
        : "";
    const modeLabel = isRolling
      ? "Rolling 63d Sharpe"
      : isDrawdown
        ? "Underwater Drawdown"
        : `Cum Net (${snap.cost_bps} bps)`;

    dom.tooltip.innerHTML = `
      <div class="tooltip-header">
        <span>${date}</span>
        <span class="tooltip-sub">${modeLabel}</span>
      </div>
      <div class="tooltip-list">${htmlRows}${extraNote}</div>
    `;
    dom.tooltip.classList.remove("hidden");
    positionTooltip(clientX, clientY);
  }

  function updateAllocationTooltip(clientX, clientY) {
    const wData = state.weightsCache.get(state.dataset);
    if (
      !wData ||
      !wData.strategies[state.allocStrategy] ||
      state.hoverIndex === null
    ) {
      dom.tooltip.classList.add("hidden");
      return;
    }
    const obj = wData.strategies[state.allocStrategy];
    const date = wData.dates[state.hoverIndex];
    const rows = obj.labels
      .map((lbl, b) => ({ lbl, b, permille: obj.series[b][state.hoverIndex] }))
      .filter((r) => r.permille > 0)
      .sort((a, b) => b.permille - a.permille);

    const htmlRows = rows
      .map(
        ({ lbl, b, permille }) => `
        <div class="tooltip-row">
          <span class="tooltip-name">
            <span class="chip-swatch" style="background:${getAllocBandColor(
              b,
              lbl,
            )}"></span>
            <span>${lbl}</span>
          </span>
          <span class="tooltip-val">${(permille / 10).toFixed(1)}%</span>
        </div>
      `,
      )
      .join("");

    dom.tooltip.innerHTML = `
      <div class="tooltip-header">
        <span>${date}</span>
        <span class="tooltip-sub">Portfolio Weights</span>
      </div>
      <div class="tooltip-list">${htmlRows}</div>
    `;
    dom.tooltip.classList.remove("hidden");
    positionTooltip(clientX, clientY);
  }

  function updateFrontierTooltip(point, clientX, clientY) {
    if (!point) {
      dom.tooltip.classList.add("hidden");
      return;
    }
    const { s } = point;
    dom.tooltip.innerHTML = `
      <div class="tooltip-header">
        <span>${s.label}</span>
        <span class="tooltip-sub">${s.family}</span>
      </div>
      <div class="tooltip-list">
        <div class="tooltip-row"><span class="tooltip-name">Net Return</span><span class="tooltip-val">${fmtPct(s.cumulative_return, 2, true)}</span></div>
        <div class="tooltip-row"><span class="tooltip-name">CAGR / Vol</span><span class="tooltip-val">${fmtPct(s.cagr, 1, true)} / ${fmtPct(s.annualized_volatility, 1, false)}</span></div>
        <div class="tooltip-row"><span class="tooltip-name">Sharpe / DSR</span><span class="tooltip-val">${fmtNum(s.sharpe_ratio, 2)} / ${fmtNum(s.deflated_sharpe_ratio, 2)}</span></div>
        <div class="tooltip-row"><span class="tooltip-name">Max Drawdown</span><span class="tooltip-val">-${(s.max_drawdown * 100).toFixed(2)}%</span></div>
        <div class="tooltip-row"><span class="tooltip-name">Turnover / Drag</span><span class="tooltip-val">${(s.mean_daily_turnover * 100).toFixed(2)}%/d · -${(s.total_cost_drag * 100).toFixed(1)}pp</span></div>
        <div class="tooltip-row"><span class="tooltip-name">pHAC / qBH</span><span class="tooltip-val">${fmtNum(s.newey_west_p_value_vs_ew, 3)} / ${fmtNum(s.bh_q_value_vs_ew, 3)}</span></div>
      </div>
    `;
    dom.tooltip.classList.remove("hidden");
    positionTooltip(clientX, clientY);
  }

  function positionTooltip(clientX, clientY) {
    const stageRect = dom.chartStage.getBoundingClientRect();
    const tipRect = dom.tooltip.getBoundingClientRect();
    const localX = clientX - stageRect.left;
    const localY = clientY - stageRect.top;

    let left = localX + 16;
    if (left + tipRect.width > stageRect.width - 10) {
      left = localX - tipRect.width - 16;
    }
    left = Math.max(8, left);

    let top = localY - tipRect.height / 2;
    top = Math.max(8, Math.min(stageRect.height - tipRect.height - 8, top));

    dom.tooltip.style.left = `${Math.round(left)}px`;
    dom.tooltip.style.top = `${Math.round(top)}px`;
  }

  async function ensureDatasetLoaded(dsId) {
    if (state.datasetCache.has(dsId)) return state.datasetCache.get(dsId);
    const meta = state.manifest.datasets[dsId];
    dom.loading.textContent = `Loading ${meta.short_label}...`;
    dom.loading.classList.remove("hidden");
    const res = await fetch(`${DATA_DIR}/${meta.data_file}`);
    if (!res.ok) throw new Error(`HTTP ${res.status} fetching ${meta.data_file}`);
    const payload = await res.json();
    state.datasetCache.set(dsId, payload);
    dom.loading.classList.add("hidden");
    return payload;
  }

  async function ensureWeightsLoaded(dsId) {
    if (state.weightsCache.has(dsId)) return state.weightsCache.get(dsId);
    const meta = state.manifest.datasets[dsId];
    dom.loading.textContent = `Loading ${meta.short_label} allocations...`;
    dom.loading.classList.remove("hidden");
    const res = await fetch(`${DATA_DIR}/${meta.weights_file}`);
    if (!res.ok) {
      throw new Error(`HTTP ${res.status} fetching ${meta.weights_file}`);
    }
    const payload = await res.json();
    state.weightsCache.set(dsId, payload);
    dom.loading.classList.add("hidden");
    return payload;
  }

  async function setView(nextView) {
    state.view = nextView;
    state.hoverIndex = null;
    state.hoverFrontierId = null;
    dom.tooltip.classList.add("hidden");

    document.querySelectorAll("[data-view]").forEach((btn) => {
      btn.setAttribute(
        "aria-selected",
        String(btn.getAttribute("data-view") === nextView),
      );
    });

    const isTable = nextView === "table";
    const isWeights = nextView === "weights";
    const isTimeSeries =
      nextView === "returns" ||
      nextView === "drawdown" ||
      nextView === "rolling_sharpe";

    dom.chartStage.classList.toggle("hidden", isTable);
    dom.strategyControls.classList.toggle("hidden", isTable || isWeights);
    dom.allocationControls.classList.toggle("hidden", !isWeights);
    dom.tableStage.classList.toggle("hidden", !isTable);
    dom.resetZoomBtn.classList.toggle(
      "hidden",
      !isTimeSeries || state.zoomRange === null,
    );
    dom.interactionHint.textContent = isTable
      ? "Click any column header to sort"
      : isWeights
        ? "Hover timeline to inspect weekly weights"
        : isTimeSeries
          ? "Drag to zoom · Double-click to reset"
          : "Hover any bubble to inspect risk & DSR";

    renderRegimePresets();

    if (isWeights) {
      try {
        await ensureWeightsLoaded(state.dataset);
        renderAllocationLegend();
        renderChart();
      } catch (err) {
        dom.loading.textContent = `Unable to load weights (${err.message}).`;
        dom.loading.classList.remove("hidden");
      }
    } else if (isTable) {
      renderTable();
    } else {
      renderChart();
    }
    requestAnimationFrame(notifyParentHeight);
  }

  function setBps(nextBps) {
    state.bps = nextBps;
    state.hoverIndex = null;
    state.hoverFrontierId = null;
    dom.tooltip.classList.add("hidden");

    document.querySelectorAll("[data-bps]").forEach((btn) => {
      btn.setAttribute(
        "aria-checked",
        String(btn.getAttribute("data-bps") === nextBps),
      );
    });

    updateDatasetMetaAndKpis();
    if (state.view === "table") {
      renderTable();
    } else {
      renderChart();
    }
  }

  async function setDataset(nextDs) {
    state.dataset = nextDs;
    state.zoomRange = null;
    state.activeRegime = "full";
    state.hoverIndex = null;
    state.hoverFrontierId = null;
    dom.tooltip.classList.add("hidden");
    dom.resetZoomBtn.classList.add("hidden");

    document.querySelectorAll("[data-dataset]").forEach((btn) => {
      btn.setAttribute(
        "aria-selected",
        String(btn.getAttribute("data-dataset") === nextDs),
      );
    });

    try {
      await ensureDatasetLoaded(nextDs);
      if (state.view === "weights") {
        await ensureWeightsLoaded(nextDs);
        renderAllocationLegend();
      }
      updateDatasetMetaAndKpis();
      renderRegimePresets();
      renderChips();
      if (state.view === "table") {
        renderTable();
      } else {
        renderChart();
      }
      requestAnimationFrame(notifyParentHeight);
    } catch (err) {
      dom.loading.textContent = `Unable to load dataset (${err.message}).`;
      dom.loading.classList.remove("hidden");
    }
  }

  function bindEvents() {
    document.querySelectorAll("[data-view]").forEach((btn) => {
      btn.addEventListener("click", () => {
        setView(btn.getAttribute("data-view"));
      });
    });

    document.querySelectorAll("[data-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const preset = btn.getAttribute("data-preset");
        if (state.manifest && state.manifest.presets[preset]) {
          state.activePreset = preset;
          state.visible = new Set(state.manifest.presets[preset]);
          renderChips();
          renderChart();
        }
      });
    });

    dom.allocationSelect.addEventListener("change", () => {
      state.allocStrategy = dom.allocationSelect.value;
      renderAllocationLegend();
      renderChart();
    });

    document.querySelectorAll(".metrics-table thead th").forEach((th) => {
      th.addEventListener("click", () => {
        const key = th.getAttribute("data-sort");
        if (!key) return;
        if (state.sortKey === key) {
          state.sortAsc = !state.sortAsc;
        } else {
          state.sortKey = key;
          state.sortAsc = key === "label" || key === "family";
        }
        renderTable();
      });
    });

    if (dom.themeToggle) {
      dom.themeToggle.addEventListener("click", () => {
        applyTheme(state.theme === "dark" ? "light" : "dark");
      });
    }

    dom.resetZoomBtn.addEventListener("click", () => {
      state.zoomRange = null;
      state.activeRegime = "full";
      dom.resetZoomBtn.classList.add("hidden");
      renderRegimePresets();
      renderChart();
    });

    dom.canvas.addEventListener("pointermove", (evt) => {
      const ds = getCurrentDataset();
      if (!ds) return;
      const rect = dom.canvas.getBoundingClientRect();
      const x = evt.clientX - rect.left;
      const y = evt.clientY - rect.top;

      if (state.view === "frontier") {
        let best = null;
        let bestDist = 26;
        state.frontierPoints.forEach((pt) => {
          const dist = Math.hypot(pt.px - x, pt.py - y);
          if (dist < bestDist) {
            bestDist = dist;
            best = pt;
          }
        });
        const nextId = best ? best.s.id : null;
        if (nextId !== state.hoverFrontierId) {
          state.hoverFrontierId = nextId;
          renderChart();
        }
        updateFrontierTooltip(best, evt.clientX, evt.clientY);
        return;
      }

      if (!state.plotBox) return;
      const { pad, plotW, startIdx, endIdx } = state.plotBox;
      const clampedX = Math.max(pad.left, Math.min(pad.left + plotW, x));

      if (state.dragStartX !== null) {
        state.dragCurrentX = clampedX;
        dom.tooltip.classList.add("hidden");
        renderChart();
        return;
      }

      const frac = (clampedX - pad.left) / Math.max(1, plotW);
      const idx = Math.round(startIdx + frac * (endIdx - startIdx));
      if (idx !== state.hoverIndex) {
        state.hoverIndex = idx;
        renderChart();
      }
      if (state.view === "weights") {
        updateAllocationTooltip(evt.clientX, evt.clientY);
      } else {
        updateTimeSeriesTooltip(evt.clientX, evt.clientY);
      }
    });

    dom.canvas.addEventListener("pointerdown", (evt) => {
      const isTime =
        state.view === "returns" ||
        state.view === "drawdown" ||
        state.view === "rolling_sharpe";
      if (!isTime || !state.plotBox) return;
      const rect = dom.canvas.getBoundingClientRect();
      const x = evt.clientX - rect.left;
      const { pad, plotW } = state.plotBox;
      if (x >= pad.left && x <= pad.left + plotW) {
        state.dragStartX = x;
        state.dragCurrentX = x;
      }
    });

    window.addEventListener("pointerup", () => {
      if (state.dragStartX === null || !state.plotBox) return;
      const { pad, plotW, startIdx, endIdx } = state.plotBox;
      const x0 = Math.min(state.dragStartX, state.dragCurrentX);
      const x1 = Math.max(state.dragStartX, state.dragCurrentX);
      state.dragStartX = null;
      state.dragCurrentX = null;

      if (x1 - x0 >= 18) {
        const f0 = Math.max(0, (x0 - pad.left) / plotW);
        const f1 = Math.min(1, (x1 - pad.left) / plotW);
        const span = endIdx - startIdx;
        const nextStart = Math.round(startIdx + f0 * span);
        const nextEnd = Math.round(startIdx + f1 * span);
        if (nextEnd - nextStart >= 10) {
          state.zoomRange = [nextStart, nextEnd];
          state.activeRegime = null;
          dom.resetZoomBtn.classList.remove("hidden");
          renderRegimePresets();
        }
      }
      renderChart();
    });

    dom.canvas.addEventListener("dblclick", () => {
      if (state.zoomRange !== null) {
        state.zoomRange = null;
        state.activeRegime = "full";
        dom.resetZoomBtn.classList.add("hidden");
        renderRegimePresets();
        renderChart();
      }
    });

    dom.canvas.addEventListener("pointerleave", () => {
      if (state.dragStartX !== null) return;
      state.hoverIndex = null;
      state.hoverFrontierId = null;
      dom.tooltip.classList.add("hidden");
      renderChart();
    });

    window.addEventListener("resize", () => {
      renderChart();
      notifyParentHeight();
    });

    window.addEventListener("message", (event) => {
      if (!event.data || typeof event.data !== "object") return;
      if (
        event.data.type === "portfolio-risk-theme" &&
        (event.data.theme === "dark" || event.data.theme === "light")
      ) {
        applyTheme(event.data.theme);
      }
    });

    if (typeof ResizeObserver !== "undefined") {
      const observer = new ResizeObserver(() => notifyParentHeight());
      observer.observe(dom.root);
    }
  }

  async function init() {
    const params = new URLSearchParams(window.location.search);
    state.isEmbed = params.get("embed") === "1";
    if (state.isEmbed) document.body.classList.add("is-embed");

    const themeParam = params.get("theme");
    if (themeParam === "light" || themeParam === "dark") {
      applyTheme(themeParam);
    } else if (
      window.matchMedia &&
      window.matchMedia("(prefers-color-scheme: light)").matches &&
      !state.isEmbed
    ) {
      applyTheme("light");
    } else {
      applyTheme("dark");
    }

    bindEvents();

    try {
      const res = await fetch(MANIFEST_URL);
      if (!res.ok) throw new Error(`HTTP ${res.status} fetching ${MANIFEST_URL}`);
      state.manifest = await res.json();

      state.dataset = state.manifest.default_dataset || "big";
      const dsParam = params.get("dataset");
      if (dsParam && state.manifest.datasets[dsParam]) {
        state.dataset = dsParam;
      }

      state.bps = state.manifest.default_bps || "10";
      const bpsParam = params.get("bps");
      if (bpsParam && state.manifest.bps_presets.includes(bpsParam)) {
        state.bps = bpsParam;
      }

      state.visible = new Set(
        state.manifest.presets.featured ||
          state.manifest.strategies.slice(0, 7).map((s) => s.id),
      );

      renderManifestControls();
      await setDataset(state.dataset);
      await setView("returns");
      notifyParentHeight();
    } catch (err) {
      dom.loading.textContent = `Unable to load backtest data (${err.message}).`;
    }
  }

  init();
})();
