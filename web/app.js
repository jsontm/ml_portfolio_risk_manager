/**
 * Main ES module orchestrator for the ML Portfolio Risk Manager interactive
 * backtest explorer and Quant Lab.
 */

import {
  getAllocBandColor,
  getEulerColors,
  getStrategyColor,
  renderAllocationStacked,
  renderBlendChart,
  renderBootstrapFanChart,
  renderCorrAndPbo,
  renderEulerRiskBudget,
  renderFactorAttribution,
  renderFrontier,
  renderShockReplay,
  renderTimeSeries,
  renderWalkForwardChart,
  setupCanvas,
} from "./js/charts.js";
import {
  computeDrawdownSeries,
  computeNumeraireEProcess,
  computeRollingSharpeSeries,
  decodeDeltaPermille,
  decodeFactorBps,
  decodeRiskFreeDaily,
  decodeTrace,
  fmtEVal,
  fmtNum,
  fmtPct,
} from "./js/math.js";
import {
  bindQuantLabEvents,
  buildCorrPboTooltipHtml,
  buildFactorTooltipHtml,
  buildQuantLabTooltipHtml,
  buildShockTooltipHtml,
  computeQuantLabData,
  createQuantLabState,
  renderQuantLabControls,
  renderQuantLabReadout,
} from "./js/quant_lab.js";

const MANIFEST_URL = "./data/manifest.json";
const DATA_DIR = "./data";

const state = {
  manifest: null,
  strategyMetaById: new Map(),
  datasetCache: new Map(), // dsId -> normalized ds JSON (with by_bps map)
  weightsCache: new Map(), // dsId -> weights JSON (decoded series)
  factorsCache: new Map(), // dsId -> decoded factors payload | null
  rfDailyCache: new Map(), // dsId -> Float64Array | null
  decodedTraceCache: new Map(), // `${dsId}:${bps}:${stratId}` -> Float64Array
  drawdownCache: new Map(), // `${dsId}:${bps}:${stratId}` -> Float64Array
  rollingSharpeCache: new Map(), // `${dsId}:${bps}:${stratId}` -> Float64Array
  eProcessCache: new Map(), // `${dsId}:${bps}:${stratId}:${startIdx}` -> Float64Array
  loadSeq: 0, // Monotonic sequence guard against out-of-order async chunk loads
  factorsLoadSeq: 0, // Monotonic guard for lazy factors_<id>.json fetches
  dataset: "big",
  bps: "10",
  view: "returns",
  returnMode: "wealth", // "wealth" | "eprocess"
  allocMode: "weights", // "weights" | "euler"
  theme: "dark",
  isEmbed: false,
  activePreset: "featured",
  activeRegime: "full",
  visible: new Set(),
  allocStrategy: "aci_cvar_eg",
  highlighted: null,
  hoverIndex: null,
  hoverFrontierId: null,
  hoverEulerIdx: null,
  hoverHeatmapCell: null,
  hoverHistBin: null,
  hoverShockBar: null,
  hoverFactorItem: null,
  zoomRange: null, // [startIdx, endIdx]
  dragStartX: null,
  dragCurrentX: null,
  sortKey: "sharpe_ratio",
  sortAsc: false,
  frontierPoints: [],
  eulerRows: [],
  corrPboHit: null,
  shockHitBars: [],
  factorHit: null,
  plotBox: null,
  shareFlashTimer: null,
  quantLab: createQuantLabState(),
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
  shareLinkBtn: document.getElementById("share-link-btn"),
  kpiBestReturn: document.getElementById("kpi-best-return"),
  kpiBestReturnSub: document.getElementById("kpi-best-return-sub"),
  kpiBestSharpe: document.getElementById("kpi-best-sharpe"),
  kpiBestSharpeSub: document.getElementById("kpi-best-sharpe-sub"),
  kpiRiskDd: document.getElementById("kpi-risk-dd"),
  kpiRiskDdSub: document.getElementById("kpi-risk-dd-sub"),
  kpiMcMedian: document.getElementById("kpi-mc-median"),
  kpiMcMedianSub: document.getElementById("kpi-mc-median-sub"),
  strategyControls: document.getElementById("strategy-controls"),
  returnModeGroup: document.getElementById("return-mode-group"),
  strategyChips: document.getElementById("strategy-chips"),
  allocationControls: document.getElementById("allocation-controls"),
  allocationSelect: document.getElementById("allocation-select"),
  allocModeGroup: document.getElementById("alloc-mode-group"),
  allocationMeta: document.getElementById("allocation-meta"),
  allocationLegend: document.getElementById("allocation-legend"),
  quantLabControls: document.getElementById("quant-lab-controls"),
  qlBlendActions: document.getElementById("ql-blend-actions"),
  qlBlendSlots: document.getElementById("ql-blend-slots"),
  qlAddSlotBtn: document.getElementById("ql-add-slot-btn"),
  qlStressActions: document.getElementById("ql-stress-actions"),
  qlStressSelect: document.getElementById("ql-stress-select"),
  qlBlockSelect: document.getElementById("ql-block-select"),
  qlReseedBtn: document.getElementById("ql-reseed-btn"),
  qlCorrActions: document.getElementById("ql-corr-actions"),
  qlCorrSubControls: document.getElementById("ql-corr-sub-controls"),
  qlWfSubControls: document.getElementById("ql-wf-sub-controls"),
  qlPboScope: document.getElementById("ql-pbo-scope"),
  qlShocksActions: document.getElementById("ql-shocks-actions"),
  qlShockScope: document.getElementById("ql-shock-scope"),
  qlFactorsActions: document.getElementById("ql-factors-actions"),
  qlFactorsSelect: document.getElementById("ql-factors-select"),
  qlNwLagSelect: document.getElementById("ql-nw-lag-select"),
  qlReadout: document.getElementById("ql-readout"),
  chartStage: document.getElementById("chart-stage"),
  canvas: document.getElementById("main-chart"),
  tooltip: document.getElementById("chart-tooltip"),
  loading: document.getElementById("chart-loading"),
  tableStage: document.getElementById("table-stage"),
  metricsTbody: document.getElementById("metrics-tbody"),
};

function getColor(strategyId) {
  return getStrategyColor(strategyId, state.theme);
}

function getCurrentDataset() {
  return state.datasetCache.get(state.dataset) || null;
}

function getCurrentSnapshot() {
  const ds = getCurrentDataset();
  if (!ds || !ds.by_bps) return null;
  return ds.by_bps[state.bps] || ds.by_bps[ds.default_bps] || null;
}

function getRiskFreeDaily(dsId) {
  if (state.rfDailyCache.has(dsId)) {
    return state.rfDailyCache.get(dsId);
  }
  const ds = state.datasetCache.get(dsId);
  if (!ds || !ds.rf_ann_bps_delta) {
    state.rfDailyCache.set(dsId, null);
    return null;
  }
  const decoded = decodeRiskFreeDaily(ds.rf_ann_bps_delta, 252);
  state.rfDailyCache.set(dsId, decoded);
  return decoded;
}

function getDecodedTrace(dsId, bpsKey, strategyId) {
  const cacheKey = `${dsId}:${bpsKey}:${strategyId}`;
  if (state.decodedTraceCache.has(cacheKey)) {
    return state.decodedTraceCache.get(cacheKey);
  }
  const ds = state.datasetCache.get(dsId);
  if (!ds || !ds.by_bps) return new Float64Array(0);
  const snap = ds.by_bps[bpsKey];
  if (!snap) return new Float64Array(0);
  const scale = snap.trace_scale || ds.trace_scale || 10000;
  let out;
  if (snap.traces_log_bps_delta && snap.traces_log_bps_delta[strategyId]) {
    out = decodeTrace(snap.traces_log_bps_delta[strategyId], scale, "log_bps_delta");
  } else if (snap.traces_delta_bps && snap.traces_delta_bps[strategyId]) {
    out = decodeTrace(snap.traces_delta_bps[strategyId], scale, "delta_bps");
  } else {
    out = decodeTrace(snap.traces_bps?.[strategyId], scale, "bps");
  }
  state.decodedTraceCache.set(cacheKey, out);
  return out;
}

function getDrawdownSeries(dsId, bpsKey, strategyId) {
  const key = `${dsId}:${bpsKey}:${strategyId}`;
  if (state.drawdownCache.has(key)) return state.drawdownCache.get(key);
  const dd = computeDrawdownSeries(getDecodedTrace(dsId, bpsKey, strategyId));
  state.drawdownCache.set(key, dd);
  return dd;
}

function getRollingSharpeSeries(dsId, bpsKey, strategyId, windowSize = 63) {
  const key = `${dsId}:${bpsKey}:${strategyId}:${windowSize}`;
  if (state.rollingSharpeCache.has(key)) return state.rollingSharpeCache.get(key);
  const sr = computeRollingSharpeSeries(
    getDecodedTrace(dsId, bpsKey, strategyId),
    windowSize,
    getRiskFreeDaily(dsId),
  );
  state.rollingSharpeCache.set(key, sr);
  return sr;
}

function getNumeraireEProcessSeries(dsId, bpsKey, strategyId, startIdx = 0) {
  const key = `${dsId}:${bpsKey}:${strategyId}:${startIdx}`;
  if (state.eProcessCache.has(key)) return state.eProcessCache.get(key);
  const trace = getDecodedTrace(dsId, bpsKey, strategyId);
  const ewTrace = getDecodedTrace(dsId, bpsKey, "equal_weight");
  const ep = computeNumeraireEProcess(trace, ewTrace, startIdx);
  state.eProcessCache.set(key, ep);
  return ep;
}

function getSeriesForView(dsId, bpsKey, stratId, startIdx = 0) {
  if (state.view === "drawdown") {
    return getDrawdownSeries(dsId, bpsKey, stratId);
  }
  if (state.view === "rolling_sharpe") {
    return getRollingSharpeSeries(dsId, bpsKey, stratId, 63);
  }
  if (state.view === "returns" && state.returnMode === "eprocess") {
    return getNumeraireEProcessSeries(dsId, bpsKey, stratId, startIdx);
  }
  return getDecodedTrace(dsId, bpsKey, stratId);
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
    if (state.view === "quant_lab") {
      renderQuantLab(true);
    } else if (state.view === "table") {
      renderTable();
    } else {
      renderChart();
    }
  }
}

function notifyParentHeight() {
  if (!state.isEmbed || window.parent === window) return;
  const height = Math.ceil(
    document.documentElement.getBoundingClientRect().height,
  );
  if (height > 0) {
    window.parent.postMessage({ type: "portfolio-risk-resize", height }, "*");
  }
}

function renderManifestControls() {
  if (!state.manifest) return;

  state.strategyMetaById.clear();
  state.manifest.strategies.forEach((s) => state.strategyMetaById.set(s.id, s));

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

  if (!state.strategyMetaById.has(state.allocStrategy)) {
    state.allocStrategy = state.manifest.strategies[0]?.id || "equal_weight";
  }
  dom.allocationSelect.innerHTML = "";
  state.manifest.strategies.forEach((s) => {
    const opt = document.createElement("option");
    opt.value = s.id;
    opt.textContent = `${s.label} (${s.family})`;
    if (s.id === state.allocStrategy) opt.selected = true;
    dom.allocationSelect.appendChild(opt);
  });

  // Dynamically populate strategy count labels from manifest (supports K=28..31+ cleanly)
  const totalK = state.manifest.strategies.length;
  const nonBenchK = state.manifest.strategies.filter(
    (s) => s.id !== "equal_weight",
  ).length;
  const featK = (state.manifest.presets?.featured || []).length;
  const allPresetBtn = document.querySelector('.preset-btn[data-preset="all"]');
  if (allPresetBtn) allPresetBtn.textContent = `All ${totalK}`;
  const featPresetBtn = document.querySelector(
    '.preset-btn[data-preset="featured"]',
  );
  if (featPresetBtn && featK > 0) {
    featPresetBtn.textContent = `Featured (${featK})`;
  }
  const corrAllBtn = document.querySelector('[data-corr-matrix="all"]');
  if (corrAllBtn) {
    corrAllBtn.textContent = `All ${totalK}`;
    corrAllBtn.title = `All ${totalK} strategies Ward-clustered overview`;
  }
  const pboNonBenchOpt = document.querySelector(
    '#ql-pbo-scope option[value="all_non_bench"]',
  );
  if (pboNonBenchOpt) {
    pboNonBenchOpt.textContent = `All Non-Bench (${nonBenchK})`;
  }
}

function isFullSpanQuantLabMode(subMode) {
  return subMode === "shocks" || subMode === "walk_forward";
}

function renderRegimePresets() {
  const ds = getCurrentDataset();
  dom.regimePresets.innerHTML = "";
  const supportsRegimes =
    state.view === "returns" ||
    state.view === "drawdown" ||
    state.view === "rolling_sharpe" ||
    (state.view === "quant_lab" && !isFullSpanQuantLabMode(state.quantLab.subMode)) ||
    (state.view === "weights" && state.allocMode === "euler");
  if (!ds || !supportsRegimes || !Array.isArray(ds.regime_presets)) {
    dom.regimePresets.classList.add("hidden");
    return;
  }
  dom.regimePresets.classList.remove("hidden");

  const activeReg =
    state.view === "weights" && state.allocMode === "euler"
      ? state.activeRegime || "full"
      : state.activeRegime;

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
      activeReg === preset.id ? " is-active" : ""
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
      dom.resetZoomBtn.classList.toggle(
        "hidden",
        state.view === "weights" ||
          (state.view === "quant_lab" &&
            isFullSpanQuantLabMode(state.quantLab.subMode)),
      );
    } else {
      state.zoomRange = null;
      dom.resetZoomBtn.classList.add("hidden");
    }
  }
  state.quantLab.bootCacheKey = null;
  state.quantLab.corrPboCacheKey = null;
  state.quantLab.factorsCacheKey = null;
  renderRegimePresets();
  if (state.view === "quant_lab") {
    renderQuantLab(false);
  } else if (state.view === "weights") {
    renderAllocationLegend();
    renderChart();
  } else {
    renderChart();
  }
}

function updateDatasetMetaAndKpis() {
  const ds = getCurrentDataset();
  const snap = getCurrentSnapshot();
  if (!ds || !snap) return;

  const rfSuffix = ds.has_risk_free ? " · 3M T-Bill RF" : "";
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
  const aciCvar = snap.strategies.find((s) => s.id === "aci_cvar_eg");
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

  const riskLead = aciCvar || aci || rm;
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

  document.querySelectorAll(".preset-btn[data-preset]").forEach((btn) => {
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
      state.quantLab.corrPboCacheKey = null;
      state.quantLab.shocksCacheKey = null;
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

function formatWeightCadence(sampleStep) {
  const step = Number(sampleStep) || 5;
  if (step <= 1) return "Daily";
  if (step <= 6) return "Weekly";
  if (step <= 12) return "Bi-Weekly";
  if (step <= 16) return "Tri-Weekly";
  return "Monthly";
}

function getActiveEulerRegimeId() {
  return state.activeRegime || "full";
}

function renderAllocationLegend() {
  const wData = state.weightsCache.get(state.dataset);
  dom.allocationLegend.innerHTML = "";
  if (!wData || !wData.strategies[state.allocStrategy]) return;
  const obj = wData.strategies[state.allocStrategy];

  if (state.allocMode === "euler") {
    const rbMap = obj.risk_budget || null;
    const regId = getActiveEulerRegimeId();
    const rb =
      rbMap && rbMap[regId]
        ? rbMap[regId]
        : rbMap
          ? rbMap.full || Object.values(rbMap)[0]
          : null;
    if (dom.allocationMeta) {
      if (!rb) {
        dom.allocationMeta.textContent = "Causal 63d-EWMA Euler Risk Budget";
      } else if (rb.act <= 0) {
        dom.allocationMeta.textContent =
          "Causal 63d-EWMA · 100% Cash (Zero Active Risk)";
      } else if (rb.signed) {
        const netSign = rb.net >= 0 ? "+" : "";
        dom.allocationMeta.textContent = `Causal 63d-EWMA · DR ${rb.dr.toFixed(
          2,
        )}× · Gross ${rb.gross.toFixed(0)}% · Net ${netSign}${rb.net.toFixed(
          0,
        )}% · Free Cash ${rb.cash.toFixed(0)}%`;
      } else {
        dom.allocationMeta.textContent = `Causal 63d-EWMA · DR ${rb.dr.toFixed(
          2,
        )}× · Invested ${rb.act.toFixed(0)}% · Cash ${rb.cash.toFixed(1)}%`;
      }
    }

    const colors = getEulerColors(state.theme);
    [
      {
        label: rb && rb.signed ? "Signed Capital Share %" : "Capital Weight %",
        color: colors.weight,
      },
      { label: "Euler Risk Contrib % (+)", color: colors.riskPos },
      { label: "Hedging Risk % (−)", color: colors.riskNeg },
    ].forEach(({ label, color }) => {
      const item = document.createElement("span");
      item.className = "alloc-legend-item";
      const sw = document.createElement("span");
      sw.className = "chip-swatch";
      sw.style.backgroundColor = color;
      const txt = document.createElement("span");
      txt.textContent = label;
      item.appendChild(sw);
      item.appendChild(txt);
      dom.allocationLegend.appendChild(item);
    });
    const note = document.createElement("span");
    note.className = "alloc-legend-note";
    note.textContent =
      rb && rb.signed
        ? "Signed Capital / Gross · Σ Euler RC = 100%"
        : "Σ Weight = 100% · Σ Euler RC = 100%";
    dom.allocationLegend.appendChild(note);
    return;
  }

  if (dom.allocationMeta) {
    dom.allocationMeta.textContent = obj.signed
      ? `${formatWeightCadence(
          wData.sample_step,
        )} Long (+)/Short (−) Sleeves · Dashed = Net Exposure (${wData.cost_bps} bps)`
      : `${formatWeightCadence(
          wData.sample_step,
        )} Top-6 + Other + Cash (${wData.cost_bps} bps)`;
  }
  obj.labels.forEach((lbl, idx) => {
    if (obj.signed && lbl === "Cash") return;
    const item = document.createElement("span");
    item.className = "alloc-legend-item";
    const sw = document.createElement("span");
    sw.className = "chip-swatch";
    sw.style.backgroundColor = getAllocBandColor(idx, lbl, state.theme);
    const txt = document.createElement("span");
    txt.textContent = lbl;
    item.appendChild(sw);
    item.appendChild(txt);
    dom.allocationLegend.appendChild(item);
  });
  if (obj.signed) {
    const note = document.createElement("span");
    note.className = "alloc-legend-note";
    note.textContent = "Long > 0% · Short < 0% · Cash-Collateralized (≤1× Gross)";
    dom.allocationLegend.appendChild(note);
  }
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

    const isEw = s.id === "equal_weight";
    const eVal = s.e_value_vs_ew;
    const maxE = s.max_e_value_vs_ew;
    const qEbh = s.ebh_q_value_vs_ew;
    const eClass = isEw
      ? "val-muted"
      : eVal !== null && eVal !== undefined && eVal >= 20
        ? "val-pos"
        : "";
    const eTitle = isEw
      ? "Numeraire benchmark (E = 1.00×)"
      : `Numeraire E_T = ${fmtEVal(eVal)} · Peak max E_t = ${fmtEVal(maxE)} · Wang-Ramdas q(eBH) = ${fmtNum(qEbh, 3)}`;
    const eBadge =
      !isEw && qEbh !== null && qEbh !== undefined && qEbh <= 0.1
        ? `<span class="ebh-badge${qEbh <= 0.05 ? " is-sig" : ""}">q=${fmtNum(qEbh, 2)}</span>`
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
      )}${!isEw && s.newey_west_p_value_vs_ew !== null && s.newey_west_p_value_vs_ew < 0.05 ? excessSign : ""}</td>
      <td class="num">${fmtNum(s.bh_q_value_vs_ew, 3)}</td>
      <td class="num ${eClass}" title="${eTitle}">${isEw ? "1.00×" : fmtEVal(eVal)}${eBadge}</td>
      <td class="num">${fmtNum(s.mc_random_p_value, 3)}</td>
    `;
    dom.metricsTbody.appendChild(tr);
  });
}

function triggerLazyFactorsLoad(dsId) {
  if (state.factorsCache.has(dsId)) return;
  const seq = ++state.factorsLoadSeq;
  ensureFactorsLoaded(dsId)
    .then(() => {
      if (
        seq !== state.factorsLoadSeq ||
        state.dataset !== dsId ||
        state.view !== "quant_lab" ||
        state.quantLab.subMode !== "factors"
      ) {
        return;
      }
      dom.loading.classList.add("hidden");
      state.quantLab.factorsCacheKey = null;
      renderQuantLab(false);
    })
    .catch((err) => {
      if (
        seq !== state.factorsLoadSeq ||
        state.dataset !== dsId ||
        state.view !== "quant_lab" ||
        state.quantLab.subMode !== "factors"
      ) {
        return;
      }
      dom.loading.classList.add("hidden");
      state.factorsCache.set(dsId, null);
      state.quantLab.factorsCacheKey = null;
      state.quantLab.lastFactors = {
        valid: false,
        reason: `Unable to load factor returns (${err.message}).`,
      };
      renderQuantLabReadout(state.quantLab, dom, state.strategyMetaById);
      renderChart();
    });
}

function quantLabHintFor(subMode) {
  if (subMode === "corr_pbo") {
    return "Hover matrix cells for ρ · Hover bars for logit counts";
  }
  if (subMode === "walk_forward") {
    return "Hover timeline for Fold Winner, IS score & real boundary switch cost";
  }
  if (subMode === "shocks") {
    return "Hover crisis bars for Return, Alpha vs EW, MaxDD & Sharpe";
  }
  if (subMode === "factors") {
    return "Hover waterfall or beta whiskers · Regime presets recompute HAC OLS live";
  }
  return "Adjust sliders or block length · Regime presets apply live";
}

function renderQuantLab(rebuildControls = false) {
  const ds = getCurrentDataset();
  const snap = getCurrentSnapshot();
  if (!ds || !state.manifest) return;
  if (rebuildControls) {
    state.hoverIndex = null;
    state.hoverHeatmapCell = null;
    state.hoverHistBin = null;
    state.hoverShockBar = null;
    state.hoverFactorItem = null;
    dom.tooltip.classList.add("hidden");
    renderQuantLabControls(state.quantLab, {
      dom,
      manifest: state.manifest,
      theme: state.theme,
      onUpdate: (rebuild) => renderQuantLab(rebuild),
    });
    renderRegimePresets();
    dom.resetZoomBtn.classList.toggle(
      "hidden",
      isFullSpanQuantLabMode(state.quantLab.subMode) || state.zoomRange === null,
    );
  }
  if (state.view === "quant_lab") {
    dom.interactionHint.textContent = quantLabHintFor(state.quantLab.subMode);
  }

  let factorsData = undefined;
  if (state.quantLab.subMode === "factors") {
    if (state.factorsCache.has(ds.id)) {
      factorsData = state.factorsCache.get(ds.id);
    } else {
      triggerLazyFactorsLoad(ds.id);
    }
  }

  computeQuantLabData(state.quantLab, {
    ds,
    snap,
    bps: state.bps,
    zoomRange: state.zoomRange,
    manifest: state.manifest,
    visible: state.visible,
    getTrace: getDecodedTrace,
    rfDaily: getRiskFreeDaily(ds.id),
    factorsData,
  });
  renderQuantLabReadout(state.quantLab, dom, state.strategyMetaById);
  renderChart();
  requestAnimationFrame(notifyParentHeight);
}

function renderChart() {
  const ds = getCurrentDataset();
  const snap = getCurrentSnapshot();
  if (!ds || !snap || state.view === "table") return;

  const { ctx, width, height } = setupCanvas(dom.chartStage, dom.canvas);
  ctx.clearRect(0, 0, width, height);
  state.corrPboHit = null;
  state.shockHitBars = [];
  state.factorHit = null;

  if (state.view === "frontier") {
    state.plotBox = null;
    state.frontierPoints = renderFrontier(ctx, width, height, {
      snap,
      visible: state.visible,
      theme: state.theme,
      highlighted: state.highlighted,
      hoverFrontierId: state.hoverFrontierId,
    });
  } else if (state.view === "weights") {
    if (state.allocMode === "euler") {
      state.plotBox = null;
      state.eulerRows = renderEulerRiskBudget(ctx, width, height, {
        wData: state.weightsCache.get(state.dataset),
        allocStrategy: state.allocStrategy,
        regimeId: getActiveEulerRegimeId(),
        theme: state.theme,
        hoverEulerIdx: state.hoverEulerIdx,
      });
    } else {
      state.eulerRows = [];
      state.plotBox = renderAllocationStacked(ctx, width, height, {
        wData: state.weightsCache.get(state.dataset),
        allocStrategy: state.allocStrategy,
        theme: state.theme,
        hoverIndex: state.hoverIndex,
      });
    }
  } else if (state.view === "quant_lab") {
    if (state.quantLab.subMode === "blend") {
      state.plotBox = renderBlendChart(ctx, width, height, {
        dates: ds.dates,
        blend: state.quantLab.lastBlend,
        strategyMetaById: state.strategyMetaById,
        theme: state.theme,
        hoverIndex: state.hoverIndex,
      });
    } else if (state.quantLab.subMode === "corr_pbo") {
      state.plotBox = null;
      state.corrPboHit = renderCorrAndPbo(ctx, width, height, {
        corrData: state.quantLab.lastCorr,
        pboData: state.quantLab.lastPbo,
        theme: state.theme,
        hoverHeatmapCell: state.hoverHeatmapCell,
        hoverHistBin: state.hoverHistBin,
      });
    } else if (state.quantLab.subMode === "walk_forward") {
      state.plotBox = renderWalkForwardChart(ctx, width, height, {
        dates: ds.dates,
        wfData: state.quantLab.lastWf,
        strategyMetaById: state.strategyMetaById,
        theme: state.theme,
        hoverIndex: state.hoverIndex,
      });
    } else if (state.quantLab.subMode === "shocks") {
      state.plotBox = null;
      state.shockHitBars = renderShockReplay(ctx, width, height, {
        shocksData: state.quantLab.lastShocks,
        metric: state.quantLab.shockMetric,
        theme: state.theme,
        hoverShockBar: state.hoverShockBar,
      });
    } else if (state.quantLab.subMode === "factors") {
      state.plotBox = null;
      const fTarget = state.quantLab.factorsTarget;
      const targetLabel =
        fTarget === "__custom_blend__"
          ? "★ Active Custom Blend"
          : state.strategyMetaById.get(fTarget)?.short_label || fTarget;
      const fCache = state.factorsCache.get(ds.id);
      state.factorHit = renderFactorAttribution(ctx, width, height, {
        attrData: state.quantLab.lastFactors,
        targetLabel,
        factorModelType: fCache ? fCache.model_type : "equity_style",
        theme: state.theme,
        hoverFactorItem: state.hoverFactorItem,
      });
    } else {
      const startIdx = state.quantLab.lastBlend
        ? state.quantLab.lastBlend.startIdx
        : 0;
      state.plotBox = renderBootstrapFanChart(ctx, width, height, {
        dates: ds.dates,
        startIdx,
        boot: state.quantLab.lastBoot,
        theme: state.theme,
        hoverIndex: state.hoverIndex,
      });
    }
  } else {
    state.plotBox = renderTimeSeries(ctx, width, height, {
      ds,
      snap,
      view: state.view,
      returnMode: state.returnMode,
      theme: state.theme,
      visible: state.visible,
      highlighted: state.highlighted,
      hoverIndex: state.hoverIndex,
      zoomRange: state.zoomRange,
      dragStartX: state.dragStartX,
      dragCurrentX: state.dragCurrentX,
      getSeries: (stratId, startIdx) =>
        getSeriesForView(ds.id, state.bps, stratId, startIdx),
    });
  }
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

function updateTimeSeriesTooltip(clientX, clientY) {
  const ds = getCurrentDataset();
  const snap = getCurrentSnapshot();
  if (!ds || !snap || !state.plotBox || state.hoverIndex === null) {
    dom.tooltip.classList.add("hidden");
    return;
  }

  const isDrawdown = state.view === "drawdown";
  const isRolling = state.view === "rolling_sharpe";
  const isEProcess = state.view === "returns" && state.returnMode === "eprocess";
  const startIdx = state.plotBox.startIdx || 0;
  const date = ds.dates[state.hoverIndex];

  const allRows = snap.strategies
    .filter((s) => state.visible.has(s.id))
    .map((s) => ({
      s,
      val: getSeriesForView(ds.id, state.bps, s.id, startIdx)[state.hoverIndex],
    }))
    .filter((r) => Number.isFinite(r.val))
    .sort((a, b) => b.val - a.val);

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
      const formatted = isEProcess
        ? fmtEVal(val)
        : isRolling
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
  const modeLabel = isEProcess
    ? "Numeraire E_t (W / W_EW)"
    : isRolling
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
  const isSigned = Boolean(obj.signed);

  if (isSigned) {
    const riskyRows = obj.labels
      .map((lbl, b) => ({ lbl, b, permille: obj.series[b][state.hoverIndex] }))
      .filter((r) => r.lbl !== "Cash" && Math.abs(r.permille) > 0)
      .sort((a, b) => Math.abs(b.permille) - Math.abs(a.permille));

    let longPm = 0;
    let shortPm = 0;
    riskyRows.forEach((r) => {
      if (r.permille > 0) longPm += r.permille;
      else shortPm += -r.permille;
    });
    const grossPm = longPm + shortPm;
    const netPm = longPm - shortPm;
    const freeCashPm = Math.max(0, 1000 - grossPm);

    const htmlRows = riskyRows
      .map(({ lbl, b, permille }) => {
        const sign = permille > 0 ? "+" : "";
        const valCls = permille < 0 ? " val-neg" : "";
        return `
      <div class="tooltip-row">
        <span class="tooltip-name">
          <span class="chip-swatch" style="background:${getAllocBandColor(
            b,
            lbl,
            state.theme,
          )}"></span>
          <span>${lbl}</span>
        </span>
        <span class="tooltip-val${valCls}">${sign}${(permille / 10).toFixed(1)}%</span>
      </div>
    `;
      })
      .join("");

    const netSign = netPm > 0 ? "+" : "";
    const summaryHtml = `
      <div class="tooltip-row" style="border-top:1px solid var(--border);margin-top:4px;padding-top:4px">
        <span class="tooltip-name">Gross / Net</span>
        <span class="tooltip-val">${(grossPm / 10).toFixed(1)}% / ${netSign}${(netPm / 10).toFixed(1)}%</span>
      </div>
      <div class="tooltip-row">
        <span class="tooltip-name">Short / Free Cash</span>
        <span class="tooltip-val">-${(shortPm / 10).toFixed(1)}% / ${(freeCashPm / 10).toFixed(1)}%</span>
      </div>
    `;

    dom.tooltip.innerHTML = `
      <div class="tooltip-header">
        <span>${date}</span>
        <span class="tooltip-sub">Long/Short Weights</span>
      </div>
      <div class="tooltip-list">${htmlRows || '<div class="tooltip-row"><span class="tooltip-name">100% Cash</span><span class="tooltip-val">0.0%</span></div>'}${summaryHtml}</div>
    `;
    dom.tooltip.classList.remove("hidden");
    positionTooltip(clientX, clientY);
    return;
  }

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
            state.theme,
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

function updateEulerTooltip(row, clientX, clientY) {
  if (!row) {
    dom.tooltip.classList.add("hidden");
    return;
  }
  const ds = getCurrentDataset();
  const regId = getActiveEulerRegimeId();
  const regObj =
    ds && Array.isArray(ds.regime_presets)
      ? ds.regime_presets.find((r) => r.id === regId)
      : null;
  const regLabel = regObj ? regObj.label : "Full";
  const sign = row.riskPct > 0 ? "+" : "";
  const wSign = row.rb.signed && row.weightPct > 0 ? "+" : "";
  const ratioStr = row.isHedge
    ? "Hedge (−)"
    : row.ratio !== null
      ? `${row.ratio.toFixed(2)}×`
      : "n/a";
  const rcClass = row.isHedge ? " val-pos" : "";
  const wLabel = row.rb.signed ? "Capital / Gross" : "Capital Weight";
  const exposureRow = row.rb.signed
    ? `<div class="tooltip-row"><span class="tooltip-name">Gross / Net / Free Cash</span><span class="tooltip-val">${row.rb.gross.toFixed(0)}% / ${row.rb.net >= 0 ? "+" : ""}${row.rb.net.toFixed(0)}% / ${row.rb.cash.toFixed(0)}%</span></div>`
    : `<div class="tooltip-row"><span class="tooltip-name">Active / Cash</span><span class="tooltip-val">${row.rb.act.toFixed(0)}% / ${row.rb.cash.toFixed(1)}%</span></div>`;

  dom.tooltip.innerHTML = `
    <div class="tooltip-header">
      <span>${row.ticker}</span>
      <span class="tooltip-sub">Euler Risk (${regLabel})</span>
    </div>
    <div class="tooltip-list">
      <div class="tooltip-row"><span class="tooltip-name">${wLabel}</span><span class="tooltip-val">${wSign}${row.weightPct.toFixed(1)}%</span></div>
      <div class="tooltip-row"><span class="tooltip-name">Euler Risk Contrib</span><span class="tooltip-val${rcClass}">${sign}${row.riskPct.toFixed(1)}%</span></div>
      <div class="tooltip-row"><span class="tooltip-name">Risk / |Weight|</span><span class="tooltip-val${rcClass}">${ratioStr}</span></div>
      <div class="tooltip-row"><span class="tooltip-name">Diversification Ratio</span><span class="tooltip-val">${row.rb.dr.toFixed(2)}×</span></div>
      ${exposureRow}
    </div>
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
      <div class="tooltip-row"><span class="tooltip-name">E-Val / q(eBH)</span><span class="tooltip-val">${s.id === "equal_weight" ? "1.00× / n/a" : `${fmtEVal(s.e_value_vs_ew)} / ${fmtNum(s.ebh_q_value_vs_ew, 3)}`}</span></div>
    </div>
  `;
  dom.tooltip.classList.remove("hidden");
  positionTooltip(clientX, clientY);
}

function updateQuantLabTooltip(clientX, clientY) {
  const ds = getCurrentDataset();
  if (!ds || state.hoverIndex === null) {
    dom.tooltip.classList.add("hidden");
    return;
  }
  const html = buildQuantLabTooltipHtml(state.quantLab, {
    ds,
    strategyMetaById: state.strategyMetaById,
    theme: state.theme,
    hoverIndex: state.hoverIndex,
  });
  if (!html) {
    dom.tooltip.classList.add("hidden");
    return;
  }
  dom.tooltip.innerHTML = html;
  dom.tooltip.classList.remove("hidden");
  positionTooltip(clientX, clientY);
}

function updateCorrPboTooltip(clientX, clientY) {
  const html = buildCorrPboTooltipHtml(state.quantLab, {
    strategyMetaById: state.strategyMetaById,
    theme: state.theme,
    hoverHeatmapCell: state.hoverHeatmapCell,
    hoverHistBin: state.hoverHistBin,
    corrPboHit: state.corrPboHit,
  });
  if (!html) {
    dom.tooltip.classList.add("hidden");
    return;
  }
  dom.tooltip.innerHTML = html;
  dom.tooltip.classList.remove("hidden");
  positionTooltip(clientX, clientY);
}

function updateShockTooltip(clientX, clientY) {
  const html = buildShockTooltipHtml({
    hoverShockBar: state.hoverShockBar,
    theme: state.theme,
  });
  if (!html) {
    dom.tooltip.classList.add("hidden");
    return;
  }
  dom.tooltip.innerHTML = html;
  dom.tooltip.classList.remove("hidden");
  positionTooltip(clientX, clientY);
}

function updateFactorTooltip(clientX, clientY) {
  const html = buildFactorTooltipHtml({
    hoverFactorItem: state.hoverFactorItem,
    attrData: state.quantLab.lastFactors,
  });
  if (!html) {
    dom.tooltip.classList.add("hidden");
    return;
  }
  dom.tooltip.innerHTML = html;
  dom.tooltip.classList.remove("hidden");
  positionTooltip(clientX, clientY);
}

function buildShareUrl() {
  const url = new URL(window.location.href);
  url.hash = "";
  const p = new URLSearchParams();
  p.set("dataset", state.dataset);
  p.set("bps", state.bps);
  p.set("view", state.view);

  if (
    state.activeRegime &&
    state.activeRegime !== "full" &&
    !(state.view === "quant_lab" && isFullSpanQuantLabMode(state.quantLab.subMode))
  ) {
    p.set("regime", state.activeRegime);
  }
  if (state.view === "returns" && state.returnMode !== "wealth") {
    p.set("retmode", state.returnMode);
  }
  if (
    state.activePreset &&
    state.activePreset !== "featured" &&
    state.view !== "table" &&
    state.view !== "weights"
  ) {
    p.set("preset", state.activePreset);
  }
  if (state.view === "weights") {
    p.set("alloc", state.allocStrategy);
    if (state.allocMode === "euler") {
      p.set("allocmode", "euler");
    }
  }
  if (state.view === "quant_lab") {
    const ql = state.quantLab;
    p.set("ql", ql.subMode);
    if (ql.subMode === "blend") {
      p.set("rebal", ql.rebalMode);
      p.set(
        "blend",
        ql.slots.map((s) => `${s.id}:${Math.round(s.rawWeight)}`).join(","),
      );
    } else if (ql.subMode === "stress") {
      p.set("target", ql.stressTarget);
      p.set("block", String(ql.meanBlockLength));
      p.set("seed", String(ql.seed));
      if (ql.stressTarget === "__blend__") {
        p.set("rebal", ql.rebalMode);
        p.set(
          "blend",
          ql.slots.map((s) => `${s.id}:${Math.round(s.rawWeight)}`).join(","),
        );
      }
    } else if (ql.subMode === "corr_pbo") {
      p.set("matrix", ql.matrixMode);
      p.set("scope", ql.pboScope);
    } else if (ql.subMode === "walk_forward") {
      p.set("wfmetric", ql.wfMetric);
      p.set("wfwin", ql.wfWindow);
    } else if (ql.subMode === "shocks") {
      p.set("shockmetric", ql.shockMetric);
      p.set("shockscope", ql.shockScope);
      p.set("rebal", ql.rebalMode);
      p.set(
        "blend",
        ql.slots.map((s) => `${s.id}:${Math.round(s.rawWeight)}`).join(","),
      );
    } else if (ql.subMode === "factors") {
      p.set("fstrat", ql.factorsTarget);
      if (ql.nwLag !== "auto") {
        p.set("nwlag", String(ql.nwLag));
      }
      if (ql.factorsTarget === "__custom_blend__") {
        p.set("rebal", ql.rebalMode);
        p.set(
          "blend",
          ql.slots.map((s) => `${s.id}:${Math.round(s.rawWeight)}`).join(","),
        );
      }
    }
  }
  // Explicitly omit embed=1 so shared links always open in full standalone mode
  url.search = p.toString();
  return url.toString();
}

async function copyShareUrl() {
  const shareUrl = buildShareUrl();
  if (dom.shareLinkBtn) {
    dom.shareLinkBtn.dataset.lastUrl = shareUrl;
  }
  // Never mutate iframe history when embedded inside a host portfolio page
  if (!state.isEmbed && window.history && typeof window.history.replaceState === "function") {
    try {
      window.history.replaceState(null, "", shareUrl);
    } catch {
      // Ignore SecurityError on opaque origins
    }
  }

  let copied = false;
  if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
    try {
      await navigator.clipboard.writeText(shareUrl);
      copied = true;
    } catch {
      copied = false;
    }
  }
  if (!copied) {
    try {
      const ta = document.createElement("textarea");
      ta.value = shareUrl;
      ta.setAttribute("readonly", "");
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      ta.style.pointerEvents = "none";
      document.body.appendChild(ta);
      ta.select();
      copied = document.execCommand("copy");
      document.body.removeChild(ta);
    } catch {
      copied = false;
    }
  }

  if (dom.shareLinkBtn) {
    if (state.shareFlashTimer) clearTimeout(state.shareFlashTimer);
    dom.shareLinkBtn.textContent = copied ? "Copied!" : "Link Ready";
    dom.shareLinkBtn.classList.add("is-copied");
    state.shareFlashTimer = setTimeout(() => {
      dom.shareLinkBtn.textContent = "Share";
      dom.shareLinkBtn.classList.remove("is-copied");
      state.shareFlashTimer = null;
    }, 1800);
  }
}

function parseBlendParam(raw, validIds) {
  if (!raw || typeof raw !== "string" || raw.length > 220) return null;
  const parts = raw.split(",");
  if (parts.length < 2 || parts.length > 4) return null;
  const parsed = [];
  let sum = 0;
  for (let i = 0; i < parts.length; i += 1) {
    const pair = parts[i].split(":");
    if (pair.length !== 2) return null;
    const id = pair[0].trim();
    const wNum = Number(pair[1].trim());
    if (!validIds.has(id) || !Number.isFinite(wNum) || wNum < 0 || wNum > 100) {
      return null;
    }
    const cleanW = Math.round(wNum);
    sum += cleanW;
    parsed.push({ id, rawWeight: cleanW });
  }
  return sum > 0 ? parsed : null;
}

function applySanitizedUrlParams(params) {
  const validStratIds = new Set(state.manifest.strategies.map((s) => s.id));

  state.dataset = state.manifest.default_dataset || "big";
  const dsParam = params.get("dataset");
  if (dsParam && Object.prototype.hasOwnProperty.call(state.manifest.datasets, dsParam)) {
    state.dataset = dsParam;
  }

  state.bps = state.manifest.default_bps || "10";
  const bpsParam = params.get("bps");
  if (bpsParam && state.manifest.bps_presets.includes(bpsParam)) {
    state.bps = bpsParam;
  }

  const presetParam = params.get("preset");
  if (
    presetParam &&
    Object.prototype.hasOwnProperty.call(state.manifest.presets, presetParam)
  ) {
    state.activePreset = presetParam;
    state.visible = new Set(state.manifest.presets[presetParam]);
  } else {
    state.activePreset = "featured";
    state.visible = new Set(
      state.manifest.presets.featured ||
        state.manifest.strategies.slice(0, 8).map((s) => s.id),
    );
  }

  const retModeParam = params.get("retmode");
  if (retModeParam === "eprocess" || retModeParam === "wealth") {
    state.returnMode = retModeParam;
  }

  const allocParam = params.get("alloc");
  if (allocParam && validStratIds.has(allocParam)) {
    state.allocStrategy = allocParam;
  }

  const allocModeParam = params.get("allocmode");
  if (allocModeParam === "euler" || allocModeParam === "weights") {
    state.allocMode = allocModeParam;
  }

  const qlParam = params.get("ql");
  if (
    qlParam === "blend" ||
    qlParam === "stress" ||
    qlParam === "corr_pbo" ||
    qlParam === "walk_forward" ||
    qlParam === "shocks" ||
    qlParam === "factors"
  ) {
    state.quantLab.subMode = qlParam;
    if (qlParam === "corr_pbo" || qlParam === "walk_forward") {
      state.quantLab.pboWfPane = qlParam;
    }
  }

  const rebalParam = params.get("rebal");
  if (rebalParam === "daily_rebal" || rebalParam === "buy_and_hold") {
    state.quantLab.rebalMode = rebalParam;
  }

  const blendParsed = parseBlendParam(params.get("blend"), validStratIds);
  if (blendParsed) {
    state.quantLab.slots = blendParsed;
  }

  const targetParam = params.get("target");
  if (targetParam === "__blend__" || (targetParam && validStratIds.has(targetParam))) {
    state.quantLab.stressTarget = targetParam;
  }

  const blockParam = params.get("block");
  if (blockParam === "5" || blockParam === "10" || blockParam === "20") {
    state.quantLab.meanBlockLength = Number(blockParam);
  }

  const seedParam = params.get("seed");
  if (seedParam && /^\d{1,10}$/.test(seedParam)) {
    const seedVal = Number(seedParam);
    if (Number.isSafeInteger(seedVal) && seedVal >= 0 && seedVal <= 0xffffffff) {
      state.quantLab.seed = seedVal >>> 0;
    }
  }

  const matrixParam = params.get("matrix");
  if (matrixParam === "preset" || matrixParam === "all") {
    state.quantLab.matrixMode = matrixParam;
  }

  const scopeParam = params.get("scope");
  if (
    scopeParam === "all_non_bench" ||
    scopeParam === "active_preset" ||
    scopeParam === "fully_invested"
  ) {
    state.quantLab.pboScope = scopeParam;
  }

  const wfMetricParam = params.get("wfmetric");
  if (
    wfMetricParam === "sharpe" ||
    wfMetricParam === "calmar" ||
    wfMetricParam === "return"
  ) {
    state.quantLab.wfMetric = wfMetricParam;
  }

  const wfWinParam = params.get("wfwin");
  if (wfWinParam === "expanding" || wfWinParam === "rolling") {
    state.quantLab.wfWindow = wfWinParam;
  }

  const shockMetricParam = params.get("shockmetric");
  if (
    shockMetricParam === "ret" ||
    shockMetricParam === "dd" ||
    shockMetricParam === "sharpe"
  ) {
    state.quantLab.shockMetric = shockMetricParam;
  }

  const shockScopeParam = params.get("shockscope");
  if (shockScopeParam === "regime" || shockScopeParam === "preset") {
    state.quantLab.shockScope = shockScopeParam;
  }

  const fstratParam = params.get("fstrat");
  if (fstratParam === "__custom_blend__" || fstratParam === "__blend__") {
    state.quantLab.factorsTarget = "__custom_blend__";
  } else if (fstratParam && validStratIds.has(fstratParam)) {
    state.quantLab.factorsTarget = fstratParam;
  }

  const nwLagParam = params.get("nwlag");
  if (
    nwLagParam === "auto" ||
    nwLagParam === "0" ||
    nwLagParam === "5" ||
    nwLagParam === "10" ||
    nwLagParam === "21"
  ) {
    state.quantLab.nwLag = nwLagParam;
  }

  const viewParam = params.get("view");
  const validViews = new Set([
    "returns",
    "drawdown",
    "rolling_sharpe",
    "weights",
    "frontier",
    "table",
    "quant_lab",
  ]);
  return viewParam && validViews.has(viewParam) ? viewParam : "returns";
}

async function fetchJsonStrict(filename) {
  const res = await fetch(`${DATA_DIR}/${filename}`);
  if (!res.ok) throw new Error(`HTTP ${res.status} fetching ${filename}`);
  return res.json();
}

async function ensureDatasetLoaded(dsId, bpsKey = state.bps) {
  const meta = state.manifest.datasets[dsId];
  const cached = state.datasetCache.get(dsId);

  // Schema v4: per-dataset metadata + lazy per-bps chunk (parallel fetch on initial load).
  if (meta.meta_file && meta.bps_files) {
    const targetBps = meta.bps_files[bpsKey]
      ? bpsKey
      : state.manifest.default_bps || Object.keys(meta.bps_files)[0];
    const needMeta = !cached;
    const needBps = !cached || !cached.by_bps || !cached.by_bps[targetBps];
    if (!needMeta && !needBps) return cached;

    dom.loading.textContent = needMeta
      ? `Loading ${meta.short_label}...`
      : `Loading ${meta.short_label} (${targetBps} bps)...`;
    dom.loading.classList.remove("hidden");

    const [metaJson, bpsJson] = await Promise.all([
      needMeta ? fetchJsonStrict(meta.meta_file) : Promise.resolve(null),
      needBps ? fetchJsonStrict(meta.bps_files[targetBps]) : Promise.resolve(null),
    ]);

    let merged = state.datasetCache.get(dsId);
    if (!merged && metaJson) {
      merged = { ...metaJson, by_bps: {} };
      state.datasetCache.set(dsId, merged);
    }
    if (merged && bpsJson) {
      if (!merged.by_bps) merged.by_bps = {};
      merged.by_bps[targetBps] = bpsJson;
    }
    return merged;
  }

  // Legacy schema v2/v3 fallback: single ds_<id>.json containing all bps snapshots.
  if (cached) return cached;
  dom.loading.textContent = `Loading ${meta.short_label}...`;
  dom.loading.classList.remove("hidden");
  const payload = await fetchJsonStrict(meta.data_file);
  state.datasetCache.set(dsId, payload);
  return payload;
}

async function ensureWeightsLoaded(dsId) {
  if (state.weightsCache.has(dsId)) return state.weightsCache.get(dsId);
  const meta = state.manifest.datasets[dsId];
  dom.loading.textContent = `Loading ${meta.short_label} allocations...`;
  dom.loading.classList.remove("hidden");
  const payload = await fetchJsonStrict(meta.weights_file);
  if (payload && payload.strategies) {
    Object.values(payload.strategies).forEach((entry) => {
      if (entry && !entry.series && Array.isArray(entry.series_delta_permille)) {
        entry.series = entry.series_delta_permille.map((deltas) =>
          decodeDeltaPermille(deltas),
        );
      }
    });
  }
  state.weightsCache.set(dsId, payload);
  return payload;
}

async function ensureFactorsLoaded(dsId) {
  if (state.factorsCache.has(dsId)) return state.factorsCache.get(dsId);
  const meta = state.manifest.datasets[dsId];
  if (!meta || !meta.factors_file) {
    state.factorsCache.set(dsId, null);
    return null;
  }
  dom.loading.textContent = `Loading ${meta.short_label} factor series...`;
  dom.loading.classList.remove("hidden");
  const raw = await fetchJsonStrict(meta.factors_file);
  const scale = Number(raw.scale) || 10000;
  const decoded = {
    id: raw.id,
    model_type: raw.model_type || "equity_style",
    n_periods: raw.n_periods || 0,
    factors: Array.isArray(raw.factors)
      ? raw.factors.map((f) => ({
          id: f.id,
          label: f.label || f.id,
          values: decodeFactorBps(f.excess_bps, scale),
        }))
      : [],
  };
  state.factorsCache.set(dsId, decoded);
  return decoded;
}

function setReturnMode(nextMode) {
  state.returnMode = nextMode === "eprocess" ? "eprocess" : "wealth";
  dom.returnModeGroup.querySelectorAll("[data-return-mode]").forEach((btn) => {
    btn.setAttribute(
      "aria-checked",
      String(btn.getAttribute("data-return-mode") === state.returnMode),
    );
  });
  renderChart();
}

function setAllocMode(nextMode) {
  state.allocMode = nextMode === "euler" ? "euler" : "weights";
  state.hoverIndex = null;
  state.hoverEulerIdx = null;
  dom.tooltip.classList.add("hidden");
  if (dom.allocModeGroup) {
    dom.allocModeGroup.querySelectorAll("[data-alloc-mode]").forEach((btn) => {
      btn.setAttribute(
        "aria-checked",
        String(btn.getAttribute("data-alloc-mode") === state.allocMode),
      );
    });
  }
  if (state.view === "weights") {
    dom.interactionHint.textContent =
      state.allocMode === "euler"
        ? "Hover asset bars for causal Weight vs. signed Euler RC"
        : "Hover timeline to inspect portfolio weights";
    renderRegimePresets();
    renderAllocationLegend();
    renderChart();
    requestAnimationFrame(notifyParentHeight);
  }
}

async function setView(nextView) {
  state.view = nextView;
  state.hoverIndex = null;
  state.hoverFrontierId = null;
  state.hoverEulerIdx = null;
  state.hoverHeatmapCell = null;
  state.hoverHistBin = null;
  state.hoverShockBar = null;
  state.hoverFactorItem = null;
  dom.tooltip.classList.add("hidden");

  document.querySelectorAll("[data-view]").forEach((btn) => {
    btn.setAttribute(
      "aria-selected",
      String(btn.getAttribute("data-view") === nextView),
    );
  });

  const isTable = nextView === "table";
  const isWeights = nextView === "weights";
  const isQuantLab = nextView === "quant_lab";
  const isTimeSeries =
    nextView === "returns" ||
    nextView === "drawdown" ||
    nextView === "rolling_sharpe";

  dom.chartStage.classList.toggle("hidden", isTable);
  dom.strategyControls.classList.toggle(
    "hidden",
    isTable || isWeights || isQuantLab,
  );
  dom.returnModeGroup.classList.toggle("hidden", nextView !== "returns");
  dom.allocationControls.classList.toggle("hidden", !isWeights);
  dom.quantLabControls.classList.toggle("hidden", !isQuantLab);
  dom.tableStage.classList.toggle("hidden", !isTable);
  dom.resetZoomBtn.classList.toggle(
    "hidden",
    (!isTimeSeries &&
      !(isQuantLab && !isFullSpanQuantLabMode(state.quantLab.subMode))) ||
      state.zoomRange === null,
  );

  dom.interactionHint.textContent = isTable
    ? "Click any column header to sort · Hover E-Val for q(eBH)"
    : isWeights
      ? state.allocMode === "euler"
        ? "Hover asset bars for causal Weight vs. signed Euler RC"
        : "Hover timeline to inspect portfolio weights"
      : isQuantLab
        ? quantLabHintFor(state.quantLab.subMode)
        : isTimeSeries
          ? "Drag to zoom · Double-click to reset"
          : "Hover any bubble to inspect risk, DSR & E-Val";

  renderRegimePresets();

  if (isWeights) {
    const targetDs = state.dataset;
    try {
      await ensureWeightsLoaded(targetDs);
      if (state.dataset !== targetDs || state.view !== "weights") return;
      dom.loading.classList.add("hidden");
      renderAllocationLegend();
      renderChart();
    } catch (err) {
      if (state.dataset !== targetDs || state.view !== "weights") return;
      dom.loading.textContent = `Unable to load weights (${err.message}).`;
      dom.loading.classList.remove("hidden");
    }
  } else if (isTable) {
    renderTable();
  } else if (isQuantLab) {
    if (state.quantLab.subMode === "factors") {
      const targetDs = state.dataset;
      const seq = ++state.factorsLoadSeq;
      try {
        await ensureFactorsLoaded(targetDs);
        if (seq !== state.factorsLoadSeq || state.dataset !== targetDs || state.view !== "quant_lab") {
          return;
        }
        dom.loading.classList.add("hidden");
      } catch (err) {
        if (seq !== state.factorsLoadSeq || state.dataset !== targetDs || state.view !== "quant_lab") {
          return;
        }
        dom.loading.classList.add("hidden");
        state.factorsCache.set(targetDs, null);
        state.quantLab.lastFactors = {
          valid: false,
          reason: `Unable to load factor returns (${err.message}).`,
        };
      }
    }
    renderQuantLab(true);
  } else {
    renderChart();
  }
  requestAnimationFrame(notifyParentHeight);
}

async function setBps(nextBps) {
  const seq = ++state.loadSeq;
  const targetDs = state.dataset;
  state.bps = nextBps;
  state.hoverIndex = null;
  state.hoverFrontierId = null;
  state.hoverEulerIdx = null;
  state.hoverHeatmapCell = null;
  state.hoverHistBin = null;
  state.hoverShockBar = null;
  state.hoverFactorItem = null;
  state.quantLab.bootCacheKey = null;
  state.quantLab.corrPboCacheKey = null;
  state.quantLab.wfCacheKey = null;
  state.quantLab.shocksCacheKey = null;
  state.quantLab.factorsCacheKey = null;
  dom.tooltip.classList.add("hidden");

  document.querySelectorAll("[data-bps]").forEach((btn) => {
    btn.setAttribute(
      "aria-checked",
      String(btn.getAttribute("data-bps") === nextBps),
    );
  });

  try {
    await ensureDatasetLoaded(targetDs, nextBps);
    if (seq !== state.loadSeq) return;
    dom.loading.classList.add("hidden");
    updateDatasetMetaAndKpis();
    if (state.view === "table") {
      renderTable();
    } else if (state.view === "quant_lab") {
      renderQuantLab(false);
    } else {
      renderChart();
    }
  } catch (err) {
    if (seq !== state.loadSeq) return;
    dom.loading.textContent = `Unable to load ${nextBps} bps data (${err.message}).`;
    dom.loading.classList.remove("hidden");
  }
}

async function setDataset(nextDs) {
  const seq = ++state.loadSeq;
  const targetBps = state.bps;
  state.dataset = nextDs;
  state.zoomRange = null;
  state.activeRegime = "full";
  state.hoverIndex = null;
  state.hoverFrontierId = null;
  state.hoverEulerIdx = null;
  state.hoverHeatmapCell = null;
  state.hoverHistBin = null;
  state.hoverShockBar = null;
  state.hoverFactorItem = null;
  state.quantLab.bootCacheKey = null;
  state.quantLab.corrPboCacheKey = null;
  state.quantLab.wfCacheKey = null;
  state.quantLab.shocksCacheKey = null;
  state.quantLab.factorsCacheKey = null;
  dom.tooltip.classList.add("hidden");
  dom.resetZoomBtn.classList.add("hidden");

  document.querySelectorAll("[data-dataset]").forEach((btn) => {
    btn.setAttribute(
      "aria-selected",
      String(btn.getAttribute("data-dataset") === nextDs),
    );
  });

  try {
    await ensureDatasetLoaded(nextDs, targetBps);
    if (seq !== state.loadSeq) return;
    if (state.view === "weights") {
      await ensureWeightsLoaded(nextDs);
      if (seq !== state.loadSeq) return;
      renderAllocationLegend();
    } else if (state.view === "quant_lab" && state.quantLab.subMode === "factors") {
      await ensureFactorsLoaded(nextDs);
      if (seq !== state.loadSeq) return;
    }
    dom.loading.classList.add("hidden");
    updateDatasetMetaAndKpis();
    renderRegimePresets();
    renderChips();
    if (state.view === "table") {
      renderTable();
    } else if (state.view === "quant_lab") {
      renderQuantLab(true);
    } else {
      renderChart();
    }
    requestAnimationFrame(notifyParentHeight);
  } catch (err) {
    if (seq !== state.loadSeq) return;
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

  dom.returnModeGroup.querySelectorAll("[data-return-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      setReturnMode(btn.getAttribute("data-return-mode"));
    });
  });

  if (dom.allocModeGroup) {
    dom.allocModeGroup.querySelectorAll("[data-alloc-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        setAllocMode(btn.getAttribute("data-alloc-mode"));
      });
    });
  }

  document.querySelectorAll(".preset-btn[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const preset = btn.getAttribute("data-preset");
      if (state.manifest && state.manifest.presets[preset]) {
        state.activePreset = preset;
        state.visible = new Set(state.manifest.presets[preset]);
        state.quantLab.corrPboCacheKey = null;
        state.quantLab.shocksCacheKey = null;
        renderChips();
        renderChart();
      }
    });
  });

  dom.allocationSelect.addEventListener("change", () => {
    state.allocStrategy = dom.allocationSelect.value;
    state.hoverEulerIdx = null;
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

  if (dom.shareLinkBtn) {
    dom.shareLinkBtn.addEventListener("click", () => {
      copyShareUrl();
    });
  }

  dom.resetZoomBtn.addEventListener("click", () => {
    state.zoomRange = null;
    state.activeRegime = "full";
    state.quantLab.bootCacheKey = null;
    state.quantLab.corrPboCacheKey = null;
    state.quantLab.factorsCacheKey = null;
    dom.resetZoomBtn.classList.add("hidden");
    renderRegimePresets();
    if (state.view === "quant_lab") {
      renderQuantLab(false);
    } else {
      renderChart();
    }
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

    if (state.view === "weights" && state.allocMode === "euler") {
      const hit =
        state.eulerRows.find((r) => y >= r.yTop && y <= r.yBottom) || null;
      const nextIdx = hit ? hit.idx : null;
      if (nextIdx !== state.hoverEulerIdx) {
        state.hoverEulerIdx = nextIdx;
        renderChart();
      }
      updateEulerTooltip(hit, evt.clientX, evt.clientY);
      return;
    }

    if (state.view === "quant_lab" && state.quantLab.subMode === "corr_pbo") {
      let nextCell = null;
      let nextBin = null;
      const hit = state.corrPboHit;
      if (hit && hit.heatmap) {
        const hm = hit.heatmap;
        if (
          x >= hm.x &&
          x < hm.x + hm.size &&
          y >= hm.y &&
          y < hm.y + hm.size
        ) {
          const c = Math.min(hm.m - 1, Math.max(0, Math.floor((x - hm.x) / hm.cellSize)));
          const r = Math.min(hm.m - 1, Math.max(0, Math.floor((y - hm.y) / hm.cellSize)));
          nextCell = { r, c };
        }
      }
      if (!nextCell && hit && Array.isArray(hit.histBars)) {
        const foundBar = hit.histBars.find(
          (b) => x >= b.x && x < b.x + b.w && y >= b.y && y <= b.y + b.h,
        );
        if (foundBar) nextBin = foundBar.idx;
      }

      const cellChanged =
        (nextCell?.r ?? -1) !== (state.hoverHeatmapCell?.r ?? -1) ||
        (nextCell?.c ?? -1) !== (state.hoverHeatmapCell?.c ?? -1);
      const binChanged = nextBin !== state.hoverHistBin;
      if (cellChanged || binChanged) {
        state.hoverHeatmapCell = nextCell;
        state.hoverHistBin = nextBin;
        renderChart();
      }
      updateCorrPboTooltip(evt.clientX, evt.clientY);
      return;
    }

    if (state.view === "quant_lab" && state.quantLab.subMode === "shocks") {
      const hitBar =
        state.shockHitBars.find(
          (b) => x >= b.x && x < b.x + b.w && y >= b.y && y <= b.y + b.h,
        ) || null;
      const barChanged =
        (hitBar?.regIdx ?? -1) !== (state.hoverShockBar?.regIdx ?? -1) ||
        (hitBar?.stratIdx ?? -1) !== (state.hoverShockBar?.stratIdx ?? -1);
      if (barChanged) {
        state.hoverShockBar = hitBar;
        renderChart();
      }
      updateShockTooltip(evt.clientX, evt.clientY);
      return;
    }

    if (state.view === "quant_lab" && state.quantLab.subMode === "factors") {
      let nextItem = null;
      const fh = state.factorHit;
      if (fh) {
        if (Array.isArray(fh.waterfallBars)) {
          nextItem =
            fh.waterfallBars.find(
              (b) => x >= b.x && x < b.x + b.w && y >= b.y && y <= b.y + b.h,
            ) || null;
        }
        if (!nextItem && Array.isArray(fh.betaRows)) {
          nextItem =
            fh.betaRows.find(
              (r) => x >= r.x && x < r.x + r.w && y >= r.y && y <= r.y + r.h,
            ) || null;
        }
      }
      const changed =
        (nextItem?.panel ?? "") !== (state.hoverFactorItem?.panel ?? "") ||
        (nextItem?.idx ?? -1) !== (state.hoverFactorItem?.idx ?? -1);
      if (changed) {
        state.hoverFactorItem = nextItem;
        renderChart();
      }
      updateFactorTooltip(evt.clientX, evt.clientY);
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
    } else if (state.view === "quant_lab") {
      updateQuantLabTooltip(evt.clientX, evt.clientY);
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
        state.quantLab.bootCacheKey = null;
        state.quantLab.corrPboCacheKey = null;
        state.quantLab.factorsCacheKey = null;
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
      state.quantLab.bootCacheKey = null;
      state.quantLab.corrPboCacheKey = null;
      state.quantLab.factorsCacheKey = null;
      dom.resetZoomBtn.classList.add("hidden");
      renderRegimePresets();
      if (state.view === "quant_lab") {
        renderQuantLab(false);
      } else {
        renderChart();
      }
    }
  });

  dom.canvas.addEventListener("pointerleave", () => {
    if (state.dragStartX !== null) return;
    state.hoverIndex = null;
    state.hoverFrontierId = null;
    state.hoverEulerIdx = null;
    state.hoverHeatmapCell = null;
    state.hoverHistBin = null;
    state.hoverShockBar = null;
    state.hoverFactorItem = null;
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

    bindQuantLabEvents(state.quantLab, {
      dom,
      manifest: state.manifest,
      onUpdate: (rebuild) => renderQuantLab(rebuild),
    });

    const initialView = applySanitizedUrlParams(params);
    const regimeParam = params.get("regime");

    renderManifestControls();
    // Sync toggle button aria states for URL-restored returnMode and allocMode
    dom.returnModeGroup.querySelectorAll("[data-return-mode]").forEach((btn) => {
      btn.setAttribute(
        "aria-checked",
        String(btn.getAttribute("data-return-mode") === state.returnMode),
      );
    });
    if (dom.allocModeGroup) {
      dom.allocModeGroup.querySelectorAll("[data-alloc-mode]").forEach((btn) => {
        btn.setAttribute(
          "aria-checked",
          String(btn.getAttribute("data-alloc-mode") === state.allocMode),
        );
      });
    }

    await setDataset(state.dataset);
    await setView(initialView);

    if (
      regimeParam &&
      regimeParam !== "full" &&
      !(initialView === "quant_lab" && isFullSpanQuantLabMode(state.quantLab.subMode))
    ) {
      const ds = getCurrentDataset();
      const matched =
        ds && Array.isArray(ds.regime_presets)
          ? ds.regime_presets.find((r) => r.id === regimeParam)
          : null;
      if (matched) {
        applyRegimePreset(matched);
      }
    }

    notifyParentHeight();
  } catch (err) {
    dom.loading.textContent = `Unable to load backtest data (${err.message}).`;
  }
}

init();
