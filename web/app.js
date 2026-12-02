"use strict";

(() => {
  const DATA_URL = "./data/backtest_explorer.json";

  // Accessible, theme-aware strategy palettes (no purple-on-dark cliché)
  const PALETTE_DARK = {
    equal_weight: "#e2e8f0",
    ftl_best_asset: "#f59e0b",
    ftl_simplex_bcrp: "#fbbf24",
    simplex_ftrl_entropic: "#38bdf8",
    simplex_ftrl_euclidean: "#22d3ee",
    exponentiated_gradient: "#60a5fa",
    ftrl_opg: "#f472b6",
    ftrl_rda: "#fb7185",
    ftrl_xiao_rda: "#a3e635",
    ftrl_fobos: "#facc15",
    risk_managed_eg: "#34d399",
    risk_managed_ftrl_entropic: "#10b981",
    epsilon_greedy_0_1: "#f87171",
    "epsilon_greedy_0.1": "#f87171",
  };

  const PALETTE_LIGHT = {
    equal_weight: "#1e293b",
    ftl_best_asset: "#b45309",
    ftl_simplex_bcrp: "#d97706",
    simplex_ftrl_entropic: "#0284c7",
    simplex_ftrl_euclidean: "#0891b2",
    exponentiated_gradient: "#2563eb",
    ftrl_opg: "#be185d",
    ftrl_rda: "#e11d48",
    ftrl_xiao_rda: "#4d7c0f",
    ftrl_fobos: "#c2410c",
    risk_managed_eg: "#059669",
    risk_managed_ftrl_entropic: "#047857",
    "epsilon_greedy_0.1": "#dc2626",
  };

  const PRESETS = {
    featured: [
      "equal_weight",
      "ftl_simplex_bcrp",
      "exponentiated_gradient",
      "simplex_ftrl_euclidean",
      "ftrl_opg",
      "ftrl_rda",
      "risk_managed_eg",
      "epsilon_greedy_0.1",
    ],
    all: [
      "equal_weight",
      "ftl_best_asset",
      "ftl_simplex_bcrp",
      "simplex_ftrl_entropic",
      "simplex_ftrl_euclidean",
      "exponentiated_gradient",
      "ftrl_opg",
      "ftrl_rda",
      "ftrl_xiao_rda",
      "ftrl_fobos",
      "risk_managed_eg",
      "risk_managed_ftrl_entropic",
      "epsilon_greedy_0.1",
    ],
    risk: [
      "equal_weight",
      "exponentiated_gradient",
      "risk_managed_eg",
      "risk_managed_ftrl_entropic",
      "ftl_best_asset",
      "epsilon_greedy_0.1",
    ],
    oco: [
      "equal_weight",
      "ftl_simplex_bcrp",
      "exponentiated_gradient",
      "simplex_ftrl_entropic",
      "simplex_ftrl_euclidean",
    ],
    ftrl: [
      "equal_weight",
      "ftrl_opg",
      "ftrl_rda",
      "ftrl_xiao_rda",
      "ftrl_fobos",
    ],
  };

  const state = {
    data: null,
    dataset: "big",
    view: "returns",
    theme: "dark",
    isEmbed: false,
    activePreset: "featured",
    visible: new Set(PRESETS.featured),
    highlighted: null,
    hoverIndex: null,
    hoverFrontierId: null,
    zoomRange: null, // [startIdx, endIdx]
    dragStartX: null,
    dragCurrentX: null,
    sortKey: "sharpe_ratio",
    sortAsc: false,
    drawdownCache: new Map(),
    frontierPoints: [],
    plotBox: null,
  };

  const dom = {
    root: document.getElementById("app-root"),
    themeToggle: document.getElementById("theme-toggle"),
    themeToggleLabel: document.getElementById("theme-toggle-label"),
    datasetWindow: document.getElementById("dataset-window"),
    datasetTickers: document.getElementById("dataset-tickers"),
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

  function applyTheme(nextTheme) {
    const clean = nextTheme === "light" ? "light" : "dark";
    state.theme = clean;
    document.documentElement.setAttribute("data-theme", clean);
    document.documentElement.style.colorScheme = clean;
    if (dom.themeToggleLabel) {
      dom.themeToggleLabel.textContent =
        clean === "dark" ? "Light Mode" : "Dark Mode";
    }
    if (state.data) {
      renderChips();
      renderChart();
    }
  }

  function notifyParentHeight() {
    if (!state.isEmbed || window.parent === window) {
      return;
    }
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

  function getCurrentDataset() {
    return state.data ? state.data.datasets[state.dataset] : null;
  }

  function getDrawdownSeries(dsId, strategyId) {
    const key = `${dsId}:${strategyId}`;
    if (state.drawdownCache.has(key)) {
      return state.drawdownCache.get(key);
    }
    const raw = state.data.datasets[dsId].traces[strategyId] || [];
    let peak = 1.0;
    const dd = new Array(raw.length);
    for (let i = 0; i < raw.length; i += 1) {
      const wealth = 1.0 + raw[i];
      if (wealth > peak) {
        peak = wealth;
      }
      dd[i] = peak > 0 ? wealth / peak - 1.0 : -1.0;
    }
    state.drawdownCache.set(key, dd);
    return dd;
  }

  function updateDatasetMetaAndKpis() {
    const ds = getCurrentDataset();
    if (!ds) return;

    dom.datasetWindow.textContent = `${ds.start_date} → ${ds.end_date} · ${ds.n_periods} trading days · ${ds.cost_bps} bps cost`;
    const tickerPreview =
      ds.tickers.length <= 6
        ? ds.tickers.join(", ")
        : `${ds.tickers.slice(0, 6).join(", ")} +${ds.tickers.length - 6} more`;
    dom.datasetTickers.textContent = tickerPreview;
    dom.datasetTickers.title = ds.tickers.join(", ");

    const bestRet = [...ds.strategies].sort(
      (a, b) => b.cumulative_return - a.cumulative_return,
    )[0];
    const bestSharpe = [...ds.strategies].sort(
      (a, b) => b.sharpe_ratio - a.sharpe_ratio,
    )[0];
    const ew = ds.strategies.find((s) => s.id === "equal_weight");
    const rm = ds.strategies.find((s) => s.id === "risk_managed_eg");

    dom.kpiBestReturn.textContent = fmtPct(bestRet.cumulative_return, 1, true);
    dom.kpiBestReturn.className = `kpi-value ${
      bestRet.cumulative_return >= 0 ? "is-positive" : "is-negative"
    }`;
    dom.kpiBestReturnSub.textContent = bestRet.label;

    dom.kpiBestSharpe.textContent = fmtNum(bestSharpe.sharpe_ratio, 2);
    dom.kpiBestSharpe.className = `kpi-value ${
      bestSharpe.sharpe_ratio >= 0 ? "is-positive" : "is-negative"
    }`;
    dom.kpiBestSharpeSub.textContent = `${bestSharpe.label} (EW ${fmtNum(
      ew ? ew.sharpe_ratio : 0,
      2,
    )})`;

    if (rm && ew) {
      dom.kpiRiskDd.textContent = `-${(rm.max_drawdown * 100).toFixed(1)}%`;
      dom.kpiRiskDd.className = "kpi-value is-positive";
      dom.kpiRiskDdSub.textContent = `vs EW -${(ew.max_drawdown * 100).toFixed(
        1,
      )}% (15% vol target)`;
    }

    dom.kpiMcMedian.textContent = fmtPct(ds.mc_median_return, 1, true);
    dom.kpiMcMedian.className = `kpi-value ${
      ds.mc_median_return >= 0 ? "is-positive" : "is-negative"
    }`;
    dom.kpiMcMedianSub.textContent = `${ds.mc_trials} random trials · ${ds.cost_bps} bps`;
  }

  function renderChips() {
    const ds = getCurrentDataset();
    if (!ds) return;
    dom.strategyChips.innerHTML = "";

    document.querySelectorAll(".preset-btn").forEach((btn) => {
      btn.classList.toggle(
        "is-active",
        btn.getAttribute("data-preset") === state.activePreset,
      );
    });

    ds.strategies.forEach((s) => {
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
          if (state.visible.size > 1) {
            state.visible.delete(s.id);
          }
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

  function renderTable() {
    const ds = getCurrentDataset();
    if (!ds) return;

    const sorted = [...ds.strategies].sort((a, b) => {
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
        <td class="num val-neg">-${(s.max_drawdown * 100).toFixed(2)}%</td>
        <td class="num">${(s.mean_daily_turnover * 100).toFixed(2)}%</td>
        <td class="num">${dragPp.toFixed(2)}pp</td>
        <td class="num">${fmtNum(s.paired_p_value_vs_ew, 3)}</td>
        <td class="num">${fmtNum(s.mc_random_p_value, 3)}</td>
      `;
      dom.metricsTbody.appendChild(tr);
    });
  }

  function niceTicks(minVal, maxVal, targetCount = 5) {
    if (!Number.isFinite(minVal) || !Number.isFinite(maxVal)) {
      return [0, 1];
    }
    if (Math.abs(maxVal - minVal) < 1e-9) {
      return [minVal - 1, minVal, minVal + 1];
    }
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

  function renderTimeSeries(ctx, width, height, ds) {
    const isDrawdown = state.view === "drawdown";
    const dates = ds.dates;
    const n = dates.length;
    const [startIdx, endIdx] = state.zoomRange
      ? [
          Math.max(0, state.zoomRange[0]),
          Math.min(n - 1, state.zoomRange[1]),
        ]
      : [0, n - 1];
    const span = Math.max(1, endIdx - startIdx);

    const pad = { top: 20, right: 24, bottom: 34, left: 60 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;
    state.plotBox = { pad, plotW, plotH, startIdx, endIdx };

    const visibleStrats = ds.strategies.filter((s) => state.visible.has(s.id));
    let yMin = Infinity;
    let yMax = -Infinity;

    visibleStrats.forEach((s) => {
      const series = isDrawdown
        ? getDrawdownSeries(ds.id, s.id)
        : ds.traces[s.id];
      for (let i = startIdx; i <= endIdx; i += 1) {
        const v = series[i] * 100;
        if (v < yMin) yMin = v;
        if (v > yMax) yMax = v;
      }
    });

    if (isDrawdown) {
      yMax = 2;
      yMin = Math.min(yMin - 4, -20);
    } else {
      const mcPct = ds.mc_median_return * 100;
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
    const yOf = (valPct) =>
      pad.top + ((domainMax - valPct) / (domainMax - domainMin)) * plotH;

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

    // Horizontal gridlines & Y ticks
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
      ctx.fillText(`${t > 0 ? "+" : ""}${Math.round(t)}%`, pad.left - 8, y);
    });

    // X ticks (date markers) with edge-safe alignment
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

    // Reference line: MC median (returns) or -15% circuit breaker (drawdown)
    const refVal = isDrawdown ? -15 : ds.mc_median_return * 100;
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
        ? "Circuit-Breaker Trigger (-15%)"
        : `MC Random Median (${fmtPct(ds.mc_median_return, 1, true)})`;
      ctx.font = `600 10.5px ${cssVar("--font-mono")}`;
      ctx.fillStyle = isDrawdown ? getColor("risk_managed_eg") : axisText;
      ctx.textAlign = "right";
      ctx.textBaseline = "bottom";
      ctx.fillText(refLabel, pad.left + plotW - 6, refY - 4);
      ctx.restore();
    }

    // Shaded protection area for Risk-Managed EG in Drawdown mode
    if (isDrawdown && state.visible.has("risk_managed_eg")) {
      const ddRm = getDrawdownSeries(ds.id, "risk_managed_eg");
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(xOf(startIdx), yOf(0));
      for (let i = startIdx; i <= endIdx; i += 1) {
        ctx.lineTo(xOf(i), yOf(ddRm[i] * 100));
      }
      ctx.lineTo(xOf(endIdx), yOf(0));
      ctx.closePath();
      ctx.fillStyle = getColor("risk_managed_eg");
      ctx.globalAlpha = state.theme === "light" ? 0.13 : 0.14;
      ctx.fill();
      ctx.restore();
    }

    // Clip to plot area before drawing lines
    ctx.save();
    ctx.beginPath();
    ctx.rect(pad.left, pad.top, plotW, plotH);
    ctx.clip();

    visibleStrats.forEach((s) => {
      const series = isDrawdown
        ? getDrawdownSeries(ds.id, s.id)
        : ds.traces[s.id];
      const isHighlighted = state.highlighted === s.id;
      const isDimmed = state.highlighted !== null && !isHighlighted;

      ctx.save();
      ctx.strokeStyle = getColor(s.id);
      ctx.lineWidth = isHighlighted ? 2.9 : s.id === "risk_managed_eg" || s.id === "equal_weight" ? 2.1 : 1.75;
      ctx.globalAlpha = isDimmed ? 0.18 : 0.96;
      if (s.dashed) {
        ctx.setLineDash([6, 4]);
      }
      ctx.lineJoin = "round";
      ctx.lineCap = "round";
      ctx.beginPath();
      for (let i = startIdx; i <= endIdx; i += 1) {
        const px = xOf(i);
        const py = yOf(series[i] * 100);
        if (i === startIdx) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.restore();
    });

    // Brush-zoom selection box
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

    // Vertical hover crosshair + markers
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
        const series = isDrawdown
          ? getDrawdownSeries(ds.id, s.id)
          : ds.traces[s.id];
        const py = yOf(series[state.hoverIndex] * 100);
        ctx.beginPath();
        ctx.arc(hx, py, 3.6, 0, Math.PI * 2);
        ctx.fillStyle = getColor(s.id);
        ctx.fill();
        ctx.strokeStyle = cssVar("--bg-canvas");
        ctx.lineWidth = 1.4;
        ctx.stroke();
      });
      ctx.restore();
    }
  }

  function renderFrontier(ctx, width, height, ds) {
    const pad = { top: 24, right: 28, bottom: 42, left: 62 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    const strats = ds.strategies.filter((s) => state.visible.has(s.id));
    const allVols = ds.strategies.map((s) => s.annualized_volatility * 100);
    const allCagrs = ds.strategies.map((s) => s.cagr * 100);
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

    // Gridlines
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

    // Axis titles
    ctx.fillStyle = axisText;
    ctx.font = `500 10.5px ${cssVar("--font-sans")}`;
    ctx.textAlign = "center";
    ctx.fillText("Annualized Volatility (%)", pad.left + plotW / 2, height - 12);

    ctx.save();
    ctx.translate(14, pad.top + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText("CAGR (%)", 0, 0);
    ctx.restore();

    // Iso-Sharpe rays + 15% vol target line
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

    if (15 >= dXMin && 15 <= dXMax) {
      const vx = xOf(15);
      ctx.strokeStyle = getColor("risk_managed_eg");
      ctx.globalAlpha = 0.65;
      ctx.lineWidth = 1.2;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(vx, pad.top);
      ctx.lineTo(vx, pad.top + plotH);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = getColor("risk_managed_eg");
      ctx.font = `600 10px ${cssVar("--font-mono")}`;
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      ctx.fillText("15% Vol Target", vx + 5, pad.top + 6);
    }
    ctx.restore();

    // Scatter points (draw dots first, then collision-free labels on top)
    state.frontierPoints = [];
    strats.forEach((s) => {
      const px = xOf(s.annualized_volatility * 100);
      const py = yOf(s.cagr * 100);
      const radius = 5.5 + Math.sqrt(s.max_drawdown * 100) * 1.1;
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
      ctx.lineWidth = isHovered ? 2.4 : 1.6;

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

    // Greedy collision-free label placement prioritizing hovered & key anchors
    const placedBoxes = [];
    const overlaps = (a, b) =>
      !(
        a.x + a.w + 4 < b.x ||
        b.x + b.w + 4 < a.x ||
        a.y + a.h + 2 < b.y ||
        b.y + b.h + 2 < a.y
      );
    const orderedForLabels = [...state.frontierPoints].sort(
      (a, b) => Number(b.isHovered) - Number(a.isHovered),
    );

    orderedForLabels.forEach(({ s, px, py, radius, isHovered, isDimmed }) => {
      if (!isHovered && !s.featured) return;
      ctx.save();
      ctx.font = `${isHovered ? "600" : "500"} 10.5px ${cssVar("--font-sans")}`;
      const textW = ctx.measureText(s.short_label).width;
      const textH = 13;
      const gap = radius + 6;

      const candidates = [
        { x: px + gap, y: py - textH / 2, align: "left" },
        { x: px - gap - textW, y: py - textH / 2, align: "left" },
        { x: px - textW / 2, y: py - gap - textH, align: "left" },
        { x: px - textW / 2, y: py + gap, align: "left" },
        { x: px + gap, y: py - gap - textH * 0.7, align: "left" },
        { x: px - gap - textW, y: py + gap * 0.6, align: "left" },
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
    if (!ds || state.view === "table") return;
    const { ctx, width, height } = setupCanvas();
    ctx.clearRect(0, 0, width, height);

    if (state.view === "frontier") {
      renderFrontier(ctx, width, height, ds);
    } else {
      renderTimeSeries(ctx, width, height, ds);
    }
  }

  function updateTimeSeriesTooltip(clientX, clientY) {
    const ds = getCurrentDataset();
    if (!ds || !state.plotBox || state.hoverIndex === null) {
      dom.tooltip.classList.add("hidden");
      return;
    }

    const isDrawdown = state.view === "drawdown";
    const date = ds.dates[state.hoverIndex];
    const ewSeries = isDrawdown
      ? getDrawdownSeries(ds.id, "equal_weight")
      : ds.traces.equal_weight;
    const ewVal = ewSeries[state.hoverIndex];

    const rows = ds.strategies
      .filter((s) => state.visible.has(s.id))
      .map((s) => {
        const series = isDrawdown
          ? getDrawdownSeries(ds.id, s.id)
          : ds.traces[s.id];
        return { s, val: series[state.hoverIndex] };
      })
      .sort((a, b) => b.val - a.val);

    const htmlRows = rows
      .map(({ s, val }) => {
        const formatted = isDrawdown
          ? `${(val * 100).toFixed(1)}%`
          : fmtPct(val, 1, true);
        const diff =
          !isDrawdown && s.id !== "equal_weight"
            ? ` (${fmtPct(val - ewVal, 1, true)} vs EW)`
            : "";
        return `
          <div class="tooltip-row">
            <span class="tooltip-name">
              <span class="chip-swatch${s.dashed ? " is-dashed" : ""}" style="background:${getColor(
                s.id,
              )}"></span>
              <span>${s.short_label}</span>
            </span>
            <span class="tooltip-val">${formatted}${
              rows.length <= 6 ? `<span class="tooltip-sub">${diff}</span>` : ""
            }</span>
          </div>
        `;
      })
      .join("");

    dom.tooltip.innerHTML = `
      <div class="tooltip-header">
        <span>${date}</span>
        <span class="tooltip-sub">${
          isDrawdown ? "Underwater Drawdown" : "Cumulative Net"
        }</span>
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
        <div class="tooltip-row"><span class="tooltip-name">Sharpe / Sortino</span><span class="tooltip-val">${fmtNum(s.sharpe_ratio, 2)} / ${fmtNum(s.sortino_ratio, 2)}</span></div>
        <div class="tooltip-row"><span class="tooltip-name">Max Drawdown</span><span class="tooltip-val">-${(s.max_drawdown * 100).toFixed(2)}%</span></div>
        <div class="tooltip-row"><span class="tooltip-name">95% VaR / CVaR</span><span class="tooltip-val">${(s.var_95 * 100).toFixed(2)}% / ${(s.cvar_95 * 100).toFixed(2)}%</span></div>
        <div class="tooltip-row"><span class="tooltip-name">Turnover / Drag</span><span class="tooltip-val">${(s.mean_daily_turnover * 100).toFixed(2)}%/d · -${(s.total_cost_drag * 100).toFixed(1)}pp</span></div>
        <div class="tooltip-row"><span class="tooltip-name">p(EW) / p(MC)</span><span class="tooltip-val">${fmtNum(s.paired_p_value_vs_ew, 3)} / ${fmtNum(s.mc_random_p_value, 3)}</span></div>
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

  function setView(nextView) {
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
    const isTimeSeries = nextView === "returns" || nextView === "drawdown";
    dom.chartStage.classList.toggle("hidden", isTable);
    dom.strategyControls.classList.toggle("hidden", isTable);
    dom.tableStage.classList.toggle("hidden", !isTable);
    dom.resetZoomBtn.classList.toggle(
      "hidden",
      !isTimeSeries || state.zoomRange === null,
    );
    dom.interactionHint.textContent = isTable
      ? "Click any column header to sort strategies"
      : isTimeSeries
        ? "Drag on chart to zoom · Double-click to reset"
        : "Hover any bubble to inspect risk & significance metrics";

    if (isTable) {
      renderTable();
    } else {
      renderChart();
    }
    requestAnimationFrame(notifyParentHeight);
  }

  function setDataset(nextDs) {
    state.dataset = nextDs;
    state.zoomRange = null;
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

    updateDatasetMetaAndKpis();
    renderChips();
    if (state.view === "table") {
      renderTable();
    } else {
      renderChart();
    }
    requestAnimationFrame(notifyParentHeight);
  }

  function bindEvents() {
    document.querySelectorAll("[data-dataset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        setDataset(btn.getAttribute("data-dataset"));
      });
    });

    document.querySelectorAll("[data-view]").forEach((btn) => {
      btn.addEventListener("click", () => {
        setView(btn.getAttribute("data-view"));
      });
    });

    document.querySelectorAll("[data-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const preset = btn.getAttribute("data-preset");
        if (PRESETS[preset]) {
          state.activePreset = preset;
          state.visible = new Set(PRESETS[preset]);
          renderChips();
          renderChart();
        }
      });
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
      dom.resetZoomBtn.classList.add("hidden");
      renderChart();
    });

    // Canvas hover + drag-to-zoom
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
      updateTimeSeriesTooltip(evt.clientX, evt.clientY);
    });

    dom.canvas.addEventListener("pointerdown", (evt) => {
      if (
        (state.view !== "returns" && state.view !== "drawdown") ||
        !state.plotBox
      ) {
        return;
      }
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
          dom.resetZoomBtn.classList.remove("hidden");
        }
      }
      renderChart();
    });

    dom.canvas.addEventListener("dblclick", () => {
      if (state.zoomRange !== null) {
        state.zoomRange = null;
        dom.resetZoomBtn.classList.add("hidden");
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

    // Listen for live theme updates from parent portfolio iframe host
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
    if (state.isEmbed) {
      document.body.classList.add("is-embed");
    }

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

    const dsParam = params.get("dataset");
    if (dsParam === "increasing" || dsParam === "mixed" || dsParam === "big") {
      state.dataset = dsParam;
    }

    bindEvents();

    try {
      const res = await fetch(DATA_URL);
      if (!res.ok) {
        throw new Error(`HTTP ${res.status} fetching ${DATA_URL}`);
      }
      state.data = await res.json();
      dom.loading.classList.add("hidden");
      setDataset(state.dataset);
      setView("returns");
      notifyParentHeight();
    } catch (err) {
      dom.loading.textContent = `Unable to load backtest data (${err.message}).`;
    }
  }

  init();
})();
