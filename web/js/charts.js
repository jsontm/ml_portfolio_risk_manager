/**
 * Canvas2D chart renderers and accessible theme-aware palettes for all
 * explorer views: Return (Wealth & Numeraire Alpha E-Process), Drawdown,
 * 63d Rolling Sharpe, Weekly Allocation, Risk-Return Frontier, Custom Blend
 * Composer, and Stationary Block-Bootstrap Stress Fan.
 */

import { fmtEVal, fmtPct, niceLogTicks, niceTicks } from "./math.js";

// Accessible, theme-aware strategy palettes across all strategies
export const PALETTE_DARK = {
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
  block_ram: "#38ef7d",
  online_erc: "#34d399",
  online_schur: "#fcd34d",
  tsmom_vol_scaled: "#06b6d4",
  ls_tsmom: "#d946ef",
  bocpd_schur: "#eab308",
  adahedge_meta: "#e879f9",
  fixed_share_adahedge: "#c084fc",
  contextual_meta: "#84cc16",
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

export const PALETTE_LIGHT = {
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
  block_ram: "#15803d",
  online_erc: "#059669",
  online_schur: "#92400e",
  tsmom_vol_scaled: "#0e7490",
  ls_tsmom: "#a21caf",
  bocpd_schur: "#ca8a04",
  adahedge_meta: "#a21caf",
  fixed_share_adahedge: "#7e22ce",
  contextual_meta: "#4d7c0f",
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

export const ALLOC_BANDS_DARK = [
  "#60a5fa",
  "#34d399",
  "#fbbf24",
  "#f472b6",
  "#22d3ee",
  "#fb923c",
  "#94a3b8",
  "#334155",
];

export const ALLOC_BANDS_LIGHT = [
  "#2563eb",
  "#059669",
  "#d97706",
  "#db2777",
  "#0891b2",
  "#ea580c",
  "#64748b",
  "#cbd5e1",
];

export function getStrategyColor(strategyId, theme) {
  const palette = theme === "light" ? PALETTE_LIGHT : PALETTE_DARK;
  return palette[strategyId] || "#7ab3ff";
}

export function getAllocBandColor(index, label, theme) {
  const colors = theme === "light" ? ALLOC_BANDS_LIGHT : ALLOC_BANDS_DARK;
  if (label === "Cash") return colors[7];
  if (label === "Other") return colors[6];
  return colors[index % 6];
}

export function cssVar(name) {
  return getComputedStyle(document.documentElement)
    .getPropertyValue(name)
    .trim();
}

export function setupCanvas(chartStage, canvas) {
  const rect = chartStage.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const width = Math.max(300, Math.floor(rect.width));
  const height = Math.max(240, Math.floor(rect.height));
  canvas.width = Math.floor(width * dpr);
  canvas.height = Math.floor(height * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, width, height };
}

function gridColors(theme) {
  return {
    grid:
      theme === "light"
        ? "rgba(16, 22, 34, 0.08)"
        : "rgba(255, 255, 255, 0.07)",
    zero:
      theme === "light"
        ? "rgba(16, 22, 34, 0.28)"
        : "rgba(255, 255, 255, 0.25)",
    axisText: cssVar("--text-muted"),
  };
}

/**
 * Trace a polyline onto Canvas2D using exact min-max pixel-bucket downsampling
 * whenever the plotted index span exceeds ``2 * plotW`` points. Preserves every
 * intraday peak/trough pixel-for-pixel while bounding canvas segments at <=2/px
 * for smooth 60fps hover scrubbing on 20-year (5,000+ day) histories.
 */
function traceSeriesPath(
  ctx,
  series,
  startIdx,
  endIdx,
  xOf,
  yOf,
  scaleMult,
  plotW,
  continueFromCurrent = false,
) {
  const count = endIdx - startIdx + 1;
  if (count <= 0) return;

  let started = continueFromCurrent;
  const emit = (idx, raw) => {
    const px = xOf(idx);
    const py = yOf(raw * scaleMult);
    if (!started) {
      ctx.moveTo(px, py);
      started = true;
    } else {
      ctx.lineTo(px, py);
    }
  };

  if (count <= Math.max(2, Math.floor(plotW) * 2)) {
    for (let i = startIdx; i <= endIdx; i += 1) {
      const raw = series[i];
      if (!Number.isFinite(raw)) continue;
      emit(i, raw);
    }
    return;
  }

  const nBuckets = Math.max(1, Math.floor(plotW));
  const step = count / nBuckets;
  for (let b = 0; b < nBuckets; b += 1) {
    const bStart = startIdx + Math.floor(b * step);
    const bEnd =
      b === nBuckets - 1
        ? endIdx
        : Math.min(endIdx, startIdx + Math.floor((b + 1) * step) - 1);
    let firstIdx = -1;
    let firstVal = 0;
    let lastIdx = -1;
    let lastVal = 0;
    let minIdx = -1;
    let minVal = Infinity;
    let maxIdx = -1;
    let maxVal = -Infinity;

    for (let i = bStart; i <= bEnd; i += 1) {
      const raw = series[i];
      if (!Number.isFinite(raw)) continue;
      if (firstIdx < 0) {
        firstIdx = i;
        firstVal = raw;
      }
      lastIdx = i;
      lastVal = raw;
      if (raw < minVal) {
        minVal = raw;
        minIdx = i;
      }
      if (raw > maxVal) {
        maxVal = raw;
        maxIdx = i;
      }
    }

    if (minIdx < 0) continue;
    if (b === 0 && firstIdx < minIdx && firstIdx < maxIdx) {
      emit(firstIdx, firstVal);
    }
    if (minIdx === maxIdx) {
      emit(minIdx, minVal);
    } else if (minIdx < maxIdx) {
      emit(minIdx, minVal);
      emit(maxIdx, maxVal);
    } else {
      emit(maxIdx, maxVal);
      emit(minIdx, minVal);
    }
    if (b === nBuckets - 1 && lastIdx > minIdx && lastIdx > maxIdx) {
      emit(lastIdx, lastVal);
    }
  }
}

/**
 * Render Return (Cumulative Wealth or Log-Scale Numeraire Alpha E-Process),
 * Drawdown, or 63d Rolling Sharpe time series. Returns the active plotBox.
 */
export function renderTimeSeries(
  ctx,
  width,
  height,
  {
    ds,
    snap,
    view,
    returnMode,
    theme,
    visible,
    highlighted,
    hoverIndex,
    zoomRange,
    dragStartX,
    dragCurrentX,
    getSeries,
  },
) {
  const isDrawdown = view === "drawdown";
  const isRolling = view === "rolling_sharpe";
  const isEProcess = view === "returns" && returnMode === "eprocess";
  const scaleMult = isRolling || isEProcess ? 1 : 100;
  const dates = ds.dates;
  const n = dates.length;
  const [startIdx, endIdx] = zoomRange
    ? [Math.max(0, zoomRange[0]), Math.min(n - 1, zoomRange[1])]
    : [0, n - 1];
  const span = Math.max(1, endIdx - startIdx);

  const pad = { top: 20, right: 24, bottom: 34, left: 62 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;
  const plotBox = { pad, plotW, plotH, startIdx, endIdx };

  const visibleStrats = snap.strategies.filter((s) => visible.has(s.id));
  let yMin = Infinity;
  let yMax = -Infinity;

  visibleStrats.forEach((s) => {
    const series = getSeries(s.id, startIdx);
    for (let i = startIdx; i <= endIdx; i += 1) {
      const raw = series[i];
      if (!Number.isFinite(raw)) continue;
      const v = raw * scaleMult;
      if (v < yMin) yMin = v;
      if (v > yMax) yMax = v;
    }
  });

  if (!Number.isFinite(yMin) || !Number.isFinite(yMax)) {
    yMin = isEProcess ? 0.5 : -1;
    yMax = isEProcess ? 2.0 : 1;
  }

  let ticks;
  let yOf;
  let dataMaxE = yMax;

  if (isEProcess) {
    // Log-scale Numeraire E-Process (E_t = W_t / W_t^EW)
    const safeMin = Math.max(0.05, Math.min(yMin, 0.85));
    let safeMax = Math.max(yMax, 1.25);
    if (safeMax >= 9 && safeMax < 22) safeMax = 24;
    if (safeMax >= 45 && safeMax < 110) safeMax = 120;

    let logMin = Math.log10(safeMin);
    let logMax = Math.log10(safeMax);
    const logPad = Math.max(0.06, (logMax - logMin) * 0.1);
    logMin -= logPad;
    logMax += logPad;

    const linMin = Math.pow(10, logMin);
    const linMax = Math.pow(10, logMax);
    ticks = niceLogTicks(linMin, linMax);
    const domLogMin = Math.min(logMin, Math.log10(ticks[0]));
    const domLogMax = Math.max(logMax, Math.log10(ticks[ticks.length - 1]));

    yOf = (val) => {
      const lv = Math.log10(Math.max(1e-4, val));
      return pad.top + ((domLogMax - lv) / Math.max(1e-6, domLogMax - domLogMin)) * plotH;
    };
  } else {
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

    ticks = niceTicks(yMin, yMax, 5);
    const domainMin = Math.min(yMin, ticks[0]);
    const domainMax = Math.max(yMax, ticks[ticks.length - 1]);
    yOf = (val) =>
      pad.top + ((domainMax - val) / Math.max(1e-9, domainMax - domainMin)) * plotH;
  }

  const xOf = (idx) => pad.left + ((idx - startIdx) / span) * plotW;
  const { grid: gridColor, zero: zeroColor, axisText } = gridColors(theme);

  ctx.font = `11px ${cssVar("--font-mono")}`;
  ctx.textBaseline = "middle";

  ticks.forEach((t) => {
    const y = yOf(t);
    if (y < pad.top - 4 || y > pad.top + plotH + 4) return;
    const isBaseline = isEProcess ? Math.abs(t - 1.0) < 1e-6 : Math.abs(t) < 1e-6;
    ctx.strokeStyle = isBaseline ? zeroColor : gridColor;
    ctx.lineWidth = isBaseline ? 1.25 : 1;
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(pad.left + plotW, y);
    ctx.stroke();

    ctx.fillStyle = axisText;
    ctx.textAlign = "right";
    let label;
    if (isEProcess) {
      label = fmtEVal(t);
    } else if (isRolling) {
      label = `${t > 0 ? "+" : ""}${t.toFixed(1)}`;
    } else {
      label = `${t > 0 ? "+" : ""}${Math.round(t)}%`;
    }
    ctx.fillText(label, pad.left - 8, y);
  });

  // Always draw 1.0x numeraire parity baseline in E-Process mode if not already drawn by ticks
  if (isEProcess) {
    const y1 = yOf(1.0);
    if (y1 >= pad.top && y1 <= pad.top + plotH) {
      ctx.save();
      ctx.strokeStyle = zeroColor;
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      ctx.moveTo(pad.left, y1);
      ctx.lineTo(pad.left + plotW, y1);
      ctx.stroke();
      ctx.restore();
    }
  }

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

  // Reference lines: Ville thresholds in E-Process mode, MC Median in Wealth mode, -15% in Drawdown mode
  if (isEProcess) {
    const villeLevels = [
      { e: 20, label: "Ville α=0.05 (E=20×)", color: cssVar("--positive") },
      { e: 100, label: "Ville α=0.01 (E=100×)", color: cssVar("--accent") },
    ];
    let anyVilleShown = false;
    villeLevels.forEach(({ e, label, color }) => {
      const vy = yOf(e);
      if (vy >= pad.top + 6 && vy <= pad.top + plotH - 6) {
        anyVilleShown = true;
        ctx.save();
        ctx.strokeStyle = color;
        ctx.globalAlpha = 0.78;
        ctx.lineWidth = 1.2;
        ctx.setLineDash([5, 4]);
        ctx.beginPath();
        ctx.moveTo(pad.left, vy);
        ctx.lineTo(pad.left + plotW, vy);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.font = `600 10.5px ${cssVar("--font-mono")}`;
        ctx.fillStyle = color;
        ctx.textAlign = "right";
        ctx.textBaseline = "bottom";
        ctx.fillText(label, pad.left + plotW - 6, vy - 3);
        ctx.restore();
      }
    });

    // Subtle non-obstructive badge explaining the anytime-valid Ville bar & zoom rebasing
    const badgeParts = [];
    if (!anyVilleShown) {
      badgeParts.push(
        `Ville α=0.05 bar: E≥20× (peak ${fmtEVal(dataMaxE)})`,
      );
    }
    if (startIdx > 0) {
      badgeParts.push(`Rebased 1.0× at ${dates[startIdx]}`);
    }
    if (badgeParts.length > 0) {
      const badgeText = badgeParts.join(" · ");
      ctx.save();
      ctx.font = `500 10.5px ${cssVar("--font-mono")}`;
      const tw = ctx.measureText(badgeText).width;
      const bx = pad.left + plotW - tw - 14;
      const by = pad.top + 6;
      ctx.fillStyle = cssVar("--tooltip-bg");
      ctx.strokeStyle = cssVar("--border-subtle");
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(bx, by, tw + 12, 20, 4);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = cssVar("--text-secondary");
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(badgeText, bx + 6, by + 10.5);
      ctx.restore();
    }
  } else if (!isRolling) {
    const refVal = isDrawdown ? -15 : snap.mc_median_return * 100;
    const refY = yOf(refVal);
    if (refY >= pad.top && refY <= pad.top + plotH) {
      ctx.save();
      ctx.strokeStyle = isDrawdown
        ? getStrategyColor("risk_managed_eg", theme)
        : axisText;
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
      ctx.fillStyle = isDrawdown
        ? getStrategyColor("risk_managed_eg", theme)
        : axisText;
      ctx.textAlign = "right";
      ctx.textBaseline = "bottom";
      ctx.fillText(refLabel, pad.left + plotW - 6, refY - 4);
      ctx.restore();
    }
  }

  // Shaded protection area for Conformal EG in Drawdown mode
  if (isDrawdown) {
    const shadeId = visible.has("aci_cvar_eg")
      ? "aci_cvar_eg"
      : visible.has("aci_risk_eg")
        ? "aci_risk_eg"
        : null;
    if (shadeId) {
      const ddAci = getSeries(shadeId, startIdx);
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(xOf(startIdx), yOf(0));
      traceSeriesPath(ctx, ddAci, startIdx, endIdx, xOf, yOf, 100, plotW, true);
      ctx.lineTo(xOf(endIdx), yOf(0));
      ctx.closePath();
      ctx.fillStyle = getStrategyColor(shadeId, theme);
      ctx.globalAlpha = theme === "light" ? 0.13 : 0.14;
      ctx.fill();
      ctx.restore();
    }
  }

  // Clip and draw strategy lines
  ctx.save();
  ctx.beginPath();
  ctx.rect(pad.left, pad.top, plotW, plotH);
  ctx.clip();

  visibleStrats.forEach((s) => {
    const series = getSeries(s.id, startIdx);
    const isHighlighted = highlighted === s.id;
    const isDimmed = highlighted !== null && !isHighlighted;

    ctx.save();
    ctx.strokeStyle = getStrategyColor(s.id, theme);
    ctx.lineWidth = isHighlighted
      ? 2.9
      : s.id === "aci_cvar_eg" ||
          s.id === "equal_weight" ||
          s.id === "composite_lb_ftrl" ||
          s.id === "dynamic_lb_ftrl" ||
          s.id === "online_erc" ||
          s.id === "online_schur" ||
          s.id === "tsmom_vol_scaled" ||
          s.id === "bocpd_schur" ||
          s.id === "contextual_meta"
        ? 2.1
        : 1.7;
    ctx.globalAlpha = isDimmed ? 0.18 : 0.96;
    if (s.dashed) ctx.setLineDash([6, 4]);
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    ctx.beginPath();
    traceSeriesPath(ctx, series, startIdx, endIdx, xOf, yOf, scaleMult, plotW, false);
    ctx.stroke();
    ctx.restore();
  });

  if (dragStartX !== null && dragCurrentX !== null) {
    const bx = Math.min(dragStartX, dragCurrentX);
    const bw = Math.abs(dragCurrentX - dragStartX);
    ctx.fillStyle = cssVar("--accent-soft");
    ctx.fillRect(bx, pad.top, bw, plotH);
    ctx.strokeStyle = cssVar("--accent");
    ctx.lineWidth = 1;
    ctx.strokeRect(bx, pad.top, bw, plotH);
  }
  ctx.restore();

  // Hover crosshair
  if (hoverIndex !== null && hoverIndex >= startIdx && hoverIndex <= endIdx) {
    const hx = xOf(hoverIndex);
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
      const series = getSeries(s.id, startIdx);
      const raw = series[hoverIndex];
      if (!Number.isFinite(raw)) return;
      const py = yOf(raw * scaleMult);
      ctx.beginPath();
      ctx.arc(hx, py, 3.5, 0, Math.PI * 2);
      ctx.fillStyle = getStrategyColor(s.id, theme);
      ctx.fill();
      ctx.strokeStyle = cssVar("--bg-canvas");
      ctx.lineWidth = 1.3;
      ctx.stroke();
    });
    ctx.restore();
  }

  return plotBox;
}

/**
 * Render weekly stacked portfolio allocation area chart. Returns plotBox.
 */
export function renderAllocationStacked(
  ctx,
  width,
  height,
  { wData, allocStrategy, theme, hoverIndex },
) {
  if (!wData || !wData.strategies[allocStrategy]) return null;

  const obj = wData.strategies[allocStrategy];
  const dates = wData.dates;
  const n = dates.length;
  const labels = obj.labels;
  const series = obj.series;
  const nBands = labels.length;
  const isSigned = Boolean(obj.signed);

  const pad = { top: 20, right: 24, bottom: 34, left: 54 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;
  const plotBox = { pad, plotW, plotH, startIdx: 0, endIdx: n - 1 };

  const xOf = (idx) => pad.left + (idx / Math.max(1, n - 1)) * plotW;

  const gridColor =
    theme === "light" ? "rgba(16, 22, 34, 0.14)" : "rgba(255, 255, 255, 0.14)";
  const axisText = cssVar("--text-muted");

  if (isSigned) {
    // Diverging stacked chart: positive risky sleeves above 0%, negative short sleeves below 0%.
    const riskyIndices = [];
    for (let b = 0; b < nBands; b += 1) {
      if (labels[b] !== "Cash") riskyIndices.push(b);
    }
    const rCount = riskyIndices.length;
    const posCum = new Array(rCount + 1);
    const negCum = new Array(rCount + 1);
    const netArr = new Float64Array(n);
    posCum[0] = new Float64Array(n);
    negCum[0] = new Float64Array(n);

    let maxPos = 500;
    let minNeg = -250;
    for (let k = 0; k < rCount; k += 1) {
      const b = riskyIndices[k];
      const band = series[b];
      posCum[k + 1] = new Float64Array(n);
      negCum[k + 1] = new Float64Array(n);
      for (let t = 0; t < n; t += 1) {
        const v = band[t];
        netArr[t] += v;
        if (v >= 0) {
          posCum[k + 1][t] = posCum[k][t] + v;
          negCum[k + 1][t] = negCum[k][t];
        } else {
          posCum[k + 1][t] = posCum[k][t];
          negCum[k + 1][t] = negCum[k][t] + v;
        }
        if (posCum[k + 1][t] > maxPos) maxPos = posCum[k + 1][t];
        if (negCum[k + 1][t] < minNeg) minNeg = negCum[k + 1][t];
      }
    }

    const domTop = Math.min(1050, Math.ceil(maxPos / 250) * 250);
    const domBot = Math.max(-1050, Math.floor(minNeg / 250) * 250);
    const spanPm = Math.max(250, domTop - domBot);
    const yOfSigned = (pm) => pad.top + ((domTop - pm) / spanPm) * plotH;

    ctx.save();
    ctx.beginPath();
    ctx.rect(pad.left, pad.top, plotW, plotH);
    ctx.clip();

    for (let k = 0; k < rCount; k += 1) {
      const b = riskyIndices[k];
      const fill = getAllocBandColor(b, labels[b], theme);
      // Positive area above 0%
      ctx.beginPath();
      for (let t = 0; t < n; t += 1) {
        const px = xOf(t);
        const py = yOfSigned(posCum[k + 1][t]);
        if (t === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      for (let t = n - 1; t >= 0; t -= 1) {
        ctx.lineTo(xOf(t), yOfSigned(posCum[k][t]));
      }
      ctx.closePath();
      ctx.fillStyle = fill;
      ctx.globalAlpha = 0.86;
      ctx.fill();

      // Negative (short) area below 0%
      ctx.beginPath();
      for (let t = 0; t < n; t += 1) {
        const px = xOf(t);
        const py = yOfSigned(negCum[k + 1][t]);
        if (t === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      for (let t = n - 1; t >= 0; t -= 1) {
        ctx.lineTo(xOf(t), yOfSigned(negCum[k][t]));
      }
      ctx.closePath();
      ctx.fillStyle = fill;
      ctx.globalAlpha = 0.72;
      ctx.fill();
    }

    // Crisp dashed Net Exposure overlay line
    ctx.globalAlpha = 0.95;
    ctx.strokeStyle = theme === "light" ? "#0f172a" : "#f8fafc";
    ctx.lineWidth = 1.4;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    for (let t = 0; t < n; t += 1) {
      const px = xOf(t);
      const py = yOfSigned(netArr[t]);
      if (t === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.restore();

    ctx.font = `11px ${cssVar("--font-mono")}`;
    ctx.textBaseline = "middle";
    for (let pm = domBot; pm <= domTop; pm += 250) {
      const y = yOfSigned(pm);
      const isZero = pm === 0;
      ctx.strokeStyle = isZero ? cssVar("--border-strong") : gridColor;
      ctx.lineWidth = isZero ? 1.5 : 1;
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(pad.left + plotW, y);
      ctx.stroke();

      ctx.fillStyle = isZero ? cssVar("--text-primary") : axisText;
      ctx.textAlign = "right";
      const pct = Math.round(pm / 10);
      const sign = pct > 0 ? "+" : "";
      ctx.fillText(`${sign}${pct}%`, pad.left - 8, y);
    }
  } else {
    const yOf = (permille) => pad.top + ((1000 - permille) / 1000) * plotH;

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
      ctx.fillStyle = getAllocBandColor(b, labels[b], theme);
      ctx.globalAlpha = labels[b] === "Cash" ? 0.55 : 0.86;
      ctx.fill();
    }
    ctx.restore();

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
  }

  const xTickCount = Math.min(6, Math.max(3, Math.floor(plotW / 120)));
  ctx.textBaseline = "top";
  for (let k = 0; k <= xTickCount; k += 1) {
    const idx = Math.round(((n - 1) * k) / xTickCount);
    const x = xOf(idx);
    ctx.fillStyle = axisText;
    ctx.textAlign = k === 0 ? "left" : k === xTickCount ? "right" : "center";
    ctx.fillText(dates[idx].slice(0, 7), x, pad.top + plotH + 9);
  }

  if (hoverIndex !== null && hoverIndex >= 0 && hoverIndex < n) {
    const hx = xOf(hoverIndex);
    ctx.save();
    ctx.strokeStyle = cssVar("--text-primary");
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    ctx.moveTo(hx, pad.top);
    ctx.lineTo(hx, pad.top + plotH);
    ctx.stroke();
    ctx.restore();
  }

  return plotBox;
}

/**
 * Render Risk-Return bubble frontier with collision-free labels.
 * Returns array of hit-testable point records.
 */
export function renderFrontier(
  ctx,
  width,
  height,
  { snap, visible, theme, highlighted, hoverFrontierId },
) {
  const pad = { top: 24, right: 28, bottom: 42, left: 62 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const strats = snap.strategies.filter((s) => visible.has(s.id));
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
  const yOf = (cagr) => pad.top + ((dYMax - cagr) / (dYMax - dYMin)) * plotH;

  const { grid: gridColor, axisText } = gridColors(theme);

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

  const frontierPoints = [];
  strats.forEach((s) => {
    const px = xOf(s.annualized_volatility * 100);
    const py = yOf(s.cagr * 100);
    const radius = 5.5 + Math.sqrt(s.max_drawdown * 100) * 1.05;
    const isHovered = hoverFrontierId === s.id || highlighted === s.id;
    const isDimmed =
      (highlighted !== null && highlighted !== s.id) ||
      (hoverFrontierId !== null && hoverFrontierId !== s.id);

    frontierPoints.push({ s, px, py, radius, isHovered, isDimmed });

    ctx.save();
    ctx.globalAlpha = isDimmed ? 0.28 : 0.94;
    ctx.fillStyle = getStrategyColor(s.id, theme);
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

  const placedBoxes = [];
  const overlaps = (a, b) =>
    !(
      a.x + a.w + 4 < b.x ||
      b.x + b.w + 4 < a.x ||
      a.y + a.h + 2 < b.y ||
      b.y + b.h + 2 < a.y
    );
  const ordered = [...frontierPoints].sort(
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

  return frontierPoints;
}

/**
 * Render Quant Lab Sub-Mode A: Live Custom Blend Composer chart comparing
 * synthesized blend vs Equal-Weight and its component strategies.
 */
export function renderBlendChart(
  ctx,
  width,
  height,
  { dates, blend, strategyMetaById, theme, hoverIndex },
) {
  if (!blend) return null;
  const { startIdx, endIdx, length, blendCum, ewCum, components } = blend;
  const pad = { top: 26, right: 24, bottom: 34, left: 62 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;
  const span = Math.max(1, length - 1);
  const plotBox = { pad, plotW, plotH, startIdx: 0, endIdx: length - 1 };

  let yMin = 0;
  let yMax = 0;
  for (let i = 0; i < length; i += 1) {
    const vb = blendCum[i] * 100;
    const ve = ewCum[i] * 100;
    if (vb < yMin) yMin = vb;
    if (vb > yMax) yMax = vb;
    if (ve < yMin) yMin = ve;
    if (ve > yMax) yMax = ve;
    for (let k = 0; k < components.length; k += 1) {
      const vc = components[k].cum[i] * 100;
      if (vc < yMin) yMin = vc;
      if (vc > yMax) yMax = vc;
    }
  }
  const margin = Math.max(5, (yMax - yMin) * 0.1);
  yMin -= margin;
  yMax += margin;

  const ticks = niceTicks(yMin, yMax, 5);
  const domMin = Math.min(yMin, ticks[0]);
  const domMax = Math.max(yMax, ticks[ticks.length - 1]);
  const xOf = (localIdx) => pad.left + (localIdx / span) * plotW;
  const yOf = (valPct) =>
    pad.top + ((domMax - valPct) / Math.max(1e-9, domMax - domMin)) * plotH;

  const { grid: gridColor, zero: zeroColor, axisText } = gridColors(theme);
  ctx.font = `11px ${cssVar("--font-mono")}`;
  ctx.textBaseline = "middle";

  ticks.forEach((t) => {
    const y = yOf(t);
    if (y < pad.top - 4 || y > pad.top + plotH + 4) return;
    ctx.strokeStyle = Math.abs(t) < 1e-6 ? zeroColor : gridColor;
    ctx.lineWidth = Math.abs(t) < 1e-6 ? 1.2 : 1;
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(pad.left + plotW, y);
    ctx.stroke();

    ctx.fillStyle = axisText;
    ctx.textAlign = "right";
    ctx.fillText(`${t > 0 ? "+" : ""}${Math.round(t)}%`, pad.left - 8, y);
  });

  const xTickCount = Math.min(6, Math.max(3, Math.floor(plotW / 120)));
  ctx.textBaseline = "top";
  for (let k = 0; k <= xTickCount; k += 1) {
    const localIdx = Math.round((span * k) / xTickCount);
    const x = xOf(localIdx);
    ctx.strokeStyle = gridColor;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x, pad.top);
    ctx.lineTo(x, pad.top + plotH);
    ctx.stroke();

    ctx.fillStyle = axisText;
    ctx.textAlign = k === 0 ? "left" : k === xTickCount ? "right" : "center";
    const dt = dates[Math.min(endIdx, startIdx + localIdx)] || "";
    ctx.fillText(dt.slice(0, 7), x, pad.top + plotH + 9);
  }

  ctx.save();
  ctx.beginPath();
  ctx.rect(pad.left, pad.top, plotW, plotH);
  ctx.clip();

  // Component strategies (subtle context lines)
  components.forEach((comp) => {
    ctx.save();
    ctx.strokeStyle = getStrategyColor(comp.id, theme);
    ctx.lineWidth = 1.45;
    ctx.globalAlpha = 0.52;
    ctx.beginPath();
    traceSeriesPath(ctx, comp.cum, 0, length - 1, xOf, yOf, 100, plotW, false);
    ctx.stroke();
    ctx.restore();
  });

  // Equal-Weight benchmark (dashed)
  ctx.save();
  ctx.strokeStyle = getStrategyColor("equal_weight", theme);
  ctx.lineWidth = 1.85;
  ctx.globalAlpha = 0.85;
  ctx.setLineDash([6, 4]);
  ctx.beginPath();
  traceSeriesPath(ctx, ewCum, 0, length - 1, xOf, yOf, 100, plotW, false);
  ctx.stroke();
  ctx.restore();

  // Synthesized Custom Blend (primary bold curve)
  const accentColor = cssVar("--accent");
  ctx.save();
  ctx.strokeStyle = accentColor;
  ctx.lineWidth = 2.8;
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  ctx.beginPath();
  traceSeriesPath(ctx, blendCum, 0, length - 1, xOf, yOf, 100, plotW, false);
  ctx.stroke();
  ctx.restore();
  ctx.restore();

  // Compact inline legend in top-left of canvas
  const legendItems = [
    { label: "Custom Blend", color: accentColor, dashed: false, bold: true },
    {
      label: "Equal-Weight",
      color: getStrategyColor("equal_weight", theme),
      dashed: true,
      bold: false,
    },
    ...components.map((c) => ({
      label: `${(strategyMetaById.get(c.id)?.short_label || c.id)} ${(c.weight * 100).toFixed(0)}%`,
      color: getStrategyColor(c.id, theme),
      dashed: false,
      bold: false,
    })),
  ];
  drawCanvasLegend(ctx, pad.left + 8, pad.top + 6, plotW - 16, legendItems);

  // Hover crosshair
  if (hoverIndex !== null && hoverIndex >= 0 && hoverIndex < length) {
    const hx = xOf(hoverIndex);
    ctx.save();
    ctx.strokeStyle = cssVar("--border-strong");
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(hx, pad.top);
    ctx.lineTo(hx, pad.top + plotH);
    ctx.stroke();
    ctx.setLineDash([]);

    const pts = [
      { val: blendCum[hoverIndex], color: accentColor, r: 4.3 },
      {
        val: ewCum[hoverIndex],
        color: getStrategyColor("equal_weight", theme),
        r: 3.4,
      },
      ...components.map((c) => ({
        val: c.cum[hoverIndex],
        color: getStrategyColor(c.id, theme),
        r: 3.0,
      })),
    ];
    pts.forEach((pt) => {
      ctx.beginPath();
      ctx.arc(hx, yOf(pt.val * 100), pt.r, 0, Math.PI * 2);
      ctx.fillStyle = pt.color;
      ctx.fill();
      ctx.strokeStyle = cssVar("--bg-canvas");
      ctx.lineWidth = 1.3;
      ctx.stroke();
    });
    ctx.restore();
  }

  return plotBox;
}

/**
 * Render Quant Lab Sub-Mode B: Stationary Block-Bootstrap Stress Fan
 * (5th–95th band, 25th–75th IQR, P50 Median, Realized Path, EW P50 Median).
 */
export function renderBootstrapFanChart(
  ctx,
  width,
  height,
  { dates, startIdx, boot, theme, hoverIndex },
) {
  const pad = { top: 26, right: 24, bottom: 34, left: 62 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  if (!boot || !boot.valid) {
    ctx.save();
    ctx.fillStyle = cssVar("--text-secondary");
    ctx.font = `500 13px ${cssVar("--font-sans")}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(
      boot ? boot.reason : "Unable to compute bootstrap fan.",
      width / 2,
      height / 2,
    );
    ctx.restore();
    return null;
  }

  const { sampleIndices, p05, p25, p50, p75, p95, ewP50, realized } = boot;
  const nGrid = sampleIndices.length;
  const span = Math.max(1, nGrid - 1);
  const plotBox = { pad, plotW, plotH, startIdx: 0, endIdx: nGrid - 1 };

  let yMin = 0;
  let yMax = 0;
  for (let g = 0; g < nGrid; g += 1) {
    const vals = [p05[g], p95[g], ewP50[g], realized[g]];
    for (let j = 0; j < vals.length; j += 1) {
      const pct = vals[j] * 100;
      if (pct < yMin) yMin = pct;
      if (pct > yMax) yMax = pct;
    }
  }
  const margin = Math.max(6, (yMax - yMin) * 0.1);
  yMin -= margin;
  yMax += margin;

  const ticks = niceTicks(yMin, yMax, 5);
  const domMin = Math.min(yMin, ticks[0]);
  const domMax = Math.max(yMax, ticks[ticks.length - 1]);
  const xOf = (g) => pad.left + (g / span) * plotW;
  const yOf = (valPct) =>
    pad.top + ((domMax - valPct) / Math.max(1e-9, domMax - domMin)) * plotH;

  const { grid: gridColor, zero: zeroColor, axisText } = gridColors(theme);
  ctx.font = `11px ${cssVar("--font-mono")}`;
  ctx.textBaseline = "middle";

  ticks.forEach((t) => {
    const y = yOf(t);
    if (y < pad.top - 4 || y > pad.top + plotH + 4) return;
    ctx.strokeStyle = Math.abs(t) < 1e-6 ? zeroColor : gridColor;
    ctx.lineWidth = Math.abs(t) < 1e-6 ? 1.2 : 1;
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(pad.left + plotW, y);
    ctx.stroke();

    ctx.fillStyle = axisText;
    ctx.textAlign = "right";
    ctx.fillText(`${t > 0 ? "+" : ""}${Math.round(t)}%`, pad.left - 8, y);
  });

  const xTickCount = Math.min(6, Math.max(3, Math.floor(plotW / 120)));
  ctx.textBaseline = "top";
  for (let k = 0; k <= xTickCount; k += 1) {
    const g = Math.round((span * k) / xTickCount);
    const x = xOf(g);
    ctx.strokeStyle = gridColor;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x, pad.top);
    ctx.lineTo(x, pad.top + plotH);
    ctx.stroke();

    ctx.fillStyle = axisText;
    ctx.textAlign = k === 0 ? "left" : k === xTickCount ? "right" : "center";
    const dayIdx = Math.min(dates.length - 1, startIdx + sampleIndices[g]);
    ctx.fillText((dates[dayIdx] || "").slice(0, 7), x, pad.top + plotH + 9);
  }

  const accentColor = cssVar("--accent");
  const realizedColor = cssVar("--positive");
  const ewColor = getStrategyColor("equal_weight", theme);

  ctx.save();
  ctx.beginPath();
  ctx.rect(pad.left, pad.top, plotW, plotH);
  ctx.clip();

  // Outer 5th-95th fan ribbon
  drawBand(ctx, xOf, yOf, p95, p05, nGrid, accentColor, theme === "light" ? 0.13 : 0.14);
  // Inner 25th-75th IQR ribbon
  drawBand(ctx, xOf, yOf, p75, p25, nGrid, accentColor, theme === "light" ? 0.22 : 0.25);

  // Equal-Weight bootstrap median (dashed)
  drawCurve(ctx, xOf, yOf, ewP50, nGrid, ewColor, 1.8, [6, 4], 0.85);
  // Bootstrap P50 median (bold accent)
  drawCurve(ctx, xOf, yOf, p50, nGrid, accentColor, 2.5, null, 0.98);
  // Realized historical path (crisp emerald)
  drawCurve(ctx, xOf, yOf, realized, nGrid, realizedColor, 2.1, null, 0.96);
  ctx.restore();

  drawCanvasLegend(ctx, pad.left + 8, pad.top + 6, plotW - 16, [
    { label: "5–95% Band", color: accentColor, swatchAlpha: 0.24 },
    { label: "25–75% IQR", color: accentColor, swatchAlpha: 0.55 },
    { label: "P50 Median", color: accentColor, bold: true },
    { label: "Realized Path", color: realizedColor, bold: true },
    { label: "EW P50 Median", color: ewColor, dashed: true },
  ]);

  if (hoverIndex !== null && hoverIndex >= 0 && hoverIndex < nGrid) {
    const hx = xOf(hoverIndex);
    ctx.save();
    ctx.strokeStyle = cssVar("--border-strong");
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(hx, pad.top);
    ctx.lineTo(hx, pad.top + plotH);
    ctx.stroke();
    ctx.setLineDash([]);

    [
      { val: p50[hoverIndex], color: accentColor, r: 4.0 },
      { val: realized[hoverIndex], color: realizedColor, r: 3.8 },
      { val: ewP50[hoverIndex], color: ewColor, r: 3.2 },
    ].forEach((pt) => {
      ctx.beginPath();
      ctx.arc(hx, yOf(pt.val * 100), pt.r, 0, Math.PI * 2);
      ctx.fillStyle = pt.color;
      ctx.fill();
      ctx.strokeStyle = cssVar("--bg-canvas");
      ctx.lineWidth = 1.3;
      ctx.stroke();
    });
    ctx.restore();
  }

  return plotBox;
}

function drawBand(ctx, xOf, yOf, upper, lower, n, color, alpha) {
  ctx.save();
  ctx.beginPath();
  for (let i = 0; i < n; i += 1) {
    const px = xOf(i);
    const py = yOf(upper[i] * 100);
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  for (let i = n - 1; i >= 0; i -= 1) {
    ctx.lineTo(xOf(i), yOf(lower[i] * 100));
  }
  ctx.closePath();
  ctx.fillStyle = color;
  ctx.globalAlpha = alpha;
  ctx.fill();
  ctx.restore();
}

function drawCurve(ctx, xOf, yOf, arr, n, color, lw, dash, alpha) {
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = lw;
  ctx.globalAlpha = alpha;
  if (dash) ctx.setLineDash(dash);
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  ctx.beginPath();
  for (let i = 0; i < n; i += 1) {
    const px = xOf(i);
    const py = yOf(arr[i] * 100);
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.stroke();
  ctx.restore();
}

function drawCanvasLegend(ctx, startX, startY, maxWidth, items) {
  ctx.save();
  ctx.font = `500 10.5px ${cssVar("--font-mono")}`;
  let x = startX;
  let y = startY;
  const lineH = 18;
  const pillH = 18;

  // Compute total width if single-row fits, draw subtle translucent backdrop
  const measured = items.map((it) => ({
    ...it,
    w: 16 + ctx.measureText(it.label).width + 10,
  }));

  measured.forEach((it) => {
    if (x + it.w > startX + maxWidth && x > startX) {
      x = startX;
      y += lineH + 3;
    }
    ctx.fillStyle = cssVar("--tooltip-bg");
    ctx.strokeStyle = cssVar("--border-subtle");
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(x, y, it.w, pillH, 4);
    ctx.fill();
    ctx.stroke();

    // Swatch
    ctx.save();
    if (it.swatchAlpha !== undefined) {
      ctx.fillStyle = it.color;
      ctx.globalAlpha = it.swatchAlpha;
      ctx.fillRect(x + 5, y + 4.5, 9, 9);
    } else {
      ctx.strokeStyle = it.color;
      ctx.lineWidth = it.bold ? 2.4 : 1.7;
      if (it.dashed) ctx.setLineDash([3, 2]);
      ctx.beginPath();
      ctx.moveTo(x + 5, y + 9);
      ctx.lineTo(x + 15, y + 9);
      ctx.stroke();
    }
    ctx.restore();

    ctx.fillStyle = it.bold ? cssVar("--text-primary") : cssVar("--text-secondary");
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(it.label, x + 19, y + 9.5);
    x += it.w + 5;
  });
  ctx.restore();
}

export function getEulerColors(theme) {
  return theme === "light"
    ? {
        weight: "#2563eb",
        riskPos: "#ea580c",
        riskNeg: "#059669",
      }
    : {
        weight: "#60a5fa",
        riskPos: "#fb923c",
        riskNeg: "#34d399",
      };
}

/**
 * Render signed horizontal grouped bar chart comparing causal 63d-EWMA
 * Capital Weight (%) vs. signed Euler Risk Contribution (%) around a 0% axis.
 * Preserves negative hedging risk contributions (e.g. TLT in 2020) and guards
 * 100%-cash zero-variance states.
 *
 * Returns hit-testable row geometry array for hover tooltips.
 */
export function renderEulerRiskBudget(
  ctx,
  width,
  height,
  { wData, allocStrategy, regimeId, theme, hoverEulerIdx },
) {
  const stratObj =
    wData && wData.strategies ? wData.strategies[allocStrategy] : null;
  const rbMap = stratObj ? stratObj.risk_budget : null;
  const tickers = wData && Array.isArray(wData.tickers) ? wData.tickers : [];
  const rb =
    rbMap && regimeId && rbMap[regimeId]
      ? rbMap[regimeId]
      : rbMap
        ? rbMap.full || Object.values(rbMap)[0]
        : null;

  if (!rb || !tickers.length || !Array.isArray(rb.rc) || !Array.isArray(rb.w)) {
    ctx.fillStyle = cssVar("--text-muted");
    ctx.font = `12px ${cssVar("--font-sans")}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(
      "Causal Euler risk budget not available for this dataset.",
      width / 2,
      height / 2,
    );
    return [];
  }

  if (rb.act <= 0) {
    ctx.fillStyle = cssVar("--text-muted");
    ctx.font = `12px ${cssVar("--font-sans")}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(
      "100% Cash in selected regime — zero active portfolio variance.",
      width / 2,
      height / 2,
    );
    return [];
  }

  const items = tickers
    .map((ticker, i) => {
      const weightPct = (rb.w[i] || 0) / 10.0;
      const riskPct = (rb.rc[i] || 0) / 10.0;
      const absW = Math.abs(weightPct);
      const ratio =
        absW > 0.05 ? riskPct / absW : riskPct === 0 ? 0 : null;
      return {
        ticker,
        weightPct,
        riskPct,
        ratio,
        isHedge: riskPct < -0.05,
      };
    })
    .sort((a, b) => b.riskPct - a.riskPct || Math.abs(b.weightPct) - Math.abs(a.weightPct));

  const d = items.length;
  const pad = { top: 22, right: 56, bottom: 30, left: 66 };
  const plotW = Math.max(80, width - pad.left - pad.right);
  const plotH = Math.max(80, height - pad.top - pad.bottom);

  const rawMin = Math.min(
    0,
    ...items.map((it) => Math.min(it.weightPct, it.riskPct)),
  );
  const rawMax = Math.max(
    100 / d,
    ...items.map((it) => Math.max(it.weightPct, it.riskPct)),
  );
  const minDomain = rawMin < 0 ? Math.min(-3, rawMin * 1.28) : 0;
  const maxDomain = Math.max((100 / d) * 1.25, rawMax * 1.14);

  const xTicks = niceTicks(minDomain, maxDomain, 6);
  const dMin = Math.min(minDomain, xTicks[0]);
  const dMax = Math.max(maxDomain, xTicks[xTicks.length - 1]);
  const span = Math.max(1e-6, dMax - dMin);

  const xOf = (pct) => pad.left + ((pct - dMin) / span) * plotW;
  const xZero = xOf(0);

  const { grid: gridColor, axisText } = gridColors(theme);
  const colors = getEulerColors(theme);

  // Vertical gridlines & X-axis percent labels
  ctx.font = `10.5px ${cssVar("--font-mono")}`;
  ctx.textBaseline = "top";
  xTicks.forEach((t) => {
    const x = xOf(t);
    if (x < pad.left - 2 || x > pad.left + plotW + 2) return;
    const isZero = Math.abs(t) < 1e-6;
    ctx.strokeStyle = isZero ? cssVar("--border-strong") : gridColor;
    ctx.lineWidth = isZero ? 1.4 : 1;
    ctx.beginPath();
    ctx.moveTo(x, pad.top);
    ctx.lineTo(x, pad.top + plotH);
    ctx.stroke();

    ctx.fillStyle = isZero ? cssVar("--text-primary") : axisText;
    ctx.textAlign = "center";
    const lbl = t > 0 ? `+${Math.round(t)}%` : `${Math.round(t)}%`;
    ctx.fillText(lbl, x, pad.top + plotH + 8);
  });

  // Ensure crisp 0% axis even if 0 was not in niceTicks
  ctx.strokeStyle = cssVar("--border-strong");
  ctx.lineWidth = 1.4;
  ctx.beginPath();
  ctx.moveTo(xZero, pad.top);
  ctx.lineTo(xZero, pad.top + plotH);
  ctx.stroke();

  // Dashed equal-risk (1/N) reference line
  const eqPct = 100.0 / d;
  const xEq = xOf(eqPct);
  if (xEq > pad.left + 8 && xEq < pad.left + plotW - 8) {
    ctx.save();
    ctx.strokeStyle =
      theme === "light"
        ? "rgba(71, 85, 105, 0.45)"
        : "rgba(148, 163, 184, 0.45)";
    ctx.lineWidth = 1.1;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(xEq, pad.top);
    ctx.lineTo(xEq, pad.top + plotH);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = axisText;
    ctx.font = `10px ${cssVar("--font-mono")}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    ctx.fillText(`1/N (${eqPct.toFixed(1)}%)`, xEq, pad.top - 4);
    ctx.restore();
  }

  // Row geometry: cap max row height so 5-asset datasets look balanced & centered
  const maxRowH = 42;
  const rowH = Math.min(maxRowH, plotH / d);
  const totalRowsH = rowH * d;
  const startY = pad.top + Math.max(0, (plotH - totalRowsH) * 0.5);
  const barGap = rowH >= 24 ? 2.5 : 1.5;
  const barH = Math.max(4.5, Math.min(11, (rowH - 6 - barGap) * 0.5));
  const groupH = barH * 2 + barGap;
  const fontSize = rowH >= 22 ? 11 : 10;

  const hitRows = [];

  items.forEach((it, idx) => {
    const yTop = startY + idx * rowH;
    const yBottom = yTop + rowH;
    const yCenter = yTop + rowH * 0.5;
    const yWBar = yCenter - groupH * 0.5;
    const yRBar = yWBar + barH + barGap;
    const isHovered = hoverEulerIdx === idx;

    hitRows.push({
      ...it,
      idx,
      yTop,
      yBottom,
      rb,
    });

    if (isHovered) {
      ctx.save();
      ctx.fillStyle =
        theme === "light"
          ? "rgba(37, 99, 235, 0.07)"
          : "rgba(122, 179, 255, 0.10)";
      ctx.fillRect(pad.left, yTop + 1, plotW, rowH - 2);
      ctx.restore();
    }

    // Left ticker label
    ctx.fillStyle = isHovered
      ? cssVar("--text-primary")
      : cssVar("--text-secondary");
    ctx.font = `${isHovered ? "600" : "500"} ${fontSize}px ${cssVar("--font-mono")}`;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(it.ticker, pad.left - 10, yCenter);

    // 1. Capital Weight bar (extends right of 0% for long, left of 0% for short)
    const wEnd = xOf(it.weightPct);
    const wX = Math.min(xZero, wEnd);
    const wLen = Math.abs(wEnd - xZero);
    const isWShort = it.weightPct < 0;
    if (wLen > 0.4) {
      ctx.save();
      ctx.fillStyle = colors.weight;
      ctx.globalAlpha = isHovered ? 0.98 : isWShort ? 0.68 : 0.8;
      ctx.beginPath();
      ctx.roundRect(
        wX,
        yWBar,
        wLen,
        barH,
        isWShort ? [2.5, 0, 0, 2.5] : [0, 2.5, 2.5, 0],
      );
      ctx.fill();
      ctx.restore();
    }

    // 2. Signed Euler Risk Contribution bar (left of 0% if hedging/negative)
    const rEnd = xOf(it.riskPct);
    const rX = Math.min(xZero, rEnd);
    const rLen = Math.abs(rEnd - xZero);
    const isNeg = it.riskPct < 0;
    if (rLen > 0.4) {
      ctx.save();
      ctx.fillStyle = isNeg ? colors.riskNeg : colors.riskPos;
      ctx.globalAlpha = isHovered ? 1.0 : 0.9;
      ctx.beginPath();
      ctx.roundRect(
        rX,
        yRBar,
        rLen,
        barH,
        isNeg ? [2.5, 0, 0, 2.5] : [0, 2.5, 2.5, 0],
      );
      ctx.fill();
      ctx.restore();
    }

    // Compact numeric Euler RC% callout anchored directly beside the risk bar tip
    if (rowH >= 18) {
      const sign = it.riskPct > 0 ? "+" : "";
      const rcLabel = `${sign}${it.riskPct.toFixed(1)}%`;
      const rcY = yRBar + barH * 0.5;
      ctx.save();
      ctx.font = `${isHovered ? "600" : "500"} ${Math.max(9.5, fontSize - 1)}px ${cssVar("--font-mono")}`;
      ctx.fillStyle = isNeg
        ? colors.riskNeg
        : isHovered
          ? cssVar("--text-primary")
          : axisText;
      ctx.textBaseline = "middle";
      if (isNeg) {
        ctx.textAlign = "right";
        const tx = Math.max(pad.left + 38, rEnd - 5);
        ctx.fillText(rcLabel, tx, rcY);
      } else {
        ctx.textAlign = "left";
        ctx.fillText(rcLabel, Math.min(width - 44, rEnd + 6), rcY);
      }
      ctx.restore();
    }
  });

  return hitRows;
}

function lerpChannel(a, b, t) {
  return Math.round(a + (b - a) * t);
}

function corrCellColor(rho, theme) {
  const clamped = Math.max(-1, Math.min(1, Number.isFinite(rho) ? rho : 0));
  const negRgb = theme === "light" ? [37, 99, 235] : [59, 130, 246];
  const zeroRgb = theme === "light" ? [241, 245, 249] : [26, 33, 47];
  const posRgb = theme === "light" ? [220, 38, 38] : [224, 82, 82];

  let r;
  let g;
  let b;
  if (clamped >= 0) {
    r = lerpChannel(zeroRgb[0], posRgb[0], clamped);
    g = lerpChannel(zeroRgb[1], posRgb[1], clamped);
    b = lerpChannel(zeroRgb[2], posRgb[2], clamped);
  } else {
    const t = -clamped;
    r = lerpChannel(zeroRgb[0], negRgb[0], t);
    g = lerpChannel(zeroRgb[1], negRgb[1], t);
    b = lerpChannel(zeroRgb[2], negRgb[2], t);
  }
  const lum = 0.299 * r + 0.587 * g + 0.114 * b;
  return {
    fill: `rgb(${r}, ${g}, ${b})`,
    textColor: lum > 142 ? "#0f172a" : "#f8fafc",
  };
}

function truncateLabel(ctx, text, maxW) {
  if (ctx.measureText(text).width <= maxW) return text;
  let out = text;
  while (out.length > 3 && ctx.measureText(`${out}…`).width > maxW) {
    out = out.slice(0, -1);
  }
  return `${out}…`;
}

/**
 * Render Quant Lab Sub-Mode C: Split Canvas2D view featuring:
 *   - Left (52%): Ward-clustered strategy return correlation heatmap
 *   - Right (48%): Zero-centered CSCV PBO logit histogram (S=10, 252 splits)
 *
 * Returns hit-testable `{ heatmap, histBars }` geometry for hover tooltips.
 */
export function renderCorrAndPbo(
  ctx,
  width,
  height,
  { corrData, pboData, theme, hoverHeatmapCell, hoverHistBin },
) {
  const splitX = Math.round(width * 0.52);
  const { grid: gridColor, axisText } = gridColors(theme);
  const fontMono = cssVar("--font-mono");
  const fontSans = cssVar("--font-sans");
  const textPrimary = cssVar("--text-primary");
  const textSecondary = cssVar("--text-secondary");
  const textMuted = cssVar("--text-muted");
  const borderSubtle = cssVar("--border-subtle");
  const borderStrong = cssVar("--border-strong");
  const posColor = cssVar("--positive");
  const negColor = cssVar("--negative");
  const accentColor = cssVar("--accent");

  // Vertical divider between Heatmap (left) and CSCV Histogram (right)
  ctx.save();
  ctx.strokeStyle = borderSubtle;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(splitX, 12);
  ctx.lineTo(splitX, height - 12);
  ctx.stroke();
  ctx.restore();

  let heatmapHit = null;
  const histBars = [];

  // =========================================================================
  // LEFT PANEL: Ward-Clustered Correlation Heatmap
  // =========================================================================
  if (corrData && corrData.ids && corrData.ids.length >= 2) {
    const { ids, labels, matrix, meanOffDiag } = corrData;
    const m = ids.length;
    const dense = m > 12;

    // Panel header
    ctx.save();
    ctx.font = `600 11.5px ${fontSans}`;
    ctx.fillStyle = textPrimary;
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(`Ward-Clustered Correlation (${m}×${m})`, 14, 16);

    ctx.font = `500 10px ${fontMono}`;
    ctx.fillStyle = textMuted;
    ctx.textAlign = "right";
    const signMean = meanOffDiag >= 0 ? "+" : "";
    ctx.fillText(`Mean ρ ${signMean}${meanOffDiag.toFixed(2)}`, splitX - 14, 16);
    ctx.restore();

    const rowLabelW = dense ? 92 : 94;
    const colHeaderH = dense ? 22 : 56;
    const colorbarSpace = 48;
    const topOffset = 28 + colHeaderH;
    const bottomPad = 14;
    const availH = Math.max(80, height - topOffset - bottomPad);
    const availW = Math.max(80, splitX - 14 - rowLabelW - colorbarSpace - 8);
    const gridSize = Math.floor(Math.min(availH, availW));
    const cellSize = gridSize / m;

    const totalBlockW = rowLabelW + gridSize + colorbarSpace;
    const blockLeft = Math.max(
      8,
      Math.round((splitX - 8 - totalBlockW) * 0.5),
    );
    const gridX = blockLeft + rowLabelW;
    const gridY = topOffset + Math.round((availH - gridSize) * 0.5);

    heatmapHit = {
      x: gridX,
      y: gridY,
      size: gridSize,
      cellSize,
      m,
      ids,
      labels,
      matrix,
    };

    // Draw cells
    const showCellText = !dense && cellSize >= 21;
    const cellFontSize = cellSize >= 29 ? 9.5 : 8.5;
    for (let r = 0; r < m; r += 1) {
      const yCell = gridY + r * cellSize;
      for (let c = 0; c < m; c += 1) {
        const xCell = gridX + c * cellSize;
        const rho = matrix[r][c];
        const { fill, textColor } = corrCellColor(rho, theme);
        ctx.fillStyle = fill;
        ctx.fillRect(
          xCell,
          yCell,
          Math.ceil(cellSize + 0.35),
          Math.ceil(cellSize + 0.35),
        );

        if (showCellText) {
          ctx.fillStyle = textColor;
          ctx.font = `${r === c ? "600" : "500"} ${cellFontSize}px ${fontMono}`;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          const txt =
            r === c
              ? "1.0"
              : rho
                  .toFixed(2)
                  .replace(/^0\./, ".")
                  .replace(/^-0\./, "-.");
          ctx.fillText(txt, xCell + cellSize * 0.5, yCell + cellSize * 0.5 + 0.5);
        }
      }
    }

    // Subtle cell separators for non-dense grids + outer crisp frame
    ctx.save();
    if (!dense) {
      ctx.strokeStyle =
        theme === "light"
          ? "rgba(255, 255, 255, 0.55)"
          : "rgba(9, 11, 16, 0.45)";
      ctx.lineWidth = 0.8;
      for (let i = 1; i < m; i += 1) {
        const px = Math.round(gridX + i * cellSize) + 0.5;
        const py = Math.round(gridY + i * cellSize) + 0.5;
        ctx.beginPath();
        ctx.moveTo(px, gridY);
        ctx.lineTo(px, gridY + gridSize);
        ctx.moveTo(gridX, py);
        ctx.lineTo(gridX + gridSize, py);
        ctx.stroke();
      }
    }
    ctx.strokeStyle = borderStrong;
    ctx.lineWidth = 1;
    ctx.strokeRect(gridX + 0.5, gridY + 0.5, gridSize - 1, gridSize - 1);
    ctx.restore();

    // Hover crosshair along row & column
    const hovR = hoverHeatmapCell ? hoverHeatmapCell.r : -1;
    const hovC = hoverHeatmapCell ? hoverHeatmapCell.c : -1;
    if (hovR >= 0 && hovR < m && hovC >= 0 && hovC < m) {
      ctx.save();
      ctx.strokeStyle =
        theme === "light" ? "rgba(15, 23, 42, 0.55)" : "rgba(248, 250, 252, 0.55)";
      ctx.lineWidth = 1;
      ctx.strokeRect(gridX, gridY + hovR * cellSize, gridSize, cellSize);
      ctx.strokeRect(gridX + hovC * cellSize, gridY, cellSize, gridSize);

      ctx.strokeStyle = theme === "light" ? "#0f172a" : "#ffffff";
      ctx.lineWidth = 1.8;
      ctx.strokeRect(
        gridX + hovC * cellSize + 0.5,
        gridY + hovR * cellSize + 0.5,
        Math.max(2, cellSize - 1),
        Math.max(2, cellSize - 1),
      );
      ctx.restore();
    }

    // Row labels (left of matrix)
    ctx.save();
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    const rowFontSize = dense ? 8 : Math.min(10.5, Math.max(9, cellSize * 0.36));
    for (let r = 0; r < m; r += 1) {
      const isHovRow = r === hovR;
      if (dense && !isHovRow && r % 2 === 1) continue;
      if (dense && hovR >= 0 && !isHovRow && Math.abs(r - hovR) <= 1) continue;
      const yMid = gridY + (r + 0.5) * cellSize;
      ctx.font = `${isHovRow ? "600" : "500"} ${isHovRow && dense ? 9 : rowFontSize}px ${fontMono}`;
      ctx.fillStyle = isHovRow ? textPrimary : dense ? textMuted : textSecondary;
      const lbl = truncateLabel(ctx, labels[r], rowLabelW - 8);
      ctx.fillText(lbl, gridX - 6, yMid);
    }
    ctx.restore();

    // Column labels (above matrix)
    ctx.save();
    if (!dense) {
      const colFontSize = Math.min(10, Math.max(8.5, cellSize * 0.34));
      for (let c = 0; c < m; c += 1) {
        const isHovCol = c === hovC;
        const xMid = gridX + (c + 0.5) * cellSize;
        ctx.save();
        ctx.translate(xMid, gridY - 6);
        ctx.rotate(-Math.PI / 4.8);
        ctx.font = `${isHovCol ? "600" : "500"} ${colFontSize}px ${fontMono}`;
        ctx.fillStyle = isHovCol ? textPrimary : textSecondary;
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        const lbl = truncateLabel(ctx, labels[c], 72);
        ctx.fillText(lbl, 0, 0);
        ctx.restore();
      }
    } else {
      // Dense 28×28 mode: crisp hover pair status above grid
      ctx.font = `500 9.5px ${fontMono}`;
      ctx.textBaseline = "middle";
      if (hovR >= 0 && hovC >= 0) {
        const rho = matrix[hovR][hovC];
        const sign = rho >= 0 ? "+" : "";
        ctx.fillStyle = textPrimary;
        ctx.textAlign = "center";
        const pairTxt = `${labels[hovR]} × ${labels[hovC]}: ρ = ${sign}${rho.toFixed(2)}`;
        ctx.fillText(
          truncateLabel(ctx, pairTxt, gridSize + 40),
          gridX + gridSize * 0.5,
          gridY - 10,
        );
      } else {
        ctx.fillStyle = textMuted;
        ctx.textAlign = "center";
        ctx.fillText(
          "Hover any cell for crosshair & exact pairwise ρ",
          gridX + gridSize * 0.5,
          gridY - 10,
        );
      }
    }
    ctx.restore();

    // Vertical diverging colorbar to the right of the square matrix
    const cbX = gridX + gridSize + 10;
    const cbW = 8;
    const cbGrad = ctx.createLinearGradient(0, gridY, 0, gridY + gridSize);
    cbGrad.addColorStop(0, corrCellColor(1.0, theme).fill);
    cbGrad.addColorStop(0.5, corrCellColor(0.0, theme).fill);
    cbGrad.addColorStop(1, corrCellColor(-1.0, theme).fill);
    ctx.save();
    ctx.fillStyle = cbGrad;
    ctx.fillRect(cbX, gridY, cbW, gridSize);
    ctx.strokeStyle = borderSubtle;
    ctx.lineWidth = 1;
    ctx.strokeRect(cbX + 0.5, gridY + 0.5, cbW - 1, gridSize - 1);

    ctx.font = `500 9px ${fontMono}`;
    ctx.fillStyle = axisText;
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillText("+1.0", cbX + cbW + 4, gridY - 1);
    ctx.textBaseline = "middle";
    ctx.fillText("0.0", cbX + cbW + 4, gridY + gridSize * 0.5);
    ctx.textBaseline = "bottom";
    ctx.fillText("-1.0", cbX + cbW + 4, gridY + gridSize + 1);
    ctx.restore();
  } else {
    ctx.save();
    ctx.fillStyle = textMuted;
    ctx.font = `500 12px ${fontSans}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(
      "Need ≥2 strategies & ≥10 trading days for correlation.",
      splitX * 0.5,
      height * 0.5,
    );
    ctx.restore();
  }

  // =========================================================================
  // RIGHT PANEL: Live CSCV PBO Logit Histogram (S=10, 252 Splits)
  // =========================================================================
  const rLeft = splitX + 14;
  const rRight = width - 14;
  const rPanelW = Math.max(120, rRight - rLeft);

  ctx.save();
  ctx.font = `600 11.5px ${fontSans}`;
  ctx.fillStyle = textPrimary;
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  ctx.fillText("CSCV Logit Histogram (S=10)", rLeft, 16);
  ctx.restore();

  if (!pboData || !pboData.valid) {
    ctx.save();
    const cardW = Math.min(rPanelW - 16, 330);
    const cardH = 88;
    const cardX = rLeft + (rPanelW - cardW) * 0.5;
    const cardY = (height - cardH) * 0.5;
    ctx.fillStyle = cssVar("--surface-2");
    ctx.strokeStyle = borderSubtle;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(cardX, cardY, cardW, cardH, 8);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = textPrimary;
    ctx.font = `600 11.5px ${fontMono}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("CSCV Window Guard (≥200d)", cardX + cardW * 0.5, cardY + 28);

    ctx.fillStyle = textSecondary;
    ctx.font = `400 10.5px ${fontSans}`;
    ctx.fillText(
      pboData ? pboData.reason : "Insufficient observations.",
      cardX + cardW * 0.5,
      cardY + 49,
    );
    ctx.fillStyle = textMuted;
    ctx.font = `400 9.5px ${fontMono}`;
    ctx.fillText(
      "Select Full window or wider regime to run 252 splits",
      cardX + cardW * 0.5,
      cardY + 69,
    );
    ctx.restore();
    return { heatmap: heatmapHit, histBars };
  }

  // Top-right PBO & rank-corr status badge
  ctx.save();
  const pboPct = pboData.pbo * 100;
  const pboColor =
    pboData.pbo < 0.4
      ? posColor
      : pboData.pbo > 0.6
        ? negColor
        : textPrimary;
  const rsSign = pboData.isOosRankCorr >= 0 ? "+" : "";
  ctx.font = `600 10.5px ${fontMono}`;
  ctx.fillStyle = pboColor;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  ctx.fillText(
    `PBO ${pboPct.toFixed(1)}% · r_s ${rsSign}${pboData.isOosRankCorr.toFixed(2)}`,
    rRight,
    16,
  );
  ctx.restore();

  const rPlotX = rLeft + 34;
  const rPlotY = 46;
  const rPlotW = Math.max(80, rRight - 6 - rPlotX);
  const rPlotH = Math.max(90, height - rPlotY - 46);

  const bins = pboData.logitBins;
  const nBins = bins.length;
  const bound = Math.max(1.0, Math.abs(bins[0].lo));
  const maxCount = Math.max(1, ...bins.map((b) => b.count));
  const yTicks = niceTicks(0, Math.ceil(maxCount * 1.15), 4).filter((v) => v >= 0);
  const yMax = Math.max(maxCount * 1.14, yTicks[yTicks.length - 1] || maxCount);

  const xOfLogit = (lam) =>
    rPlotX + ((lam + bound) / Math.max(1e-9, 2 * bound)) * rPlotW;
  const yOfCount = (cnt) => rPlotY + ((yMax - cnt) / Math.max(1e-9, yMax)) * rPlotH;
  const xZero = xOfLogit(0);

  // Horizontal gridlines & Y ticks
  ctx.save();
  ctx.font = `10px ${fontMono}`;
  ctx.textBaseline = "middle";
  yTicks.forEach((t) => {
    if (t > yMax + 1e-6) return;
    const py = yOfCount(t);
    ctx.strokeStyle = t === 0 ? borderStrong : gridColor;
    ctx.lineWidth = t === 0 ? 1.2 : 1;
    ctx.beginPath();
    ctx.moveTo(rPlotX, py);
    ctx.lineTo(rPlotX + rPlotW, py);
    ctx.stroke();

    ctx.fillStyle = axisText;
    ctx.textAlign = "right";
    ctx.fillText(String(Math.round(t)), rPlotX - 6, py);
  });
  ctx.restore();

  // Top semantic directional hints on either side of lambda = 0
  ctx.save();
  ctx.font = `600 9.5px ${fontMono}`;
  ctx.textBaseline = "bottom";
  ctx.fillStyle = negColor;
  ctx.textAlign = "right";
  ctx.fillText("← Overfit (λ < 0)", xZero - 6, rPlotY - 6);
  ctx.fillStyle = posColor;
  ctx.textAlign = "left";
  ctx.fillText("Persistent (λ > 0) →", xZero + 6, rPlotY - 6);
  ctx.restore();

  // Draw histogram bars
  const stepW = rPlotW / nBins;
  const gap = stepW >= 18 ? 3 : 1.5;
  for (let b = 0; b < nBins; b += 1) {
    const bin = bins[b];
    const xBar = rPlotX + b * stepW + gap * 0.5;
    const wBar = Math.max(3, stepW - gap);
    const yBar = yOfCount(bin.count);
    const hBar = Math.max(0, rPlotY + rPlotH - yBar);
    const isOverfit = bin.hi <= 1e-9;
    const isHov = hoverHistBin === b;

    histBars.push({
      idx: b,
      x: rPlotX + b * stepW,
      y: rPlotY,
      w: stepW,
      h: rPlotH,
      lo: bin.lo,
      hi: bin.hi,
      count: bin.count,
      pct: (bin.count / Math.max(1, pboData.nSplits)) * 100,
      isOverfit,
    });

    if (isHov) {
      ctx.save();
      ctx.fillStyle =
        theme === "light"
          ? "rgba(37, 99, 235, 0.06)"
          : "rgba(122, 179, 255, 0.08)";
      ctx.fillRect(rPlotX + b * stepW, rPlotY, stepW, rPlotH);
      ctx.restore();
    }

    if (bin.count > 0 && hBar > 0.5) {
      ctx.save();
      ctx.fillStyle = isOverfit ? negColor : posColor;
      ctx.globalAlpha = isHov ? 0.98 : 0.78;
      ctx.beginPath();
      ctx.roundRect(xBar, yBar, wBar, hBar, [3, 3, 0, 0]);
      ctx.fill();
      if (isHov) {
        ctx.globalAlpha = 1.0;
        ctx.strokeStyle = textPrimary;
        ctx.lineWidth = 1.2;
        ctx.stroke();
      }
      ctx.restore();

      // Count micro-label above bar
      if (wBar >= 16) {
        ctx.save();
        ctx.font = `${isHov ? "600" : "500"} 9px ${fontMono}`;
        ctx.fillStyle = isHov ? textPrimary : axisText;
        ctx.textAlign = "center";
        ctx.textBaseline = "bottom";
        ctx.fillText(String(bin.count), xBar + wBar * 0.5, Math.max(rPlotY + 9, yBar - 2));
        ctx.restore();
      }
    }
  }

  // Zero dashed midline (lambda = 0)
  ctx.save();
  ctx.strokeStyle = borderStrong;
  ctx.lineWidth = 1.4;
  ctx.setLineDash([4, 3]);
  ctx.beginPath();
  ctx.moveTo(xZero, rPlotY);
  ctx.lineTo(xZero, rPlotY + rPlotH);
  ctx.stroke();
  ctx.setLineDash([]);

  // Mean logit dotted accent marker
  const xMean = Math.max(rPlotX + 2, Math.min(rPlotX + rPlotW - 2, xOfLogit(pboData.meanLogit)));
  ctx.strokeStyle = accentColor;
  ctx.lineWidth = 1.3;
  ctx.setLineDash([2, 2]);
  ctx.beginPath();
  ctx.moveTo(xMean, rPlotY + 2);
  ctx.lineTo(xMean, rPlotY + rPlotH);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = accentColor;
  ctx.font = `600 9px ${fontMono}`;
  const labelLeft = xMean > rPlotX + rPlotW - 46;
  ctx.textAlign = labelLeft ? "right" : "left";
  ctx.textBaseline = "top";
  const muSign = pboData.meanLogit >= 0 ? "+" : "";
  ctx.fillText(
    `μ=${muSign}${pboData.meanLogit.toFixed(2)}`,
    labelLeft ? xMean - 4 : xMean + 4,
    rPlotY + 3,
  );
  ctx.restore();

  // X-axis logit ticks
  ctx.save();
  ctx.font = `9.5px ${fontMono}`;
  ctx.fillStyle = axisText;
  ctx.textBaseline = "top";
  const xTickVals = [-bound, -bound * 0.5, 0, bound * 0.5, bound];
  xTickVals.forEach((v, idx) => {
    const px = xOfLogit(v);
    ctx.textAlign =
      idx === 0 ? "left" : idx === xTickVals.length - 1 ? "right" : "center";
    const lbl = Math.abs(v) < 1e-6 ? "0" : `${v > 0 ? "+" : ""}${v.toFixed(1)}`;
    ctx.fillText(lbl, px, rPlotY + rPlotH + 6);
  });

  // Subtle stateful-learner caption at bottom
  ctx.font = `400 9px ${fontMono}`;
  ctx.fillStyle = textMuted;
  ctx.textAlign = "center";
  ctx.fillText(
    "Logit λ = ln(ω / (1−ω)) · Online learners: temporal rank stability",
    rPlotX + rPlotW * 0.5,
    height - 15,
  );
  ctx.restore();

  return { heatmap: heatmapHit, histBars };
}

/**
 * Multi-Regime Crisis Scorecard renderer for Quant Lab v3 (`Shocks` sub-tab).
 * Draws grouped vertical bars comparing Active Custom Blend, Equal-Weight, and
 * regime-aware strategies side-by-side across every non-full regime preset on
 * Net Return %, Max Drawdown %, or Excess Sharpe.
 */
export function renderShockReplay(
  ctx,
  width,
  height,
  { shocksData, metric = "ret", theme, hoverShockBar = null },
) {
  const fontMono = cssVar("--font-mono");
  const fontSans = cssVar("--font-sans");
  const textPrimary = cssVar("--text-primary");
  const textSecondary = cssVar("--text-secondary");
  const textMuted = cssVar("--text-muted");
  const accentColor = cssVar("--accent");
  const borderSubtle = cssVar("--border-subtle");
  const { grid: gridColor, zero: zeroColor, axisText } = gridColors(theme);

  if (!shocksData || !shocksData.valid || !shocksData.regimes.length) {
    ctx.save();
    ctx.fillStyle = textMuted;
    ctx.font = `500 12px ${fontSans}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(
      shocksData?.reason || "No shock regimes available for this dataset.",
      width * 0.5,
      height * 0.5,
    );
    ctx.restore();
    return [];
  }

  const strategies = shocksData.strategies;
  const regimes = shocksData.regimes;
  const nReg = regimes.length;
  const nStrat = strategies.length;

  const valueOf = (entry) => {
    if (metric === "dd") return -entry.maxDrawdown * 100;
    if (metric === "sharpe") return entry.sharpe;
    return entry.netReturn * 100;
  };
  const fmtTick = (v) => {
    if (metric === "sharpe") return v.toFixed(1);
    const sign = v > 0 && metric === "ret" ? "+" : "";
    return `${sign}${Math.round(v)}%`;
  };
  const colorOf = (stratId) =>
    stratId === "__blend__" ? accentColor : getStrategyColor(stratId, theme);

  // Top compact strategy legend row
  const legendY = 14;
  ctx.save();
  ctx.font = `500 10px ${fontSans}`;
  ctx.textBaseline = "middle";
  ctx.textAlign = "left";
  let curX = 16;
  const maxLegendX = width - 16;
  strategies.forEach((st) => {
    const labelW = ctx.measureText(st.shortLabel).width;
    const itemW = 14 + labelW + 14;
    if (curX + itemW > maxLegendX) return;
    const col = colorOf(st.id);
    if (st.id === "equal_weight") {
      ctx.strokeStyle = col;
      ctx.lineWidth = 2;
      ctx.setLineDash([3, 2]);
      ctx.beginPath();
      ctx.moveTo(curX, legendY);
      ctx.lineTo(curX + 10, legendY);
      ctx.stroke();
      ctx.setLineDash([]);
    } else {
      ctx.fillStyle = col;
      ctx.beginPath();
      ctx.roundRect(curX, legendY - 4, 9, 8, 2);
      ctx.fill();
    }
    ctx.fillStyle = st.id === "__blend__" ? textPrimary : textSecondary;
    ctx.fillText(st.shortLabel, curX + 13, legendY);
    curX += itemW;
  });
  ctx.restore();

  const pad = { top: 34, right: 18, bottom: 44, left: 56 };
  const plotW = Math.max(120, width - pad.left - pad.right);
  const plotH = Math.max(110, height - pad.top - pad.bottom);

  let rawMin = 0;
  let rawMax = 0;
  regimes.forEach((rObj) => {
    rObj.entries.forEach((e) => {
      const v = valueOf(e);
      if (v < rawMin) rawMin = v;
      if (v > rawMax) rawMax = v;
    });
  });

  let yMin;
  let yMax;
  if (metric === "dd") {
    yMax = 0;
    yMin = Math.min(-10, rawMin * 1.14);
  } else {
    const span = Math.max(metric === "sharpe" ? 1.0 : 12.0, rawMax - rawMin);
    yMin = rawMin < 0 ? rawMin - span * 0.12 : 0;
    yMax = rawMax > 0 ? rawMax + span * 0.14 : span * 0.2;
  }

  const ticks = niceTicks(yMin, yMax, 5);
  yMin = Math.min(yMin, ticks[0]);
  yMax = Math.max(yMax, ticks[ticks.length - 1]);
  const yOf = (v) => pad.top + ((yMax - v) / Math.max(1e-9, yMax - yMin)) * plotH;
  const zeroY = yOf(0);

  // Alternating regime band shading
  const groupW = plotW / nReg;
  ctx.save();
  for (let g = 0; g < nReg; g += 1) {
    if (g % 2 === 1) {
      ctx.fillStyle =
        theme === "light"
          ? "rgba(15, 23, 42, 0.025)"
          : "rgba(255, 255, 255, 0.024)";
      ctx.fillRect(pad.left + g * groupW, pad.top, groupW, plotH);
    }
    if (g > 0) {
      ctx.strokeStyle = borderSubtle;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(pad.left + g * groupW + 0.5, pad.top);
      ctx.lineTo(pad.left + g * groupW + 0.5, pad.top + plotH);
      ctx.stroke();
    }
  }
  ctx.restore();

  // Horizontal gridlines & y-axis labels
  ctx.save();
  ctx.font = `10px ${fontMono}`;
  ctx.textBaseline = "middle";
  ticks.forEach((tv) => {
    const py = yOf(tv);
    const isZero = Math.abs(tv) < 1e-6;
    ctx.strokeStyle = isZero ? zeroColor : gridColor;
    ctx.lineWidth = isZero ? 1.3 : 1;
    ctx.beginPath();
    ctx.moveTo(pad.left, py);
    ctx.lineTo(pad.left + plotW, py);
    ctx.stroke();

    ctx.fillStyle = axisText;
    ctx.textAlign = "right";
    ctx.fillText(fmtTick(tv), pad.left - 8, py);
  });
  ctx.restore();

  // Grouped bars
  const hitBars = [];
  const innerPad = Math.max(10, Math.min(22, groupW * 0.1));
  const usableW = Math.max(24, groupW - innerPad * 2);
  const barGap = Math.max(2, Math.min(5, usableW * 0.03));
  const barW = Math.max(6, (usableW - barGap * (nStrat - 1)) / nStrat);

  for (let g = 0; g < nReg; g += 1) {
    const rObj = regimes[g];
    const gLeft = pad.left + g * groupW + innerPad;

    for (let s = 0; s < nStrat; s += 1) {
      const entry = rObj.entries[s];
      const val = valueOf(entry);
      const bx = gLeft + s * (barW + barGap);
      const vy = yOf(val);
      const by = Math.min(zeroY, vy);
      const bh = Math.max(1.5, Math.abs(vy - zeroY));
      const isHov =
        hoverShockBar !== null &&
        hoverShockBar.regIdx === g &&
        hoverShockBar.stratIdx === s;
      const isDim =
        hoverShockBar !== null && hoverShockBar.stratIdx !== s;

      hitBars.push({
        regIdx: g,
        stratIdx: s,
        x: bx - 1,
        y: pad.top,
        w: barW + 2,
        h: plotH,
        barTop: by,
        barBottom: by + bh,
        regime: rObj.regime,
        entry,
        ewEntry: rObj.ewEntry,
      });

      ctx.save();
      ctx.fillStyle = colorOf(entry.id);
      ctx.globalAlpha = isHov ? 1.0 : isDim ? 0.34 : 0.9;
      const radii = val >= 0 ? [3, 3, 0, 0] : [0, 0, 3, 3];
      ctx.beginPath();
      ctx.roundRect(bx, by, barW, bh, radii);
      ctx.fill();

      if (entry.id === "equal_weight") {
        ctx.strokeStyle = theme === "light" ? "#0f172a" : "#f8fafc";
        ctx.lineWidth = 1.1;
        ctx.setLineDash([3, 2]);
        ctx.stroke();
        ctx.setLineDash([]);
      } else if (isHov) {
        ctx.strokeStyle = textPrimary;
        ctx.lineWidth = 1.4;
        ctx.stroke();
      }

      if (isHov) {
        ctx.globalAlpha = 1.0;
        ctx.font = `600 9.5px ${fontMono}`;
        ctx.fillStyle = textPrimary;
        ctx.textAlign = "center";
        const valText =
          metric === "sharpe"
            ? val.toFixed(2)
            : `${val > 0 && metric === "ret" ? "+" : ""}${val.toFixed(1)}%`;
        const lblY =
          val >= 0
            ? Math.max(pad.top + 10, by - 5)
            : Math.min(pad.top + plotH - 6, by + bh + 10);
        ctx.textBaseline = val >= 0 ? "bottom" : "top";
        ctx.fillText(valText, bx + barW * 0.5, lblY);
      }
      ctx.restore();
    }

    // Regime group X-axis label & compact date window
    const cx = pad.left + (g + 0.5) * groupW;
    ctx.save();
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.font = `600 10.5px ${fontSans}`;
    ctx.fillStyle = textPrimary;
    ctx.fillText(rObj.regime.label, cx, pad.top + plotH + 8);
    ctx.font = `400 9px ${fontMono}`;
    ctx.fillStyle = textMuted;
    ctx.fillText(
      `${rObj.regime.startDate.slice(0, 7)} → ${rObj.regime.endDate.slice(0, 7)} (${rObj.regime.nDays}d)`,
      cx,
      pad.top + plotH + 23,
    );
    ctx.restore();
  }

  return hitBars;
}

/**
 * Render Quant Lab Exact Embargoed Walk-Forward CV chart:
 *   - Translucent vertical fold-winner bands colored by each fold's selected strategy
 *   - Bold stitched OOS curve (exact boundary switch costs) vs. dashed Equal-Weight OOS
 *   - Fold switch diamond markers & interactive crosshair returning plotBox geometry
 */
export function renderWalkForwardChart(
  ctx,
  width,
  height,
  { dates, wfData, strategyMetaById, theme, hoverIndex },
) {
  const fontMono = cssVar("--font-mono");
  const fontSans = cssVar("--font-sans");
  const textPrimary = cssVar("--text-primary");
  const textMuted = cssVar("--text-muted");
  const accent = cssVar("--accent");
  const borderStrong = cssVar("--border-strong");

  if (!wfData || !wfData.valid || !wfData.spliced) {
    ctx.fillStyle = textMuted;
    ctx.font = `12px ${fontSans}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(
      wfData?.reason ||
        "Embargoed Walk-Forward CV ledger not available for this dataset.",
      width / 2,
      height / 2,
    );
    return null;
  }

  const { spliced } = wfData;
  const { oosStart, nOos, oosCum, ewOosCum, folds } = spliced;
  const pad = { top: 30, right: 20, bottom: 32, left: 66 };
  const plotW = Math.max(80, width - pad.left - pad.right);
  const plotH = Math.max(80, height - pad.top - pad.bottom);

  let minV = 0;
  let maxV = 0;
  for (let i = 0; i < nOos; i += 1) {
    const v = oosCum[i];
    if (v < minV) minV = v;
    if (v > maxV) maxV = v;
    if (ewOosCum) {
      const ev = ewOosCum[i];
      if (ev < minV) minV = ev;
      if (ev > maxV) maxV = ev;
    }
  }
  const spanRaw = Math.max(0.05, maxV - minV);
  const dMin = minV - spanRaw * 0.08;
  const dMax = maxV + spanRaw * 0.14;
  const yTicks = niceTicks(dMin, dMax, 5);
  const yLo = Math.min(dMin, yTicks[0]);
  const yHi = Math.max(dMax, yTicks[yTicks.length - 1]);
  const ySpan = Math.max(1e-6, yHi - yLo);

  const xOf = (i) => pad.left + (i / Math.max(1, nOos - 1)) * plotW;
  const yOf = (v) => pad.top + plotH - ((v - yLo) / ySpan) * plotH;

  const { grid: gridColor, axisText } = gridColors(theme);
  const shortOf = (sid) =>
    (strategyMetaById && strategyMetaById.get(sid)?.short_label) || sid;

  // Determine hovered fold (if any)
  let hoverFoldIdx = -1;
  if (hoverIndex !== null && hoverIndex >= 0 && hoverIndex < nOos) {
    hoverFoldIdx = folds.findIndex(
      (f) => hoverIndex >= f.relStart && hoverIndex < f.relEnd,
    );
  }

  // 1. Colored vertical fold-winner bands
  folds.forEach((f, idx) => {
    const x0 = xOf(f.relStart);
    const x1 = xOf(Math.min(nOos - 1, f.relEnd - 1));
    const bandW = Math.max(2, (idx === folds.length - 1 ? pad.left + plotW : xOf(f.relEnd)) - x0);
    const col = getStrategyColor(f.winnerId, theme);
    const isHov = idx === hoverFoldIdx;

    ctx.save();
    ctx.fillStyle = col;
    ctx.globalAlpha = isHov
      ? theme === "light"
        ? 0.16
        : 0.18
      : theme === "light"
        ? 0.065
        : 0.085;
    ctx.fillRect(x0, pad.top, bandW, plotH);

    // Subtle fold boundary separator
    if (idx > 0) {
      ctx.globalAlpha = 0.45;
      ctx.strokeStyle = borderStrong;
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(x0, pad.top);
      ctx.lineTo(x0, pad.top + plotH);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Compact fold winner pill at top of band if wide enough
    if (bandW >= 38) {
      ctx.globalAlpha = isHov ? 1.0 : 0.85;
      ctx.font = `600 8.5px ${fontMono}`;
      ctx.fillStyle = col;
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      const lbl = truncateLabel(ctx, shortOf(f.winnerId), bandW - 6);
      ctx.fillText(lbl, x0 + bandW * 0.5, pad.top + 4);
    }
    ctx.restore();
    void x1;
  });

  // 2. Horizontal gridlines & Y-axis labels
  ctx.font = `10.5px ${fontMono}`;
  ctx.textBaseline = "middle";
  yTicks.forEach((t) => {
    const y = yOf(t);
    if (y < pad.top - 2 || y > pad.top + plotH + 2) return;
    const isZero = Math.abs(t) < 1e-6;
    ctx.strokeStyle = isZero ? borderStrong : gridColor;
    ctx.lineWidth = isZero ? 1.2 : 1;
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(pad.left + plotW, y);
    ctx.stroke();

    ctx.fillStyle = isZero ? textPrimary : axisText;
    ctx.textAlign = "right";
    ctx.fillText(fmtPct(t, 0, true), pad.left - 8, y);
  });

  // 3. X-axis date ticks
  const nXTicks = Math.min(7, Math.max(3, Math.floor(plotW / 105)));
  ctx.fillStyle = axisText;
  ctx.font = `10px ${fontMono}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (let k = 0; k < nXTicks; k += 1) {
    const i = Math.round((k * (nOos - 1)) / Math.max(1, nXTicks - 1));
    const dt = dates[oosStart + i] || "";
    ctx.fillText(dt.slice(0, 7), xOf(i), pad.top + plotH + 8);
  }

  // 4. Equal-Weight OOS dashed benchmark line
  if (ewOosCum) {
    ctx.save();
    ctx.strokeStyle = getStrategyColor("equal_weight", theme);
    ctx.lineWidth = 1.6;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    for (let i = 0; i < nOos; i += 1) {
      const px = xOf(i);
      const py = yOf(ewOosCum[i]);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.restore();
  }

  // 5. Stitched Walk-Forward Top-1 primary curve
  ctx.save();
  ctx.strokeStyle = accent;
  ctx.lineWidth = 2.4;
  ctx.lineJoin = "round";
  ctx.beginPath();
  for (let i = 0; i < nOos; i += 1) {
    const px = xOf(i);
    const py = yOf(oosCum[i]);
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.stroke();

  // Fold-switch markers (diamonds where strategy switched across fold boundary)
  folds.forEach((f, idx) => {
    if (idx === 0 || f.winnerId === folds[idx - 1].winnerId) return;
    const px = xOf(f.relStart);
    const py = yOf(oosCum[f.relStart]);
    ctx.fillStyle = getStrategyColor(f.winnerId, theme);
    ctx.strokeStyle = theme === "light" ? "#ffffff" : "#0b0f17";
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(px, py - 4.2);
    ctx.lineTo(px + 4.2, py);
    ctx.lineTo(px, py + 4.2);
    ctx.lineTo(px - 4.2, py);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
  });
  ctx.restore();

  // 6. Top-left compact legend
  ctx.save();
  ctx.font = `600 10px ${fontSans}`;
  ctx.textBaseline = "middle";
  ctx.textAlign = "left";
  const ly = 14;
  ctx.strokeStyle = accent;
  ctx.lineWidth = 2.4;
  ctx.beginPath();
  ctx.moveTo(pad.left, ly);
  ctx.lineTo(pad.left + 14, ly);
  ctx.stroke();
  ctx.fillStyle = textPrimary;
  ctx.fillText("Walk-Forward Top-1 (Stitched OOS)", pad.left + 19, ly);

  const ewLegX = pad.left + 216;
  ctx.strokeStyle = getStrategyColor("equal_weight", theme);
  ctx.lineWidth = 1.6;
  ctx.setLineDash([4, 3]);
  ctx.beginPath();
  ctx.moveTo(ewLegX, ly);
  ctx.lineTo(ewLegX + 14, ly);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = textMuted;
  ctx.fillText("Equal-Weight (OOS)", ewLegX + 19, ly);

  const swLegX = ewLegX + 148;
  if (swLegX + 120 < width - pad.right) {
    ctx.fillStyle = accent;
    ctx.beginPath();
    ctx.moveTo(swLegX + 4, ly - 3.5);
    ctx.lineTo(swLegX + 7.5, ly);
    ctx.lineTo(swLegX + 4, ly + 3.5);
    ctx.lineTo(swLegX + 0.5, ly);
    ctx.closePath();
    ctx.fill();
    ctx.fillStyle = textMuted;
    ctx.fillText("Fold Switch (real tx cost)", swLegX + 12, ly);
  }
  ctx.restore();

  // 7. Interactive hover crosshair
  if (hoverIndex !== null && hoverIndex >= 0 && hoverIndex < nOos) {
    const hx = xOf(hoverIndex);
    ctx.save();
    ctx.strokeStyle = borderStrong;
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(hx, pad.top);
    ctx.lineTo(hx, pad.top + plotH);
    ctx.stroke();
    ctx.setLineDash([]);

    const drawDot = (val, col) => {
      const py = yOf(val);
      ctx.fillStyle = col;
      ctx.strokeStyle = theme === "light" ? "#ffffff" : "#0b0f17";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(hx, py, 4.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    };
    if (ewOosCum) drawDot(ewOosCum[hoverIndex], getStrategyColor("equal_weight", theme));
    drawDot(oosCum[hoverIndex], accent);
    ctx.restore();
  }

  return {
    pad,
    plotW,
    plotH,
    startIdx: 0,
    endIdx: nOos - 1,
  };
}

/**
 * Render Quant Lab Live Multi-Factor Attribution Dual-Panel Canvas2D view:
 *   - Left (52%): Arithmetic Annualized Return Attribution Waterfall
 *                 (Alpha + sum_k beta_k * mean(f_k) = Annualized Excess Return)
 *   - Right (48%): Factor Betas with 95% Symmetrized Newey-West HAC Confidence Whiskers
 *
 * Returns hit-testable `{ waterfallBars, betaRows }` geometry for hover tooltips.
 */
export function renderFactorAttribution(
  ctx,
  width,
  height,
  { attrData, targetLabel, factorModelType, theme, hoverFactorItem },
) {
  const fontMono = cssVar("--font-mono");
  const fontSans = cssVar("--font-sans");
  const textPrimary = cssVar("--text-primary");
  const textSecondary = cssVar("--text-secondary");
  const textMuted = cssVar("--text-muted");
  const borderSubtle = cssVar("--border-subtle");
  const borderStrong = cssVar("--border-strong");
  const posColor = cssVar("--positive");
  const negColor = cssVar("--negative");
  const accentColor = cssVar("--accent");
  const { grid: gridColor, axisText } = gridColors(theme);

  if (!attrData || !attrData.valid) {
    ctx.fillStyle = textMuted;
    ctx.font = `12px ${fontSans}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(
      attrData?.reason || "Loading factor returns for HAC attribution...",
      width / 2,
      height / 2,
    );
    return { waterfallBars: [], betaRows: [] };
  }

  const splitX = Math.round(width * 0.52);

  // Subtle vertical panel divider
  ctx.save();
  ctx.strokeStyle = borderSubtle;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(splitX, 14);
  ctx.lineTo(splitX, height - 14);
  ctx.stroke();
  ctx.restore();

  // =========================================================================
  // LEFT PANEL: Arithmetic Annualized Excess Return Waterfall
  // =========================================================================
  const lPad = { top: 34, right: 18, bottom: 42, left: 54 };
  const lPlotW = Math.max(80, splitX - lPad.left - lPad.right);
  const lPlotH = Math.max(80, height - lPad.top - lPad.bottom);

  const wfSteps = [
    {
      kind: "alpha",
      id: "ALPHA",
      label: "Alpha",
      fullLabel: "Alpha (Idiosyncratic)",
      val: attrData.annualizedAlpha * 100,
      se: attrData.annualizedAlphaSeHac * 100,
      tStat: attrData.alphaTStat,
      pValue: attrData.alphaPValue,
      beta: null,
      factorMeanAnn: null,
    },
    ...attrData.exposures.map((exp) => ({
      kind: "factor",
      id: exp.id,
      label: exp.id,
      fullLabel: exp.label,
      val: exp.annualizedReturnContrib * 100,
      se: exp.seHac,
      tStat: exp.tStat,
      pValue: exp.pValue,
      beta: exp.beta,
      factorMeanAnn: exp.factorAnnualizedMean * 100,
    })),
    {
      kind: "total",
      id: "EXCESS",
      label: "Excess/yr",
      fullLabel: "Total Excess Return (Arith.)",
      val: attrData.annualizedExcessReturn * 100,
      se: null,
      tStat: null,
      pValue: null,
      beta: null,
      factorMeanAnn: null,
    },
  ];

  // Compute cumulative bridge coordinates [yStart, yEnd]
  let running = 0;
  let wfMin = 0;
  let wfMax = 0;
  const wfCoords = wfSteps.map((step) => {
    let lo;
    let hi;
    if (step.kind === "total") {
      lo = 0;
      hi = step.val;
    } else {
      lo = running;
      hi = running + step.val;
      running = hi;
    }
    wfMin = Math.min(wfMin, lo, hi);
    wfMax = Math.max(wfMax, lo, hi);
    return { ...step, startPct: lo, endPct: hi };
  });

  const wfSpanRaw = Math.max(2.0, wfMax - wfMin);
  const wfTicks = niceTicks(
    wfMin - wfSpanRaw * 0.16,
    wfMax + wfSpanRaw * 0.2,
    5,
  );
  const wyLo = Math.min(wfMin - wfSpanRaw * 0.14, wfTicks[0]);
  const wyHi = Math.max(wfMax + wfSpanRaw * 0.18, wfTicks[wfTicks.length - 1]);
  const wySpan = Math.max(1e-6, wyHi - wyLo);
  const wyOf = (pct) => lPad.top + lPlotH - ((pct - wyLo) / wySpan) * lPlotH;
  const wyZero = wyOf(0);

  // Left title
  ctx.save();
  ctx.font = `600 11px ${fontSans}`;
  ctx.fillStyle = textPrimary;
  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  ctx.fillText(
    truncateLabel(
      ctx,
      `Return Waterfall (%/yr) · ${targetLabel}`,
      splitX - lPad.left - 12,
    ),
    lPad.left,
    10,
  );
  ctx.restore();

  // Horizontal gridlines on left panel
  ctx.font = `10px ${fontMono}`;
  ctx.textBaseline = "middle";
  wfTicks.forEach((t) => {
    const y = wyOf(t);
    if (y < lPad.top - 2 || y > lPad.top + lPlotH + 2) return;
    const isZero = Math.abs(t) < 1e-6;
    ctx.strokeStyle = isZero ? borderStrong : gridColor;
    ctx.lineWidth = isZero ? 1.3 : 1;
    ctx.beginPath();
    ctx.moveTo(lPad.left, y);
    ctx.lineTo(lPad.left + lPlotW, y);
    ctx.stroke();

    ctx.fillStyle = isZero ? textPrimary : axisText;
    ctx.textAlign = "right";
    const sgn = t > 0 ? "+" : "";
    ctx.fillText(`${sgn}${t.toFixed(Math.abs(t) < 10 ? 1 : 0)}%`, lPad.left - 7, y);
  });

  const nCols = wfCoords.length;
  const slotW = lPlotW / nCols;
  const barW = Math.max(18, Math.min(48, slotW * 0.62));
  const waterfallBars = [];

  wfCoords.forEach((c, idx) => {
    const cx = lPad.left + (idx + 0.5) * slotW;
    const bx = cx - barW * 0.5;
    const yA = wyOf(c.startPct);
    const yB = wyOf(c.endPct);
    const topY = Math.min(yA, yB);
    const barH = Math.max(2.5, Math.abs(yB - yA));
    const isHov =
      hoverFactorItem &&
      hoverFactorItem.panel === "waterfall" &&
      hoverFactorItem.idx === idx;

    waterfallBars.push({
      panel: "waterfall",
      idx,
      x: bx - 4,
      y: lPad.top,
      w: barW + 8,
      h: lPlotH,
      data: c,
    });

    // Connector line from previous step end to this step start
    if (idx > 0 && idx < nCols - 1) {
      const prevCx = lPad.left + (idx - 0.5) * slotW;
      ctx.save();
      ctx.strokeStyle = borderStrong;
      ctx.lineWidth = 1;
      ctx.setLineDash([2, 2]);
      ctx.beginPath();
      ctx.moveTo(prevCx + barW * 0.5, yA);
      ctx.lineTo(bx, yA);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.restore();
    } else if (idx === nCols - 1) {
      const prevCx = lPad.left + (idx - 0.5) * slotW;
      ctx.save();
      ctx.strokeStyle = borderStrong;
      ctx.lineWidth = 1;
      ctx.setLineDash([2, 2]);
      ctx.beginPath();
      ctx.moveTo(prevCx + barW * 0.5, yB);
      ctx.lineTo(bx, yB);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.restore();
    }

    ctx.save();
    if (c.kind === "total") {
      ctx.fillStyle = accentColor;
      ctx.globalAlpha = isHov ? 0.96 : 0.78;
    } else if (c.kind === "alpha") {
      ctx.fillStyle = c.val >= 0 ? posColor : negColor;
      ctx.globalAlpha = isHov ? 1.0 : 0.92;
    } else {
      ctx.fillStyle = c.val >= 0 ? posColor : negColor;
      ctx.globalAlpha = isHov ? 0.98 : 0.68;
    }
    ctx.beginPath();
    ctx.roundRect(bx, topY, barW, barH, 3);
    ctx.fill();

    if (isHov || c.kind === "total") {
      ctx.globalAlpha = 1.0;
      ctx.strokeStyle = isHov ? textPrimary : accentColor;
      ctx.lineWidth = isHov ? 1.5 : 1.1;
      ctx.stroke();
    }

    // Value label above positive / below negative bar
    ctx.globalAlpha = 1.0;
    ctx.font = `${isHov ? "700" : "600"} 9.5px ${fontMono}`;
    ctx.fillStyle = isHov
      ? textPrimary
      : c.kind === "total"
        ? accentColor
        : c.val >= 0
          ? posColor
          : negColor;
    ctx.textAlign = "center";
    const sgn = c.val > 0 ? "+" : "";
    const valStr = `${sgn}${c.val.toFixed(1)}%`;
    if (c.val >= 0) {
      ctx.textBaseline = "bottom";
      ctx.fillText(valStr, cx, Math.max(lPad.top + 10, topY - 4));
    } else {
      ctx.textBaseline = "top";
      ctx.fillText(valStr, cx, Math.min(lPad.top + lPlotH - 10, topY + barH + 4));
    }

    // Bottom X label
    ctx.fillStyle = isHov ? textPrimary : textSecondary;
    ctx.font = `${c.kind === "total" || c.kind === "alpha" ? "600" : "500"} 9.8px ${fontMono}`;
    ctx.textBaseline = "top";
    ctx.fillText(c.label, cx, lPad.top + lPlotH + 8);
    ctx.restore();
  });

  // Left footnote
  ctx.save();
  ctx.font = `400 9px ${fontMono}`;
  ctx.fillStyle = textMuted;
  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";
  ctx.fillText(
    "Arithmetic excess-return identity: α + Σ β_k·E[f_k] ≡ Excess/yr",
    lPad.left + lPlotW * 0.5,
    height - 5,
  );
  ctx.restore();
  void wyZero;

  // =========================================================================
  // RIGHT PANEL: Factor Betas (β_k) with 95% Newey-West HAC Whiskers
  // =========================================================================
  const rPad = { top: 34, right: 56, bottom: 42, left: 124 };
  const rLeft = splitX + rPad.left;
  const rPlotW = Math.max(80, width - rLeft - rPad.right);
  const rPlotH = Math.max(80, height - rPad.top - rPad.bottom);

  const exposures = attrData.exposures;
  let bMin = -0.15;
  let bMax = 0.25;
  exposures.forEach((e) => {
    const ci = 1.96 * e.seHac;
    bMin = Math.min(bMin, e.beta - ci);
    bMax = Math.max(bMax, e.beta + ci);
  });
  const bSpanRaw = Math.max(0.4, bMax - bMin);
  const bTicks = niceTicks(bMin - bSpanRaw * 0.12, bMax + bSpanRaw * 0.14, 5);
  const bxLo = Math.min(bMin - bSpanRaw * 0.1, bTicks[0]);
  const bxHi = Math.max(bMax + bSpanRaw * 0.14, bTicks[bTicks.length - 1]);
  const bxSpan = Math.max(1e-6, bxHi - bxLo);
  const bxOf = (b) => rLeft + ((b - bxLo) / bxSpan) * rPlotW;
  const bxZero = bxOf(0);

  // Right title
  ctx.save();
  ctx.font = `600 11px ${fontSans}`;
  ctx.fillStyle = textPrimary;
  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  const modelTag =
    factorModelType === "macro_etf" ? "4-Factor Macro" : "3-Factor Style";
  ctx.fillText(
    `Factor Betas ± 95% HAC CI (${modelTag})`,
    splitX + 14,
    10,
  );
  ctx.restore();

  // Vertical gridlines & X-axis beta labels
  ctx.font = `10px ${fontMono}`;
  ctx.textBaseline = "top";
  bTicks.forEach((t) => {
    const x = bxOf(t);
    if (x < rLeft - 2 || x > rLeft + rPlotW + 2) return;
    const isZero = Math.abs(t) < 1e-6;
    ctx.strokeStyle = isZero ? borderStrong : gridColor;
    ctx.lineWidth = isZero ? 1.4 : 1;
    ctx.beginPath();
    ctx.moveTo(x, rPad.top);
    ctx.lineTo(x, rPad.top + rPlotH);
    ctx.stroke();

    ctx.fillStyle = isZero ? textPrimary : axisText;
    ctx.textAlign = "center";
    const sgn = t > 0 ? "+" : "";
    ctx.fillText(`${sgn}${t.toFixed(1)}`, x, rPad.top + rPlotH + 8);
  });

  // Crisp zero beta axis
  ctx.strokeStyle = borderStrong;
  ctx.lineWidth = 1.4;
  ctx.beginPath();
  ctx.moveTo(bxZero, rPad.top);
  ctx.lineTo(bxZero, rPad.top + rPlotH);
  ctx.stroke();

  const nRows = exposures.length;
  const maxRowH = 52;
  const rowH = Math.min(maxRowH, rPlotH / Math.max(1, nRows));
  const totalRowsH = rowH * nRows;
  const startY = rPad.top + Math.max(0, (rPlotH - totalRowsH) * 0.5);
  const bBarH = Math.max(12, Math.min(20, rowH * 0.44));
  const betaRows = [];

  const compactFactorLabel = (raw) => {
    if (raw.startsWith("Trend (")) return "Trend (63d Mom)";
    if (raw.startsWith("Low-Vol (")) return "Low-Vol (63d IV)";
    return raw;
  };

  exposures.forEach((exp, idx) => {
    const yTop = startY + idx * rowH;
    const yCenter = yTop + rowH * 0.5;
    const isHov =
      hoverFactorItem &&
      hoverFactorItem.panel === "beta" &&
      hoverFactorItem.idx === idx;
    const isSig = exp.pValue < 0.05;
    const sigStars = exp.pValue < 0.01 ? "**" : isSig ? "*" : "";

    betaRows.push({
      panel: "beta",
      idx,
      x: splitX + 6,
      y: yTop,
      w: width - splitX - 12,
      h: rowH,
      data: exp,
    });

    if (isHov) {
      ctx.save();
      ctx.fillStyle =
        theme === "light"
          ? "rgba(37, 99, 235, 0.07)"
          : "rgba(122, 179, 255, 0.10)";
      ctx.fillRect(splitX + 8, yTop + 2, width - splitX - 16, rowH - 4);
      ctx.restore();
    }

    // Factor label on left of right panel
    ctx.save();
    ctx.font = `${isHov ? "600" : "500"} 10.5px ${fontSans}`;
    ctx.fillStyle = isHov ? textPrimary : textSecondary;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(
      truncateLabel(ctx, compactFactorLabel(exp.label), rPad.left - 14),
      rLeft - 10,
      yCenter,
    );

    // Diverging Beta bar around 0
    const xEnd = bxOf(exp.beta);
    const xBar = Math.min(bxZero, xEnd);
    const wBar = Math.abs(xEnd - bxZero);
    const isPos = exp.beta >= 0;
    if (wBar > 0.5) {
      ctx.fillStyle = isPos ? accentColor : negColor;
      ctx.globalAlpha = isHov ? 0.96 : isSig ? 0.78 : 0.42;
      ctx.beginPath();
      ctx.roundRect(
        xBar,
        yCenter - bBarH * 0.5,
        wBar,
        bBarH,
        isPos ? [0, 3, 3, 0] : [3, 0, 0, 3],
      );
      ctx.fill();
    }

    // 95% HAC Confidence Whisker (±1.96 * SE_HAC)
    const ci = 1.96 * exp.seHac;
    const xLo = bxOf(exp.beta - ci);
    const xHi = bxOf(exp.beta + ci);
    ctx.globalAlpha = isHov ? 1.0 : 0.92;
    ctx.strokeStyle = textPrimary;
    ctx.lineWidth = isHov ? 1.8 : 1.4;
    ctx.beginPath();
    ctx.moveTo(xLo, yCenter);
    ctx.lineTo(xHi, yCenter);
    ctx.moveTo(xLo, yCenter - 5);
    ctx.lineTo(xLo, yCenter + 5);
    ctx.moveTo(xHi, yCenter - 5);
    ctx.lineTo(xHi, yCenter + 5);
    ctx.stroke();

    // Point estimate dot
    ctx.fillStyle = isPos ? accentColor : negColor;
    ctx.strokeStyle = theme === "light" ? "#ffffff" : "#0b0f17";
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.arc(xEnd, yCenter, 3.6, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    // Compact numeric beta label cleanly right of whisker (using right margin headroom)
    const bSign = exp.beta >= 0 ? "+" : "";
    const bLbl = `${bSign}${exp.beta.toFixed(2)}${sigStars}`;
    ctx.font = `${isHov ? "700" : "600"} 9.5px ${fontMono}`;
    ctx.fillStyle = isHov ? textPrimary : isSig ? textPrimary : textMuted;
    ctx.textBaseline = "middle";
    const rightSpace = width - 6 - xHi;
    if (rightSpace >= 42) {
      ctx.textAlign = "left";
      ctx.fillText(bLbl, xHi + 6, yCenter);
    } else {
      ctx.textAlign = "right";
      ctx.fillText(bLbl, Math.max(rLeft + 34, xLo - 6), yCenter);
    }
    ctx.restore();
  });

  // Right footnote
  ctx.save();
  ctx.font = `400 9px ${fontMono}`;
  ctx.fillStyle = textMuted;
  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";
  ctx.fillText(
    `NW HAC Lag=${attrData.nwLag} · N=${attrData.nObs}d · * p<0.05  ** p<0.01`,
    rLeft + rPlotW * 0.5,
    height - 5,
  );
  ctx.restore();

  return { waterfallBars, betaRows };
}

