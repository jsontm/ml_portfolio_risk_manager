/**
 * Canvas2D chart renderers and accessible theme-aware palettes for all
 * explorer views: Return (Wealth & Numeraire Alpha E-Process), Drawdown,
 * 63d Rolling Sharpe, Weekly Allocation, Risk-Return Frontier, Custom Blend
 * Composer, and Stationary Block-Bootstrap Stress Fan.
 */

import { fmtEVal, fmtPct, niceLogTicks, niceTicks } from "./math.js";

// Accessible, theme-aware strategy palettes across all 28 strategies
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
  online_erc: "#34d399",
  online_schur: "#fcd34d",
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
  online_erc: "#059669",
  online_schur: "#92400e",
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
      for (let i = startIdx; i <= endIdx; i += 1) {
        ctx.lineTo(xOf(i), yOf(ddAci[i] * 100));
      }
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
          s.id === "online_schur"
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

  const pad = { top: 20, right: 24, bottom: 34, left: 54 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;
  const plotBox = { pad, plotW, plotH, startIdx: 0, endIdx: n - 1 };

  const xOf = (idx) => pad.left + (idx / Math.max(1, n - 1)) * plotW;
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

  const gridColor =
    theme === "light" ? "rgba(16, 22, 34, 0.14)" : "rgba(255, 255, 255, 0.14)";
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
    for (let i = 0; i < length; i += 1) {
      const px = xOf(i);
      const py = yOf(comp.cum[i] * 100);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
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
  for (let i = 0; i < length; i += 1) {
    const px = xOf(i);
    const py = yOf(ewCum[i] * 100);
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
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
  for (let i = 0; i < length; i += 1) {
    const px = xOf(i);
    const py = yOf(blendCum[i] * 100);
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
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
      const ratio =
        weightPct > 0.05 ? riskPct / weightPct : riskPct === 0 ? 0 : null;
      return {
        ticker,
        weightPct,
        riskPct,
        ratio,
        isHedge: riskPct < -0.05,
      };
    })
    .sort((a, b) => b.riskPct - a.riskPct || b.weightPct - a.weightPct);

  const d = items.length;
  const pad = { top: 22, right: 56, bottom: 30, left: 66 };
  const plotW = Math.max(80, width - pad.left - pad.right);
  const plotH = Math.max(80, height - pad.top - pad.bottom);

  const rawMin = Math.min(0, ...items.map((it) => it.riskPct));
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

    // 1. Capital Weight bar (always >= 0, extending right of 0%)
    const wEnd = xOf(it.weightPct);
    const wLen = Math.max(0, wEnd - xZero);
    if (wLen > 0.4) {
      ctx.save();
      ctx.fillStyle = colors.weight;
      ctx.globalAlpha = isHovered ? 0.98 : 0.8;
      ctx.beginPath();
      ctx.roundRect(xZero, yWBar, wLen, barH, [0, 2.5, 2.5, 0]);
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
