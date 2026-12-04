/**
 * Pure computational math, sequential e-process, blend synthesis, and
 * stationary block-bootstrap routines for the interactive explorer.
 *
 * Zero DOM access and zero external dependencies (native ES module).
 */

export function fmtPct(val, decimals = 1, signed = true) {
  if (val === null || val === undefined || !Number.isFinite(val)) {
    return "n/a";
  }
  const pct = val * 100;
  const sign = signed && pct > 0 ? "+" : "";
  return `${sign}${pct.toFixed(decimals)}%`;
}

export function fmtNum(val, decimals = 2) {
  if (val === null || val === undefined || !Number.isFinite(val)) {
    return "n/a";
  }
  return val.toFixed(decimals);
}

export function fmtEVal(val) {
  if (val === null || val === undefined || !Number.isFinite(val)) {
    return "n/a";
  }
  if (val >= 1000) return `${val.toExponential(1)}×`;
  if (val >= 100) return `${val.toFixed(0)}×`;
  if (val >= 10) return `${val.toFixed(1)}×`;
  return `${val.toFixed(2)}×`;
}

export function decodeTrace(rawInt, scale = 10000, isDelta = false) {
  const n = rawInt ? rawInt.length : 0;
  const out = new Float64Array(n);
  if (isDelta) {
    let acc = 0;
    for (let i = 0; i < n; i += 1) {
      acc += rawInt[i];
      out[i] = acc / scale;
    }
  } else {
    for (let i = 0; i < n; i += 1) {
      out[i] = rawInt[i] / scale;
    }
  }
  return out;
}

/**
 * Reconstruct daily risk-free returns from delta-encoded annualized basis points
 * (``rf_ann_bps_delta``) matching backend ``AlignedStockDataset`` conventions.
 */
export function decodeRiskFreeDaily(rfAnnBpsDelta, tradingDays = 252) {
  if (!Array.isArray(rfAnnBpsDelta) || rfAnnBpsDelta.length === 0) {
    return null;
  }
  const n = rfAnnBpsDelta.length;
  const out = new Float64Array(n);
  const invTd = 1.0 / tradingDays;
  let accBps = 0;
  for (let i = 0; i < n; i += 1) {
    accBps += rfAnnBpsDelta[i];
    const ann = Math.max(-0.9999, accBps / 10000.0);
    out[i] = Math.pow(1.0 + ann, invTd) - 1.0;
  }
  return out;
}

export function computeDailyReturns(cumTrace) {
  const n = cumTrace.length;
  const daily = new Float64Array(n);
  let prevW = 1.0;
  for (let i = 0; i < n; i += 1) {
    const w = Math.max(1e-9, 1.0 + cumTrace[i]);
    daily[i] = w / prevW - 1.0;
    prevW = w;
  }
  return daily;
}

export function computeDrawdownSeries(cumTrace) {
  const n = cumTrace.length;
  const dd = new Float64Array(n);
  let peak = 1.0;
  for (let i = 0; i < n; i += 1) {
    const wealth = 1.0 + cumTrace[i];
    if (wealth > peak) peak = wealth;
    dd[i] = peak > 0 ? wealth / peak - 1.0 : -1.0;
  }
  return dd;
}

export function computeRollingSharpeSeries(
  cumTrace,
  windowSize = 63,
  rfDaily = null,
) {
  const daily = computeDailyReturns(cumTrace);
  const n = daily.length;
  const sharpe = new Float64Array(n);
  const sqrt252 = Math.sqrt(252);
  let sum = 0;
  let sumSq = 0;

  for (let i = 0; i < n; i += 1) {
    const rf = rfDaily && i < rfDaily.length ? rfDaily[i] : 0.0;
    const r = daily[i] - rf;
    sum += r;
    sumSq += r * r;
    if (i >= windowSize) {
      const oldRf =
        rfDaily && i - windowSize < rfDaily.length ? rfDaily[i - windowSize] : 0.0;
      const old = daily[i - windowSize] - oldRf;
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
  return sharpe;
}

/**
 * Exact telescoping Numeraire Relative Wealth E-Process:
 *   E_t = W_t^strat / W_t^EW
 * When startIdx > 0 (zoomed regime window), rebases both wealth curves to 1.0
 * immediately prior to startIdx so E_t tracks anytime-valid evidence accumulated
 * over the active window while preserving exact parity with backend float64
 * e_value_vs_ew on full windows (startIdx === 0).
 */
export function computeNumeraireEProcess(cumTrace, ewCumTrace, startIdx = 0) {
  const n = Math.min(cumTrace.length, ewCumTrace.length);
  const out = new Float64Array(n);
  const baseS =
    startIdx > 0 ? Math.max(1e-9, 1.0 + cumTrace[startIdx - 1]) : 1.0;
  const baseE =
    startIdx > 0 ? Math.max(1e-9, 1.0 + ewCumTrace[startIdx - 1]) : 1.0;

  for (let i = 0; i < n; i += 1) {
    const relS = Math.max(1e-9, 1.0 + cumTrace[i]) / baseS;
    const relE = Math.max(1e-9, 1.0 + ewCumTrace[i]) / baseE;
    out[i] = Math.max(1e-4, relS / relE);
  }
  return out;
}

export function computeWindowMetrics(
  dailyReturns,
  ewDailyReturns = null,
  rfDaily = null,
) {
  const n = dailyReturns.length;
  if (n === 0) {
    return {
      netReturn: 0,
      cagr: 0,
      vol: 0,
      sharpe: 0,
      maxDrawdown: 0,
      numeraireE: 1,
      maxNumeraireE: 1,
    };
  }

  let wealth = 1.0;
  let peak = 1.0;
  let maxDd = 0.0;
  let sum = 0.0;
  let sumEx = 0.0;
  let ewWealth = 1.0;
  let maxE = 1.0;

  for (let i = 0; i < n; i += 1) {
    const r = dailyReturns[i];
    const rf = rfDaily && i < rfDaily.length ? rfDaily[i] : 0.0;
    sum += r;
    sumEx += r - rf;
    wealth *= Math.max(1e-9, 1.0 + r);
    if (wealth > peak) peak = wealth;
    const dd = peak > 0 ? 1.0 - wealth / peak : 1.0;
    if (dd > maxDd) maxDd = dd;

    if (ewDailyReturns && i < ewDailyReturns.length) {
      ewWealth *= Math.max(1e-9, 1.0 + ewDailyReturns[i]);
      const eCur = wealth / Math.max(1e-9, ewWealth);
      if (eCur > maxE) maxE = eCur;
    }
  }

  const mean = sum / n;
  const meanEx = sumEx / n;
  let varSum = 0.0;
  let varExSum = 0.0;
  for (let i = 0; i < n; i += 1) {
    const r = dailyReturns[i];
    const rf = rfDaily && i < rfDaily.length ? rfDaily[i] : 0.0;
    const d = r - mean;
    const dEx = r - rf - meanEx;
    varSum += d * d;
    varExSum += dEx * dEx;
  }
  const std = n > 1 ? Math.sqrt(varSum / (n - 1)) : 0.0;
  const stdEx = n > 1 ? Math.sqrt(varExSum / (n - 1)) : 0.0;
  const sqrt252 = Math.sqrt(252);
  const vol = std * sqrt252;
  const sharpe = stdEx > 1e-10 ? (meanEx / stdEx) * sqrt252 : 0.0;
  const netReturn = wealth - 1.0;
  const cagr = wealth > 0 ? Math.pow(wealth, 252 / n) - 1.0 : -1.0;
  const numeraireE = ewDailyReturns ? wealth / Math.max(1e-9, ewWealth) : 1.0;

  return {
    netReturn,
    cagr,
    vol,
    sharpe,
    maxDrawdown: maxDd,
    numeraireE,
    maxNumeraireE: maxE,
  };
}

/**
 * Normalize an array of blend slots ({ id, rawWeight }) so weights sum to 1.0.
 */
export function normalizeAllocations(slots) {
  const clean = slots.filter((s) => s && s.id);
  if (clean.length === 0) return [];
  const total = clean.reduce(
    (acc, s) => acc + Math.max(0, Number(s.rawWeight) || 0),
    0,
  );
  if (total <= 1e-12) {
    const eq = 1.0 / clean.length;
    return clean.map((s) => ({ ...s, weight: eq }));
  }
  return clean.map((s) => ({
    ...s,
    weight: Math.max(0, Number(s.rawWeight) || 0) / total,
  }));
}

/**
 * Synthesize a live custom portfolio blend from pre-exported strategy traces
 * over [startIdx, endIdx] in either daily-rebalanced or buy-and-hold mode.
 */
export function synthesizeCustomBlend(
  getTraceFn,
  slots,
  mode = "daily_rebal",
  startIdx = 0,
  endIdx = null,
  rfDailyFull = null,
) {
  const normalized = normalizeAllocations(slots);
  const ewTrace = getTraceFn("equal_weight");
  if (!ewTrace || ewTrace.length === 0 || normalized.length === 0) {
    return null;
  }

  const nFull = ewTrace.length;
  const sIdx = Math.max(0, Math.min(nFull - 1, startIdx));
  const eIdx =
    endIdx === null ? nFull - 1 : Math.max(sIdx, Math.min(nFull - 1, endIdx));
  const len = eIdx - sIdx + 1;

  const ewFullDaily = computeDailyReturns(ewTrace);
  const ewDaily = new Float64Array(len);
  const ewCum = new Float64Array(len);
  const ewBase = sIdx > 0 ? Math.max(1e-9, 1.0 + ewTrace[sIdx - 1]) : 1.0;
  for (let i = 0; i < len; i += 1) {
    ewDaily[i] = ewFullDaily[sIdx + i];
    ewCum[i] = Math.max(1e-9, 1.0 + ewTrace[sIdx + i]) / ewBase - 1.0;
  }

  const rfWin =
    rfDailyFull && rfDailyFull.length >= eIdx + 1
      ? rfDailyFull.subarray(sIdx, eIdx + 1)
      : null;

  const components = normalized.map((slot) => {
    const tr = getTraceFn(slot.id);
    const fullDaily = computeDailyReturns(tr);
    const base = sIdx > 0 ? Math.max(1e-9, 1.0 + tr[sIdx - 1]) : 1.0;
    const winCum = new Float64Array(len);
    const winDaily = new Float64Array(len);
    for (let i = 0; i < len; i += 1) {
      winDaily[i] = fullDaily[sIdx + i];
      winCum[i] = Math.max(1e-9, 1.0 + tr[sIdx + i]) / base - 1.0;
    }
    return {
      id: slot.id,
      weight: slot.weight,
      cum: winCum,
      daily: winDaily,
    };
  });

  const blendDaily = new Float64Array(len);
  const blendCum = new Float64Array(len);

  if (mode === "buy_and_hold") {
    let prevW = 1.0;
    for (let i = 0; i < len; i += 1) {
      let w = 0.0;
      for (let k = 0; k < components.length; k += 1) {
        w += components[k].weight * (1.0 + components[k].cum[i]);
      }
      w = Math.max(1e-9, w);
      blendCum[i] = w - 1.0;
      blendDaily[i] = w / prevW - 1.0;
      prevW = w;
    }
  } else {
    let w = 1.0;
    for (let i = 0; i < len; i += 1) {
      let r = 0.0;
      for (let k = 0; k < components.length; k += 1) {
        r += components[k].weight * components[k].daily[i];
      }
      blendDaily[i] = r;
      w *= Math.max(1e-9, 1.0 + r);
      blendCum[i] = w - 1.0;
    }
  }

  const metrics = computeWindowMetrics(blendDaily, ewDaily, rfWin);
  const ewMetrics = computeWindowMetrics(ewDaily, ewDaily, rfWin);

  return {
    startIdx: sIdx,
    endIdx: eIdx,
    length: len,
    mode,
    components,
    blendCum,
    blendDaily,
    ewCum,
    ewDaily,
    rfWin,
    metrics,
    ewMetrics,
  };
}

/** Deterministic fast 32-bit PRNG (Mulberry32) for reproducible bootstrap paths. */
export function mulberry32(seed) {
  let a = seed >>> 0;
  return function nextRand() {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function quantileSorted(sortedArr, q) {
  const n = sortedArr.length;
  if (n === 0) return 0;
  if (n === 1) return sortedArr[0];
  const pos = q * (n - 1);
  const lo = Math.floor(pos);
  const hi = Math.min(n - 1, lo + 1);
  const frac = pos - lo;
  return sortedArr[lo] + frac * (sortedArr[hi] - sortedArr[lo]);
}

/**
 * Paired Politis & Romano (1994) Stationary Block Bootstrap stress simulator.
 * Resamples identical geometric block indices (mean length L) simultaneously for
 * focal and Equal-Weight daily returns to preserve volatility clustering and
 * cross-sectional market correlation.
 */
export function runStationaryBlockBootstrap(
  focalDaily,
  ewDaily,
  {
    nPaths = 200,
    meanBlockLength = 10,
    seed = 20260401,
    minObs = 40,
    rfDaily = null,
  } = {},
) {
  const n = Math.min(focalDaily.length, ewDaily.length);
  if (n < minObs) {
    return {
      valid: false,
      nObs: n,
      minObs,
      reason: `Window has ${n} trading days; Stationary Block Bootstrap requires at least ${minObs} days.`,
    };
  }

  const pRestart = 1.0 / Math.max(1.0, meanBlockLength);
  const rand = mulberry32(seed);

  // Sample grid for smooth O(nPaths * <=240) fan curves while keeping full-day exact terminal & MaxDD stats.
  const maxGrid = 240;
  const sampleIndices = [];
  if (n <= maxGrid) {
    for (let i = 0; i < n; i += 1) sampleIndices.push(i);
  } else {
    for (let g = 0; g < maxGrid; g += 1) {
      sampleIndices.push(Math.round((g * (n - 1)) / (maxGrid - 1)));
    }
  }
  const nGrid = sampleIndices.length;

  // Map day index -> grid slot (fast O(1) lookup inside inner loop)
  const dayToGrid = new Int32Array(n);
  dayToGrid.fill(-1);
  for (let g = 0; g < nGrid; g += 1) {
    dayToGrid[sampleIndices[g]] = g;
  }

  // Columns: grid point g stores nPaths floats across bootstrap replications
  const focalCols = new Float64Array(nGrid * nPaths);
  const ewCols = new Float64Array(nGrid * nPaths);

  const terminalFocal = new Float64Array(nPaths);
  const terminalMaxDd = new Float64Array(nPaths);
  const terminalSharpe = new Float64Array(nPaths);
  let beatEwCount = 0;
  let dd20Count = 0;
  const sqrt252 = Math.sqrt(252);
  const hasRf = rfDaily && rfDaily.length >= n;

  for (let p = 0; p < nPaths; p += 1) {
    let idx = Math.floor(rand() * n);
    let wF = 1.0;
    let wE = 1.0;
    let peakF = 1.0;
    let maxDdF = 0.0;
    let sumEx = 0.0;
    let sumEx2 = 0.0;

    for (let t = 0; t < n; t += 1) {
      if (t > 0) {
        if (rand() < pRestart) {
          idx = Math.floor(rand() * n);
        } else {
          idx += 1;
          if (idx >= n) idx = 0;
        }
      }

      const rF = focalDaily[idx];
      const rE = ewDaily[idx];
      const exF = hasRf ? rF - rfDaily[idx] : rF;
      sumEx += exF;
      sumEx2 += exF * exF;

      wF *= Math.max(1e-9, 1.0 + rF);
      wE *= Math.max(1e-9, 1.0 + rE);
      if (wF > peakF) peakF = wF;
      const dd = peakF > 0 ? 1.0 - wF / peakF : 1.0;
      if (dd > maxDdF) maxDdF = dd;

      const g = dayToGrid[t];
      if (g >= 0) {
        focalCols[g * nPaths + p] = wF - 1.0;
        ewCols[g * nPaths + p] = wE - 1.0;
      }
    }

    terminalFocal[p] = wF - 1.0;
    terminalMaxDd[p] = maxDdF;
    const mean = sumEx / n;
    const varNum = Math.max(0.0, sumEx2 - n * mean * mean);
    const std = n > 1 ? Math.sqrt(varNum / (n - 1)) : 0.0;
    terminalSharpe[p] = std > 1e-10 ? (mean / std) * sqrt252 : 0.0;

    if (wF > wE) beatEwCount += 1;
    if (maxDdF > 0.2) dd20Count += 1;
  }

  const p05 = new Float64Array(nGrid);
  const p25 = new Float64Array(nGrid);
  const p50 = new Float64Array(nGrid);
  const p75 = new Float64Array(nGrid);
  const p95 = new Float64Array(nGrid);
  const ewP50 = new Float64Array(nGrid);
  const colBuf = new Float64Array(nPaths);

  for (let g = 0; g < nGrid; g += 1) {
    const offset = g * nPaths;
    for (let p = 0; p < nPaths; p += 1) colBuf[p] = focalCols[offset + p];
    colBuf.sort();
    p05[g] = quantileSorted(colBuf, 0.05);
    p25[g] = quantileSorted(colBuf, 0.25);
    p50[g] = quantileSorted(colBuf, 0.5);
    p75[g] = quantileSorted(colBuf, 0.75);
    p95[g] = quantileSorted(colBuf, 0.95);

    for (let p = 0; p < nPaths; p += 1) colBuf[p] = ewCols[offset + p];
    colBuf.sort();
    ewP50[g] = quantileSorted(colBuf, 0.5);
  }

  // Realized cumulative path on the exact same sample grid
  const realized = new Float64Array(nGrid);
  let wReal = 1.0;
  for (let t = 0; t < n; t += 1) {
    wReal *= Math.max(1e-9, 1.0 + focalDaily[t]);
    const g = dayToGrid[t];
    if (g >= 0) realized[g] = wReal - 1.0;
  }

  terminalFocal.sort();
  terminalMaxDd.sort();
  terminalSharpe.sort();

  return {
    valid: true,
    nObs: n,
    nPaths,
    meanBlockLength,
    seed,
    sampleIndices,
    p05,
    p25,
    p50,
    p75,
    p95,
    ewP50,
    realized,
    summary: {
      probBeatEw: beatEwCount / nPaths,
      probMaxDd20: dd20Count / nPaths,
      medianTerminalReturn: quantileSorted(terminalFocal, 0.5),
      p05TerminalReturn: quantileSorted(terminalFocal, 0.05),
      p95TerminalReturn: quantileSorted(terminalFocal, 0.95),
      medianMaxDd: quantileSorted(terminalMaxDd, 0.5),
      p95MaxDd: quantileSorted(terminalMaxDd, 0.95),
      medianSharpe: quantileSorted(terminalSharpe, 0.5),
    },
  };
}

export function niceTicks(minVal, maxVal, targetCount = 5) {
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

export function niceLogTicks(minVal, maxVal) {
  const candidates = [
    0.05, 0.1, 0.2, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 3, 5, 10, 20, 50, 100,
    250, 500, 1000,
  ];
  const picked = candidates.filter((v) => v >= minVal * 0.98 && v <= maxVal * 1.02);
  if (picked.length <= 7 && picked.length >= 3) return picked;
  if (picked.length > 7) {
    // Subsample clean powers/anchor steps keeping 1, 20, 100 when present
    const coarse = [0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 50, 100, 500, 1000].filter(
      (v) => v >= minVal * 0.98 && v <= maxVal * 1.02,
    );
    if (coarse.length >= 3) return coarse;
  }
  // Narrow band around 1.0 (e.g. 0.7x to 1.4x): generate clean linear ticks in positive space
  return niceTicks(minVal, maxVal, 5).filter((v) => v > 0);
}
