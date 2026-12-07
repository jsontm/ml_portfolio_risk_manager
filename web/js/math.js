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

export function decodeTrace(rawInt, scale = 10000, encoding = "bps") {
  const n = rawInt ? rawInt.length : 0;
  const out = new Float64Array(n);
  if (encoding === "log_bps_delta") {
    let acc = 0;
    for (let i = 0; i < n; i += 1) {
      acc += rawInt[i];
      out[i] = Math.expm1(acc / scale);
    }
  } else if (encoding === true || encoding === "delta_bps") {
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
 * Reconstruct exact integer permille allocation weights (0..1000) from
 * lossless first-difference deltas (``series_delta_permille``).
 */
export function decodeDeltaPermille(deltas) {
  const n = deltas ? deltas.length : 0;
  const out = new Int16Array(n);
  let acc = 0;
  for (let i = 0; i < n; i += 1) {
    acc += deltas[i];
    out[i] = acc;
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

const EULER_MASCHERONI = 0.5772156649015329;
const TIE_TOL = 1e-12;
const STD_FLOOR = 1e-12;

export const STATEFUL_CSCV_CAVEAT =
  "Online learners retain cross-block state across sequential updates; CSCV measures temporal rank stability rather than stateless cross-validation re-training.";

/**
 * Exact pairwise Pearson correlation matrix across K equal-length daily return arrays.
 */
export function computeCorrelationMatrix(seriesList) {
  const k = seriesList.length;
  const corr = Array.from({ length: k }, () => new Float64Array(k));
  if (k === 0) return corr;
  const n = seriesList[0].length;
  const means = new Float64Array(k);
  const norms = new Float64Array(k);

  for (let i = 0; i < k; i += 1) {
    const arr = seriesList[i];
    let s = 0;
    for (let t = 0; t < n; t += 1) s += arr[t];
    const m = n > 0 ? s / n : 0;
    means[i] = m;
    let ss = 0;
    for (let t = 0; t < n; t += 1) {
      const d = arr[t] - m;
      ss += d * d;
    }
    norms[i] = Math.sqrt(ss);
    corr[i][i] = 1.0;
  }

  for (let i = 0; i < k; i += 1) {
    const ai = seriesList[i];
    const mi = means[i];
    const ni = norms[i];
    for (let j = i + 1; j < k; j += 1) {
      const denom = ni * norms[j];
      let val = 0.0;
      if (denom > 1e-18) {
        const aj = seriesList[j];
        const mj = means[j];
        let dot = 0;
        for (let t = 0; t < n; t += 1) {
          dot += (ai[t] - mi) * (aj[t] - mj);
        }
        val = Math.max(-1.0, Math.min(1.0, dot / denom));
      }
      corr[i][j] = val;
      corr[j][i] = val;
    }
  }
  return corr;
}

/**
 * Deterministic Lance-Williams Ward minimum-variance leaf seriation on Euclidean
 * correlation distances d_ij^2 = 0.5 * (1 - rho_ij). Mirrors Python
 * src/model/hierarchical.py:ward_seriation_order identically.
 */
export function wardSeriationOrder(corrMatrix) {
  const d = corrMatrix.length;
  if (d <= 2) return Array.from({ length: d }, (_, i) => i);

  const members = new Map();
  const sizes = new Map();
  const minLeaf = new Map();
  const wardSq = new Map();
  const keyOf = (a, b) => (a < b ? `${a}:${b}` : `${b}:${a}`);

  for (let i = 0; i < d; i += 1) {
    members.set(i, [i]);
    sizes.set(i, 1);
    minLeaf.set(i, i);
  }
  for (let i = 0; i < d; i += 1) {
    for (let j = i + 1; j < d; j += 1) {
      const rho = Math.max(
        -1.0,
        Math.min(1.0, 0.5 * (corrMatrix[i][j] + corrMatrix[j][i])),
      );
      wardSq.set(keyOf(i, j), Math.max(0.0, 0.5 * (1.0 - rho)));
    }
  }

  let active = Array.from({ length: d }, (_, i) => i);
  let nextId = d;

  while (active.length > 1) {
    let bestA = -1;
    let bestB = -1;
    let bestW = Infinity;
    let bestTieA = d;
    let bestTieB = d;

    const nAct = active.length;
    for (let ia = 0; ia < nAct; ia += 1) {
      const a = active[ia];
      const minA = minLeaf.get(a);
      for (let ib = ia + 1; ib < nAct; ib += 1) {
        const b = active[ib];
        const wAb = wardSq.get(keyOf(a, b));
        const minB = minLeaf.get(b);
        const tA = minA < minB ? minA : minB;
        const tB = minA < minB ? minB : minA;
        if (
          wAb < bestW - 1e-14 ||
          (Math.abs(wAb - bestW) <= 1e-14 &&
            (tA < bestTieA || (tA === bestTieA && tB < bestTieB)))
        ) {
          bestW = wAb;
          bestA = a;
          bestB = b;
          bestTieA = tA;
          bestTieB = tB;
        }
      }
    }

    if (minLeaf.get(bestA) > minLeaf.get(bestB)) {
      const tmp = bestA;
      bestA = bestB;
      bestB = tmp;
    }

    const nA = sizes.get(bestA);
    const nB = sizes.get(bestB);
    const nU = nA + nB;
    const uId = nextId;
    nextId += 1;

    members.set(uId, [...members.get(bestA), ...members.get(bestB)]);
    sizes.set(uId, nU);
    minLeaf.set(uId, Math.min(minLeaf.get(bestA), minLeaf.get(bestB)));

    const remaining = active.filter((c) => c !== bestA && c !== bestB);
    for (let i = 0; i < remaining.length; i += 1) {
      const c = remaining[i];
      const nC = sizes.get(c);
      const wAc = wardSq.get(keyOf(bestA, c));
      const wBc = wardSq.get(keyOf(bestB, c));
      const wUc = ((nA + nC) * wAc + (nB + nC) * wBc - nC * bestW) / (nU + nC);
      wardSq.set(keyOf(c, uId), Math.max(0.0, wUc));
    }

    members.delete(bestA);
    members.delete(bestB);
    sizes.delete(bestA);
    sizes.delete(bestB);
    minLeaf.delete(bestA);
    minLeaf.delete(bestB);
    remaining.push(uId);
    active = remaining;
  }

  return members.get(active[0]);
}

/**
 * Inverse standard normal CDF Phi^{-1}(p) via Peter J. Acklam's minimax
 * rational approximation (relative error < 1.15e-9 across (0, 1)).
 */
export function standardNormalPpf(p) {
  if (!Number.isFinite(p) || p <= 0 || p >= 1) return Number.NaN;
  const a = [
    -3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2,
    1.38357751867269e2, -3.066479806614716e1, 2.506628277459239,
  ];
  const b = [
    -5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2,
    6.680131188771972e1, -1.328068155288572e1,
  ];
  const c = [
    -7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838,
    -2.549732539343734, 4.374664141464968, 2.938163982698783,
  ];
  const d = [
    7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996,
    3.754408661907416,
  ];
  const pLow = 0.02425;
  const pHigh = 1.0 - pLow;
  if (p < pLow) {
    const q = Math.sqrt(-2.0 * Math.log(p));
    return (
      (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
      ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    );
  }
  if (p <= pHigh) {
    const q = p - 0.5;
    const r = q * q;
    return (
      ((((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) *
        q) /
      (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    );
  }
  const q = Math.sqrt(-2.0 * Math.log(1.0 - p));
  return (
    -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
    ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
  );
}

function expectedMaxZ(nTrials) {
  const p1 = 1.0 - 1.0 / nTrials;
  const p2 = 1.0 - 1.0 / (nTrials * Math.E);
  return (
    (1.0 - EULER_MASCHERONI) * standardNormalPpf(p1) +
    EULER_MASCHERONI * standardNormalPpf(p2)
  );
}

/**
 * Guarded Bailey et al. (2014) Minimum Backtest Length (years), mirroring
 * src/reporting/overfitting.py:compute_min_btl.
 */
export function computeMinBtl(
  observedSharpe,
  {
    nTrials,
    effectiveTrials = null,
    observedYears = null,
    skewness = 0.0,
    excessKurtosis = 0.0,
    ac1 = 0.0,
    tradingDays = 252,
  },
) {
  const srObs = Number(observedSharpe);
  const srDaily = Number.isFinite(srObs) ? srObs / Math.sqrt(tradingDays) : 0.0;
  const rawKurt = excessKurtosis + 3.0;
  const varNonnorm = Math.max(
    1e-12,
    1.0 - skewness * srDaily + 0.25 * (rawKurt - 1.0) * srDaily * srDaily,
  );
  const rho1 = Math.max(-0.95, Math.min(0.95, ac1));
  const varAr1 = (1.0 + rho1) / (1.0 - rho1);
  const varianceInflation = varNonnorm * varAr1;

  if (!Number.isFinite(srObs) || srObs <= 0.0) {
    return {
      minBtlYearsRawK: null,
      minBtlYearsNeff: null,
      observedYears,
      sufficientRawK: observedYears !== null ? false : null,
      sufficientNeff: null,
      varianceInflation,
    };
  }

  const minBtlYearsRawK =
    nTrials >= 2
      ? varianceInflation * Math.pow(expectedMaxZ(nTrials) / srObs, 2)
      : null;
  const minBtlYearsNeff =
    effectiveTrials !== null && effectiveTrials >= 2.0
      ? varianceInflation * Math.pow(expectedMaxZ(effectiveTrials) / srObs, 2)
      : null;

  return {
    minBtlYearsRawK,
    minBtlYearsNeff,
    observedYears,
    sufficientRawK:
      observedYears !== null && minBtlYearsRawK !== null
        ? observedYears >= minBtlYearsRawK
        : null,
    sufficientNeff:
      observedYears !== null && minBtlYearsNeff !== null
        ? observedYears >= minBtlYearsNeff
        : null,
    varianceInflation,
  };
}

function computeReturnMomentsJs(returns, rfDaily = null) {
  const n = returns.length;
  if (n < 4) return { skewness: 0, excessKurtosis: 0, ac1: 0 };
  const excess = new Float64Array(n);
  let mean = 0;
  for (let t = 0; t < n; t += 1) {
    const v = rfDaily && t < rfDaily.length ? returns[t] - rfDaily[t] : returns[t];
    excess[t] = v;
    mean += v;
  }
  mean /= n;
  let m2 = 0;
  let m3 = 0;
  let m4 = 0;
  let acNum = 0;
  let prevU = 0;
  for (let t = 0; t < n; t += 1) {
    const u = excess[t] - mean;
    const u2 = u * u;
    m2 += u2;
    m3 += u2 * u;
    m4 += u2 * u2;
    if (t > 0) acNum += u * prevU;
    prevU = u;
  }
  const m2Pop = m2 / n;
  if (m2Pop <= 1e-30) return { skewness: 0, excessKurtosis: 0, ac1: 0 };
  const std = Math.sqrt(m2Pop);
  const skewness = m3 / n / (std * std * std);
  const excessKurtosis = m4 / n / (m2Pop * m2Pop) - 3.0;
  const ac1 = n >= 10 && m2 > 1e-30 ? Math.max(-0.95, Math.min(0.95, acNum / m2)) : 0.0;
  return { skewness, excessKurtosis, ac1 };
}

function averageMidRanks(values) {
  const n = values.length;
  const order = Array.from({ length: n }, (_, i) => i).sort(
    (a, b) => values[a] - values[b],
  );
  const ranks = new Float64Array(n);
  let i = 0;
  while (i < n) {
    let j = i + 1;
    const baseVal = values[order[i]];
    while (j < n && Math.abs(values[order[j]] - baseVal) <= TIE_TOL) {
      j += 1;
    }
    const avgRank = 0.5 * (i + 1 + j);
    for (let pos = i; pos < j; pos += 1) {
      ranks[order[pos]] = avgRank;
    }
    i = j;
  }
  return ranks;
}

function pearsonCorr1d(xs, ys) {
  const n = xs.length;
  if (n < 2) return 0.0;
  let mx = 0;
  let my = 0;
  for (let i = 0; i < n; i += 1) {
    mx += xs[i];
    my += ys[i];
  }
  mx /= n;
  my /= n;
  let cov = 0;
  let vx = 0;
  let vy = 0;
  for (let i = 0; i < n; i += 1) {
    const dx = xs[i] - mx;
    const dy = ys[i] - my;
    cov += dx * dy;
    vx += dx * dx;
    vy += dy * dy;
  }
  const denom = Math.sqrt(vx * vy);
  return denom > 1e-18 ? Math.max(-1.0, Math.min(1.0, cov / denom)) : 0.0;
}

function generateCombinations(n, k) {
  const out = [];
  const cur = new Int32Array(k);
  function rec(start, depth) {
    if (depth === k) {
      out.push(Int32Array.from(cur));
      return;
    }
    for (let i = start; i <= n - (k - depth); i += 1) {
      cur[depth] = i;
      rec(i + 1, depth + 1);
    }
  }
  rec(0, 0);
  return out;
}

/**
 * Exact Combinatorially Symmetric Cross-Validation (CSCV) PBO & guarded MinBTL.
 * Matches Python src/reporting/overfitting.py:compute_cscv_pbo to <1e-9.
 */
export function computeCscvPbo(
  strategyEntries, // Array<{ id: string, daily: Float64Array | number[] }>
  {
    rfDaily = null,
    nBlocks = 10,
    minObs = 200,
    tradingDays = 252,
    nHistBins = 12,
  } = {},
) {
  const kStrats = strategyEntries.length;
  if (kStrats < 2) {
    return {
      valid: false,
      reason: `CSCV PBO requires at least 2 strategies (scope has ${kStrats}).`,
      nObs: 0,
      nStrategies: kStrats,
    };
  }
  const totalObs = strategyEntries[0].daily.length;
  if (totalObs < minObs) {
    return {
      valid: false,
      reason: `CSCV PBO requires ≥${minObs} trading days (active window has ${totalObs}d).`,
      nObs: totalObs,
      nStrategies: kStrats,
    };
  }

  const blockLen = Math.floor(totalObs / nBlocks);
  const nObs = blockLen * nBlocks;
  const startOffset = totalObs - nObs;
  const halfBlocks = nBlocks >> 1;
  const halfN = halfBlocks * blockLen;
  const invHalfN = 1.0 / halfN;
  const invHalfDof = 1.0 / (halfN - 1);
  const sqrtTd = Math.sqrt(tradingDays);

  const means = new Float64Array(kStrats);
  const blockA = Array.from({ length: kStrats }, () => new Float64Array(nBlocks));
  const blockQ = Array.from({ length: kStrats }, () => new Float64Array(nBlocks));
  const totA = new Float64Array(kStrats);
  const totQ = new Float64Array(kStrats);
  const fullSharpes = new Float64Array(kStrats);
  const excessByStrat = [];

  for (let k = 0; k < kStrats; k += 1) {
    const raw = strategyEntries[k].daily;
    const ex = new Float64Array(nObs);
    let sAll = 0;
    for (let i = 0; i < nObs; i += 1) {
      const srcIdx = startOffset + i;
      const rf = rfDaily && srcIdx < rfDaily.length ? rfDaily[srcIdx] : 0.0;
      const v = raw[srcIdx] - rf;
      ex[i] = v;
      sAll += v;
    }
    excessByStrat.push(ex);
    const mu = sAll / nObs;
    means[k] = mu;

    let sumA = 0;
    let sumQ = 0;
    for (let s = 0; s < nBlocks; s += 1) {
      const bStart = s * blockLen;
      const bEnd = bStart + blockLen;
      let aSk = 0;
      let qSk = 0;
      for (let t = bStart; t < bEnd; t += 1) {
        const diff = ex[t] - mu;
        aSk += diff;
        qSk += diff * diff;
      }
      blockA[k][s] = aSk;
      blockQ[k][s] = qSk;
      sumA += aSk;
      sumQ += qSk;
    }
    totA[k] = sumA;
    totQ[k] = sumQ;

    const fullStd = nObs > 1 ? Math.sqrt(Math.max(0.0, sumQ / (nObs - 1))) : 0.0;
    fullSharpes[k] = fullStd > STD_FLOOR ? (mu / fullStd) * sqrtTd : 0.0;
  }

  // Compute effective independent trials N_eff = K^2 / sum_{i,j} rho_{ij}^2 on active scope
  const corrMat = computeCorrelationMatrix(excessByStrat);
  let sumSqCorr = 0;
  for (let i = 0; i < kStrats; i += 1) {
    for (let j = 0; j < kStrats; j += 1) {
      const c = corrMat[i][j];
      sumSqCorr += c * c;
    }
  }
  const effectiveTrials = sumSqCorr > 1e-12 ? (kStrats * kStrats) / sumSqCorr : 1.0;

  const combos = generateCombinations(nBlocks, halfBlocks);
  const nSplits = combos.length;
  const logits = new Float64Array(nSplits);
  const winnerCounts = new Float64Array(kStrats);
  const isSharpes = new Float64Array(kStrats);
  const oosSharpes = new Float64Array(kStrats);

  let pboAccum = 0.0;
  let rankCorrAccum = 0.0;

  for (let c = 0; c < nSplits; c += 1) {
    const combo = combos[c];
    let maxIs = -Infinity;

    for (let k = 0; k < kStrats; k += 1) {
      const baK = blockA[k];
      const bqK = blockQ[k];
      let aIs = 0;
      let qIs = 0;
      for (let j = 0; j < halfBlocks; j += 1) {
        const s = combo[j];
        aIs += baK[s];
        qIs += bqK[s];
      }
      const muK = means[k];
      const meanIs = muK + aIs * invHalfN;
      const ssIs = Math.max(0.0, qIs - aIs * aIs * invHalfN);
      const stdIs = Math.sqrt(ssIs * invHalfDof);
      const srIs = stdIs > STD_FLOOR ? (meanIs / stdIs) * sqrtTd : 0.0;
      isSharpes[k] = srIs;
      if (srIs > maxIs) maxIs = srIs;

      const aOos = totA[k] - aIs;
      const qOos = totQ[k] - qIs;
      const meanOos = muK + aOos * invHalfN;
      const ssOos = Math.max(0.0, qOos - aOos * aOos * invHalfN);
      const stdOos = Math.sqrt(ssOos * invHalfDof);
      oosSharpes[k] = stdOos > STD_FLOOR ? (meanOos / stdOos) * sqrtTd : 0.0;
    }

    const winners = [];
    for (let k = 0; k < kStrats; k += 1) {
      if (Math.abs(isSharpes[k] - maxIs) <= TIE_TOL) winners.push(k);
    }
    const wShare = 1.0 / winners.length;
    for (let i = 0; i < winners.length; i += 1) {
      winnerCounts[winners[i]] += wShare;
    }

    const isRanks = averageMidRanks(isSharpes);
    const oosRanks = averageMidRanks(oosSharpes);
    rankCorrAccum += pearsonCorr1d(isRanks, oosRanks);

    let meanOosRank = 0;
    for (let i = 0; i < winners.length; i += 1) {
      meanOosRank += oosRanks[winners[i]];
    }
    meanOosRank *= wShare;
    const omega = meanOosRank / (kStrats + 1);
    const logit = Math.log(omega / (1.0 - omega));
    logits[c] = logit;

    if (logit < -TIE_TOL) pboAccum += 1.0;
    else if (Math.abs(logit) <= TIE_TOL) pboAccum += 0.5;
  }

  const pbo = pboAccum / nSplits;
  let logitSum = 0;
  let maxAbs = 1.0;
  for (let c = 0; c < nSplits; c += 1) {
    const v = logits[c];
    logitSum += v;
    if (Math.abs(v) > maxAbs) maxAbs = Math.abs(v);
  }
  const meanLogit = logitSum / nSplits;
  const sortedLogits = Float64Array.from(logits).sort();
  const mid = nSplits >> 1;
  const medianLogit =
    nSplits % 2 === 1
      ? sortedLogits[mid]
      : 0.5 * (sortedLogits[mid - 1] + sortedLogits[mid]);

  // Zero-centered symmetric histogram bins (exact 0.0 midpoint boundary)
  const bound = maxAbs * (1.0 + 1e-9);
  const binW = (2.0 * bound) / nHistBins;
  const counts = new Int32Array(nHistBins);
  for (let c = 0; c < nSplits; c += 1) {
    let bIdx = Math.floor((logits[c] + bound) / binW);
    bIdx = Math.max(0, Math.min(nHistBins - 1, bIdx));
    counts[bIdx] += 1;
  }
  const logitBins = [];
  for (let b = 0; b < nHistBins; b += 1) {
    let lo = -bound + b * binW;
    let hi = -bound + (b + 1) * binW;
    if (b === nHistBins >> 1) lo = 0.0;
    if (b + 1 === nHistBins >> 1) hi = 0.0;
    logitBins.push({ lo, hi, count: counts[b] });
  }

  const topIsWinners = Array.from({ length: kStrats }, (_, k) => ({
    id: strategyEntries[k].id,
    share: winnerCounts[k] / nSplits,
  }))
    .filter((w) => w.share > 0)
    .sort((a, b) => b.share - a.share || a.id.localeCompare(b.id));

  // Guarded MinBTL for top full-window Sharpe strategy in active scope
  let topIdx = 0;
  for (let k = 1; k < kStrats; k += 1) {
    if (fullSharpes[k] > fullSharpes[topIdx]) topIdx = k;
  }
  const topSharpe = fullSharpes[topIdx];
  const topMoments = computeReturnMomentsJs(strategyEntries[topIdx].daily, rfDaily);
  const minBtl = computeMinBtl(topSharpe, {
    nTrials: kStrats,
    effectiveTrials,
    observedYears: totalObs / tradingDays,
    skewness: topMoments.skewness,
    excessKurtosis: topMoments.excessKurtosis,
    ac1: topMoments.ac1,
    tradingDays,
  });

  return {
    valid: true,
    pbo,
    meanLogit,
    medianLogit,
    logitBins,
    logits,
    nSplits,
    nBlocks,
    nStrategies: kStrats,
    nObs,
    totalObs,
    effectiveTrials,
    topIsWinners,
    isOosRankCorr: rankCorrAccum / nSplits,
    topStrategyId: strategyEntries[topIdx].id,
    topSharpe,
    minBtl,
    caveat: STATEFUL_CSCV_CAVEAT,
  };
}

/**
 * Decode integer-bps daily factor excess returns from ``factors_<id>.json``.
 */
export function decodeFactorBps(rawBps, scale = 10000) {
  const n = rawBps ? rawBps.length : 0;
  const out = new Float64Array(n);
  const invScale = 1.0 / scale;
  for (let i = 0; i < n; i += 1) {
    out[i] = rawBps[i] * invScale;
  }
  return out;
}

function logGamma(z) {
  // Lanczos approximation (g=7, n=9), ~1e-15 accuracy for z > 0.
  const coeffs = [
    0.99999999999980993,
    676.5203681218851,
    -1259.1392167224028,
    771.32342877765313,
    -176.61502916214059,
    12.507343278686905,
    -0.13857109526572012,
    9.9843695780195716e-6,
    1.5056327351493116e-7,
  ];
  if (z < 0.5) {
    return Math.log(Math.PI / Math.sin(Math.PI * z)) - logGamma(1.0 - z);
  }
  const zm = z - 1.0;
  let x = coeffs[0];
  for (let i = 1; i < coeffs.length; i += 1) {
    x += coeffs[i] / (zm + i);
  }
  const t = zm + 7.5;
  return 0.5 * Math.log(2.0 * Math.PI) + (zm + 0.5) * Math.log(t) - t + Math.log(x);
}

function betacf(a, b, x) {
  const maxIter = 200;
  const eps = 3.0e-15;
  const fpmin = 1.0e-300;

  const qab = a + b;
  const qap = a + 1.0;
  const qam = a - 1.0;
  let c = 1.0;
  let d = 1.0 - (qab * x) / qap;
  if (Math.abs(d) < fpmin) d = fpmin;
  d = 1.0 / d;
  let h = d;

  for (let m = 1; m <= maxIter; m += 1) {
    const m2 = 2 * m;
    let aa = (m * (b - m) * x) / ((qam + m2) * (a + m2));
    d = 1.0 + aa * d;
    if (Math.abs(d) < fpmin) d = fpmin;
    c = 1.0 + aa / c;
    if (Math.abs(c) < fpmin) c = fpmin;
    d = 1.0 / d;
    h *= d * c;

    aa = (-(a + m) * (qab + m) * x) / ((a + m2) * (qap + m2));
    d = 1.0 + aa * d;
    if (Math.abs(d) < fpmin) d = fpmin;
    c = 1.0 + aa / c;
    if (Math.abs(c) < fpmin) c = fpmin;
    d = 1.0 / d;
    const delta = d * c;
    h *= delta;
    if (Math.abs(delta - 1.0) < eps) break;
  }
  return h;
}

function regularizedIncompleteBeta(x, a, b) {
  if (x <= 0.0) return 0.0;
  if (x >= 1.0) return 1.0;
  const logBeta = logGamma(a) + logGamma(b) - logGamma(a + b);
  const front = Math.exp(a * Math.log(x) + b * Math.log(1.0 - x) - logBeta);
  if (x < (a + 1.0) / (a + b + 2.0)) {
    return (front * betacf(a, b, x)) / a;
  }
  return 1.0 - (front * betacf(b, a, 1.0 - x)) / b;
}

/**
 * Exact two-sided Student-t p-value matching backend ``student_t_two_sided_p_value``.
 */
export function studentTTwoSidedPValue(tStat, df) {
  if (!Number.isFinite(df) || df <= 0.0) return Number.NaN;
  if (Number.isNaN(tStat)) return Number.NaN;
  if (!Number.isFinite(tStat)) return 0.0;
  if (tStat === 0.0) return 1.0;
  const x = df / (df + tStat * tStat);
  const p = regularizedIncompleteBeta(x, 0.5 * df, 0.5);
  return Math.min(1.0, Math.max(0.0, p));
}

export function defaultNeweyWestLag(nObs, nParams = 1) {
  const maxAllowed = Math.max(0, nObs - Math.max(2, nParams + 1));
  if (nObs <= 2 || maxAllowed === 0) return 0;
  const raw = Math.floor(4.0 * Math.pow(nObs / 100.0, 2.0 / 9.0));
  return Math.min(maxAllowed, Math.max(1, raw));
}

function invertSymmetricMatrix(mat, pivotTol = 1e-10) {
  const p = mat.length;
  const diagScale = new Float64Array(p);
  for (let i = 0; i < p; i += 1) {
    const dVal = mat[i][i];
    if (!Number.isFinite(dVal) || dVal <= 1e-15) {
      return null;
    }
    diagScale[i] = Math.sqrt(dVal);
  }

  const aug = Array.from({ length: p }, (_, i) => {
    const row = new Float64Array(2 * p);
    const si = diagScale[i];
    for (let j = 0; j < p; j += 1) {
      row[j] = mat[i][j] / (si * diagScale[j]);
    }
    row[p + i] = 1.0;
    return row;
  });

  for (let col = 0; col < p; col += 1) {
    let pivotRow = col;
    let bestAbs = Math.abs(aug[col][col]);
    for (let r = col + 1; r < p; r += 1) {
      const cand = Math.abs(aug[r][col]);
      if (cand > bestAbs) {
        bestAbs = cand;
        pivotRow = r;
      }
    }
    if (!Number.isFinite(bestAbs) || bestAbs < pivotTol) {
      return null;
    }
    if (pivotRow !== col) {
      const tmp = aug[col];
      aug[col] = aug[pivotRow];
      aug[pivotRow] = tmp;
    }

    const rowC = aug[col];
    const invPivot = 1.0 / rowC[col];
    for (let j = col; j < 2 * p; j += 1) {
      rowC[j] *= invPivot;
    }
    for (let r = 0; r < p; r += 1) {
      if (r === col) continue;
      const factor = aug[r][col];
      if (factor === 0.0) continue;
      const rowR = aug[r];
      for (let j = col; j < 2 * p; j += 1) {
        rowR[j] -= factor * rowC[j];
      }
    }
  }

  const inv = Array.from({ length: p }, () => new Float64Array(p));
  for (let i = 0; i < p; i += 1) {
    const si = diagScale[i];
    for (let j = 0; j < p; j += 1) {
      inv[i][j] = aug[i][p + j] / (si * diagScale[j]);
    }
  }
  for (let i = 0; i < p; i += 1) {
    for (let j = i + 1; j < p; j += 1) {
      const avg = 0.5 * (inv[i][j] + inv[j][i]);
      inv[i][j] = avg;
      inv[j][i] = avg;
    }
  }
  return inv;
}

function matMulSq(a, b) {
  const p = a.length;
  const out = Array.from({ length: p }, () => new Float64Array(p));
  for (let i = 0; i < p; i += 1) {
    const rowA = a[i];
    const rowO = out[i];
    for (let k = 0; k < p; k += 1) {
      const aik = rowA[k];
      const rowB = b[k];
      for (let j = 0; j < p; j += 1) {
        rowO[j] += aik * rowB[j];
      }
    }
  }
  return out;
}

function safeTAndP(coef, se, dof) {
  if (se <= 1e-12) {
    if (Math.abs(coef) <= 1e-12) {
      return { tStat: 0.0, pValue: 1.0 };
    }
    return { tStat: null, pValue: 0.0 };
  }
  const tStat = coef / se;
  return { tStat, pValue: studentTTwoSidedPValue(tStat, dof) };
}

/**
 * Pure-JS multi-factor excess-return OLS with exact symmetrized Bartlett Newey-West HAC
 * covariance matching backend ``src/reporting/attribution.py`` to <1e-10.
 */
export function computeFactorAttributionOLS(
  yExcess,
  factorCols,
  {
    factorIds = null,
    factorLabels = null,
    nwLag = null,
    tradingDays = 252,
    minObs = 15,
  } = {},
) {
  const n = yExcess ? yExcess.length : 0;
  const nFactors = Array.isArray(factorCols) ? factorCols.length : 0;
  const p = nFactors + 1;
  const dof = n - p;

  if (nFactors === 0) {
    return { valid: false, reason: "No factor series available for attribution." };
  }
  if (n < Math.max(minObs, p + 2) || dof < 2) {
    return {
      valid: false,
      nObs: n,
      reason: `Window has ${n} trading days; ${nFactors}-factor HAC attribution requires at least ${Math.max(minObs, p + 2)} days.`,
    };
  }
  for (let k = 0; k < nFactors; k += 1) {
    if (!factorCols[k] || factorCols[k].length !== n) {
      return {
        valid: false,
        nObs: n,
        reason: "Factor series length does not match active return window.",
      };
    }
  }

  const ids =
    factorIds && factorIds.length === nFactors
      ? factorIds
      : Array.from({ length: nFactors }, (_, k) => `F${k + 1}`);
  const labels =
    factorLabels && factorLabels.length === nFactors ? factorLabels : ids;

  const lag =
    nwLag === null || nwLag === undefined
      ? defaultNeweyWestLag(n, p)
      : Math.min(n - 2, Math.max(0, nwLag));

  const factorMeans = new Float64Array(nFactors);
  for (let k = 0; k < nFactors; k += 1) {
    const col = factorCols[k];
    let s = 0.0;
    for (let t = 0; t < n; t += 1) s += col[t];
    const m = s / n;
    let ss = 0.0;
    for (let t = 0; t < n; t += 1) {
      const d = col[t] - m;
      ss += d * d;
    }
    const v = ss / (n - 1);
    if (!Number.isFinite(v) || v <= 1e-24) {
      return {
        valid: false,
        nObs: n,
        reason: `Factor ${labels[k]} has near-zero variance over this window.`,
      };
    }
    factorMeans[k] = m;
  }

  const xtx = Array.from({ length: p }, () => new Float64Array(p));
  const xty = new Float64Array(p);
  const xRows = new Array(n);

  for (let t = 0; t < n; t += 1) {
    const row = new Float64Array(p);
    row[0] = 1.0;
    for (let k = 0; k < nFactors; k += 1) {
      row[k + 1] = factorCols[k][t];
    }
    xRows[t] = row;
    const yt = yExcess[t];
    for (let i = 0; i < p; i += 1) {
      const ri = row[i];
      xty[i] += ri * yt;
      const xtxI = xtx[i];
      for (let j = i; j < p; j += 1) {
        xtxI[j] += ri * row[j];
      }
    }
  }
  for (let i = 0; i < p; i += 1) {
    for (let j = i + 1; j < p; j += 1) {
      xtx[j][i] = xtx[i][j];
    }
  }

  const xtxInv = invertSymmetricMatrix(xtx);
  if (!xtxInv) {
    return {
      valid: false,
      nObs: n,
      reason: "Factor design matrix is singular or collinear over this window.",
    };
  }

  const theta = new Float64Array(p);
  for (let i = 0; i < p; i += 1) {
    let acc = 0.0;
    for (let j = 0; j < p; j += 1) {
      acc += xtxInv[i][j] * xty[j];
    }
    theta[i] = acc;
  }

  let ySum = 0.0;
  for (let t = 0; t < n; t += 1) ySum += yExcess[t];
  const meanY = ySum / n;

  let tss = 0.0;
  let rss = 0.0;
  const scores = new Array(n);
  for (let t = 0; t < n; t += 1) {
    const row = xRows[t];
    let pred = 0.0;
    for (let j = 0; j < p; j += 1) pred += row[j] * theta[j];
    const u = yExcess[t] - pred;
    const dy = yExcess[t] - meanY;
    tss += dy * dy;
    rss += u * u;
    const g = new Float64Array(p);
    for (let j = 0; j < p; j += 1) g[j] = row[j] * u;
    scores[t] = g;
  }

  const meat = Array.from({ length: p }, () => new Float64Array(p));
  for (let t = 0; t < n; t += 1) {
    const gt = scores[t];
    for (let i = 0; i < p; i += 1) {
      const gti = gt[i];
      const mI = meat[i];
      for (let j = i; j < p; j += 1) {
        mI[j] += gti * gt[j];
      }
    }
  }
  for (let i = 0; i < p; i += 1) {
    for (let j = i + 1; j < p; j += 1) {
      meat[j][i] = meat[i][j];
    }
  }

  for (let k = 1; k <= lag; k += 1) {
    const w = 1.0 - k / (lag + 1);
    for (let t = k; t < n; t += 1) {
      const gt = scores[t];
      const gl = scores[t - k];
      for (let i = 0; i < p; i += 1) {
        const gti = gt[i];
        const gli = gl[i];
        const mI = meat[i];
        for (let j = i; j < p; j += 1) {
          mI[j] += w * (gti * gl[j] + gli * gt[j]);
        }
      }
    }
    for (let i = 0; i < p; i += 1) {
      for (let j = i + 1; j < p; j += 1) {
        meat[j][i] = meat[i][j];
      }
    }
  }

  const dofScale = n / dof;
  const covRaw = matMulSq(matMulSq(xtxInv, meat), xtxInv);
  const ses = new Float64Array(p);
  for (let j = 0; j < p; j += 1) {
    ses[j] = Math.sqrt(Math.max(0.0, dofScale * covRaw[j][j]));
  }

  const dailyAlpha = theta[0];
  const annualizedAlpha = dailyAlpha * tradingDays;
  const annualizedAlphaSeHac = ses[0] * tradingDays;
  const alphaStats = safeTAndP(dailyAlpha, ses[0], dof);

  let rSquared = 0.0;
  let adjRSquared = 0.0;
  if (tss > 1e-24) {
    rSquared = Math.min(1.0, Math.max(0.0, 1.0 - rss / tss));
    adjRSquared = 1.0 - (1.0 - rSquared) * ((n - 1) / dof);
  }

  const residVar = Math.max(0.0, rss / dof);
  const idiosyncraticVol = Math.sqrt(residVar) * Math.sqrt(tradingDays);
  let informationRatio = 0.0;
  if (idiosyncraticVol <= 1e-12) {
    informationRatio = Math.abs(annualizedAlpha) <= 1e-12 ? 0.0 : null;
  } else {
    informationRatio = annualizedAlpha / idiosyncraticVol;
  }

  const exposures = [];
  for (let k = 0; k < nFactors; k += 1) {
    const beta = theta[k + 1];
    const seHac = ses[k + 1];
    const stats = safeTAndP(beta, seHac, dof);
    const factorAnnualizedMean = factorMeans[k] * tradingDays;
    const annualizedReturnContrib = beta * factorAnnualizedMean;
    exposures.push({
      id: ids[k],
      label: labels[k],
      beta,
      seHac,
      tStat: stats.tStat,
      pValue: stats.pValue,
      factorAnnualizedMean,
      annualizedReturnContrib,
    });
  }

  return {
    valid: true,
    nObs: n,
    nwLag: lag,
    dailyAlpha,
    annualizedAlpha,
    annualizedAlphaSeHac,
    alphaTStat: alphaStats.tStat,
    alphaPValue: alphaStats.pValue,
    rSquared,
    adjRSquared,
    idiosyncraticVol,
    informationRatio,
    annualizedExcessReturn: meanY * tradingDays,
    exposures,
  };
}

/**
 * Reconstruct exact stitched embargoed Walk-Forward OOS cumulative returns from
 * backend-exported compact fold ledgers, applying exact day-0 ``boundaryCostFactor``
 * per fold for algebraic parity (<1e-12 on unquantized traces) with Python.
 */
export function spliceWalkForwardTrace(
  folds,
  oosStart,
  getCumTraceFn,
  strategyIds,
  ewDay0Factor = 1.0,
) {
  if (!Array.isArray(folds) || folds.length === 0) {
    return null;
  }
  const oosEnd = folds[folds.length - 1][2];
  const nOos = oosEnd - oosStart;
  if (nOos <= 0) return null;

  const oosCum = new Float64Array(nOos);
  const foldMeta = [];
  let prevFoldWealth = 1.0;

  for (let fIdx = 0; fIdx < folds.length; fIdx += 1) {
    const fold = folds[fIdx];
    const winnerIdx = fold[0];
    const testStart = fold[1];
    const testEnd = fold[2];
    const isScore = fold[3];
    const oosRet = fold[4];
    const bcf = fold[5];
    const switchBps = fold[6];

    const winnerId = strategyIds[winnerIdx];
    const wCum = getCumTraceFn(winnerId);
    if (!wCum || wCum.length < testEnd) return null;

    const baseWealth = testStart > 0 ? 1.0 + wCum[testStart - 1] : 1.0;
    const scale = (prevFoldWealth * bcf) / Math.max(1e-12, baseWealth);
    let lastW = prevFoldWealth;

    for (let t = testStart; t < testEnd; t += 1) {
      const wT = Math.max(1e-12, scale * (1.0 + wCum[t]));
      oosCum[t - oosStart] = wT - 1.0;
      lastW = wT;
    }
    prevFoldWealth = lastW;

    foldMeta.push({
      foldIndex: fIdx,
      winnerId,
      winnerIdx,
      testStart,
      testEnd,
      relStart: testStart - oosStart,
      relEnd: testEnd - oosStart,
      isScore,
      oosRet,
      boundaryCostFactor: bcf,
      boundarySwitchBps: switchBps,
    });
  }

  let ewOosCum = null;
  const ewTrace = getCumTraceFn("equal_weight");
  if (ewTrace && ewTrace.length >= oosEnd) {
    ewOosCum = new Float64Array(nOos);
    const ewBase = oosStart > 0 ? 1.0 + ewTrace[oosStart - 1] : 1.0;
    const ewScale = ewDay0Factor / Math.max(1e-12, ewBase);
    for (let t = oosStart; t < oosEnd; t += 1) {
      ewOosCum[t - oosStart] = Math.max(1e-12, ewScale * (1.0 + ewTrace[t])) - 1.0;
    }
  }

  return {
    oosStart,
    oosEnd,
    nOos,
    oosCum,
    ewOosCum,
    folds: foldMeta,
  };
}

