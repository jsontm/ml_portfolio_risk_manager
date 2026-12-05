/**
 * Quant Lab controller:
 *   Sub-mode A — Custom Blend Composer (2–4 strategies, auto-normalized live
 *                sliders, daily-rebalanced vs buy-and-hold synthesis, live KPIs)
 *   Sub-mode B — Stationary Block-Bootstrap Stress Fan (Politis & Romano 1994,
 *                200 seeded geometric-block paths, paired with Equal-Weight)
 *   Sub-mode C — Ward-Clustered Correlation Matrix & Live CSCV PBO / MinBTL
 *                (exact S=10, 252 splits, zero-centered logits, stateful caveat)
 */

import { getStrategyColor } from "./charts.js";
import {
  STATEFUL_CSCV_CAVEAT,
  computeCorrelationMatrix,
  computeCscvPbo,
  computeDailyReturns,
  fmtEVal,
  fmtNum,
  fmtPct,
  normalizeAllocations,
  runStationaryBlockBootstrap,
  synthesizeCustomBlend,
  wardSeriationOrder,
} from "./math.js";

const DEFAULT_BLEND_PRESETS = {
  v4_triad: [
    { id: "dynamic_lb_ftrl", rawWeight: 40 },
    { id: "online_erc", rawWeight: 35 },
    { id: "aci_cvar_eg", rawWeight: 25 },
  ],
  ops_conformal: [
    { id: "composite_lb_ftrl", rawWeight: 50 },
    { id: "aci_cvar_eg", rawWeight: 50 },
  ],
  all_weather: [
    { id: "vb_ftrl", rawWeight: 30 },
    { id: "online_schur", rawWeight: 30 },
    { id: "fixed_share_adahedge", rawWeight: 20 },
    { id: "risk_managed_eg", rawWeight: 20 },
  ],
};

export function createQuantLabState() {
  return {
    subMode: "blend", // "blend" | "stress" | "corr_pbo"
    rebalMode: "daily_rebal", // "daily_rebal" | "buy_and_hold"
    slots: DEFAULT_BLEND_PRESETS.v4_triad.map((s) => ({ ...s })),
    stressTarget: "__blend__",
    meanBlockLength: 10,
    nPaths: 200,
    seed: 20260401,
    matrixMode: "preset", // "preset" | "all"
    pboScope: "all_non_bench", // "all_non_bench" | "active_preset" | "fully_invested"
    lastBlend: null,
    lastBoot: null,
    lastCorr: null,
    lastPbo: null,
    bootCacheKey: null,
    corrPboCacheKey: null,
  };
}

function resolveValidSlots(slots, strategyList) {
  const validIds = new Set(strategyList.map((s) => s.id));
  const fallback = strategyList.map((s) => s.id);
  const cleaned = slots.map((slot, idx) => ({
    id: validIds.has(slot.id) ? slot.id : fallback[idx % fallback.length],
    rawWeight: Number.isFinite(slot.rawWeight) ? slot.rawWeight : 25,
  }));
  return cleaned;
}

function selectMatrixStrategyIds(matrixMode, manifest, visible) {
  if (matrixMode === "all") {
    return manifest.strategies.map((s) => s.id);
  }
  const visList = manifest.strategies
    .filter((s) => visible && visible.has(s.id))
    .map((s) => s.id);
  if (visList.length >= 2 && visList.length <= 14) {
    return visList;
  }
  return (
    manifest.presets.featured || manifest.strategies.slice(0, 8).map((s) => s.id)
  );
}

function selectPboStrategyIds(pboScope, manifest, visible) {
  if (pboScope === "active_preset") {
    const visList = manifest.strategies
      .filter((s) => visible && visible.has(s.id))
      .map((s) => s.id);
    if (visList.length >= 2) return visList;
    return (
      manifest.presets.featured || manifest.strategies.slice(0, 8).map((s) => s.id)
    );
  }
  if (pboScope === "fully_invested") {
    return manifest.strategies
      .filter(
        (s) =>
          s.id !== "equal_weight" &&
          s.family !== "Risk-Managed" &&
          s.family !== "Conformal Risk" &&
          s.family !== "Trend & Regime",
      )
      .map((s) => s.id);
  }
  // Default: "all_non_bench" (all non-benchmark strategies)
  return manifest.strategies
    .filter((s) => s.id !== "equal_weight")
    .map((s) => s.id);
}

export function computeQuantLabData(
  ql,
  { ds, bps, zoomRange, manifest, visible = null, getTrace, rfDaily = null },
) {
  if (!ds || !manifest) return { blend: null, boot: null, corr: null, pbo: null };
  const n = ds.dates.length;
  const [startIdx, endIdx] = zoomRange
    ? [Math.max(0, zoomRange[0]), Math.min(n - 1, zoomRange[1])]
    : [0, n - 1];

  ql.slots = resolveValidSlots(ql.slots, manifest.strategies);
  const blend = synthesizeCustomBlend(
    (stratId) => getTrace(ds.id, bps, stratId),
    ql.slots,
    ql.rebalMode,
    startIdx,
    endIdx,
    rfDaily,
  );
  ql.lastBlend = blend;

  if (ql.subMode === "stress") {
    const slotSig = ql.slots.map((s) => `${s.id}:${s.rawWeight}`).join(",");
    const cacheKey = `${ds.id}:${bps}:${startIdx}:${endIdx}:${ql.stressTarget}:${ql.rebalMode}:${ql.meanBlockLength}:${ql.seed}:${ql.stressTarget === "__blend__" ? slotSig : ""}`;
    if (ql.bootCacheKey !== cacheKey || !ql.lastBoot) {
      let focalDaily;
      let ewDaily;
      if (ql.stressTarget === "__blend__" && blend) {
        focalDaily = blend.blendDaily;
        ewDaily = blend.ewDaily;
      } else {
        const focalTrace = getTrace(ds.id, bps, ql.stressTarget);
        const ewTrace = getTrace(ds.id, bps, "equal_weight");
        const fullFocal = computeDailyReturns(focalTrace);
        const fullEw = computeDailyReturns(ewTrace);
        focalDaily = fullFocal.subarray(startIdx, endIdx + 1);
        ewDaily = fullEw.subarray(startIdx, endIdx + 1);
      }
      const rfWin =
        rfDaily && rfDaily.length >= endIdx + 1
          ? rfDaily.subarray(startIdx, endIdx + 1)
          : null;
      ql.lastBoot = runStationaryBlockBootstrap(focalDaily, ewDaily, {
        nPaths: ql.nPaths,
        meanBlockLength: ql.meanBlockLength,
        seed: ql.seed,
        minObs: 40,
        rfDaily: rfWin,
      });
      ql.bootCacheKey = cacheKey;
    }
  } else if (ql.subMode === "corr_pbo") {
    const matIds = selectMatrixStrategyIds(ql.matrixMode, manifest, visible);
    const pboIds = selectPboStrategyIds(ql.pboScope, manifest, visible);
    const cacheKey = `${ds.id}:${bps}:${startIdx}:${endIdx}:${ql.matrixMode}:${ql.pboScope}:${matIds.join(",")}|${pboIds.join(",")}`;
    if (ql.corrPboCacheKey !== cacheKey || !ql.lastCorr || !ql.lastPbo) {
      const metaMap = new Map(manifest.strategies.map((s) => [s.id, s]));
      const dailyCache = new Map();
      const getWindowDaily = (sid) => {
        if (dailyCache.has(sid)) return dailyCache.get(sid);
        const full = computeDailyReturns(getTrace(ds.id, bps, sid));
        const sliced = full.subarray(startIdx, endIdx + 1);
        dailyCache.set(sid, sliced);
        return sliced;
      };

      const nWin = endIdx - startIdx + 1;
      if (matIds.length >= 2 && nWin >= 10) {
        const matSeries = matIds.map((sid) => getWindowDaily(sid));
        const rawCorr = computeCorrelationMatrix(matSeries);
        const order = wardSeriationOrder(rawCorr);
        const m = order.length;
        const orderedIds = order.map((idx) => matIds[idx]);
        const orderedLabels = orderedIds.map(
          (sid) => metaMap.get(sid)?.short_label || sid,
        );
        const orderedMat = Array.from({ length: m }, (_, r) => {
          const row = new Float64Array(m);
          const srcR = order[r];
          for (let c = 0; c < m; c += 1) {
            row[c] = rawCorr[srcR][order[c]];
          }
          return row;
        });
        let offSum = 0;
        let offCnt = 0;
        for (let r = 0; r < m; r += 1) {
          for (let c = r + 1; c < m; c += 1) {
            offSum += orderedMat[r][c];
            offCnt += 1;
          }
        }
        ql.lastCorr = {
          ids: orderedIds,
          labels: orderedLabels,
          matrix: orderedMat,
          order,
          nObs: nWin,
          meanOffDiag: offCnt > 0 ? offSum / offCnt : 0,
        };
      } else {
        ql.lastCorr = null;
      }

      const rfWin =
        rfDaily && rfDaily.length >= endIdx + 1
          ? rfDaily.subarray(startIdx, endIdx + 1)
          : null;
      const pboEntries = pboIds.map((sid) => ({
        id: sid,
        daily: getWindowDaily(sid),
      }));
      ql.lastPbo = computeCscvPbo(pboEntries, {
        rfDaily: rfWin,
        nBlocks: 10,
        minObs: 200,
        tradingDays: 252,
        nHistBins: 12,
      });
      ql.corrPboCacheKey = cacheKey;
    }
  }

  return {
    blend: ql.lastBlend,
    boot: ql.lastBoot,
    corr: ql.lastCorr,
    pbo: ql.lastPbo,
    startIdx,
    endIdx,
  };
}

export function renderQuantLabControls(
  ql,
  {
    dom,
    manifest,
    theme,
    onUpdate,
  },
) {
  if (!manifest || !dom.quantLabControls) return;
  const isBlend = ql.subMode === "blend";
  const isStress = ql.subMode === "stress";
  const isCorr = ql.subMode === "corr_pbo";

  dom.quantLabControls.querySelectorAll("[data-ql-mode]").forEach((btn) => {
    btn.setAttribute(
      "aria-selected",
      String(btn.getAttribute("data-ql-mode") === ql.subMode),
    );
  });

  dom.qlBlendActions.classList.toggle("hidden", !isBlend);
  dom.qlBlendSlots.classList.toggle("hidden", !isBlend);
  dom.qlStressActions.classList.toggle("hidden", !isStress);
  if (dom.qlCorrActions) {
    dom.qlCorrActions.classList.toggle("hidden", !isCorr);
  }

  dom.qlBlendActions.querySelectorAll("[data-rebal]").forEach((btn) => {
    btn.setAttribute(
      "aria-checked",
      String(btn.getAttribute("data-rebal") === ql.rebalMode),
    );
  });

  // Render Blend Composer slot sliders
  if (isBlend) {
    const normalized = normalizeAllocations(ql.slots);
    dom.qlAddSlotBtn.disabled = ql.slots.length >= 4;
    dom.qlBlendSlots.innerHTML = "";

    ql.slots.forEach((slot, idx) => {
      const normPct = (normalized[idx]?.weight || 0) * 100;
      const row = document.createElement("div");
      row.className = "ql-slot";

      const swatch = document.createElement("span");
      swatch.className = "chip-swatch";
      swatch.style.backgroundColor = getStrategyColor(slot.id, theme);

      const sel = document.createElement("select");
      sel.className = "ql-select";
      sel.setAttribute("aria-label", `Blend strategy ${idx + 1}`);
      manifest.strategies.forEach((st) => {
        const opt = document.createElement("option");
        opt.value = st.id;
        opt.textContent = st.short_label;
        if (st.id === slot.id) opt.selected = true;
        sel.appendChild(opt);
      });
      sel.addEventListener("change", () => {
        ql.slots[idx].id = sel.value;
        ql.bootCacheKey = null;
        onUpdate(true);
      });

      const slider = document.createElement("input");
      slider.type = "range";
      slider.min = "0";
      slider.max = "100";
      slider.step = "1";
      slider.value = String(slot.rawWeight);
      slider.className = "ql-slider";
      slider.setAttribute("aria-label", `Weight slider for slot ${idx + 1}`);

      const pctLabel = document.createElement("span");
      pctLabel.className = "ql-pct";
      pctLabel.textContent = `${normPct.toFixed(0)}%`;

      slider.addEventListener("input", () => {
        ql.slots[idx].rawWeight = Number(slider.value);
        ql.bootCacheKey = null;
        // Update all percentage readouts in-place for smooth 60fps dragging
        const freshNorm = normalizeAllocations(ql.slots);
        dom.qlBlendSlots.querySelectorAll(".ql-pct").forEach((el, j) => {
          el.textContent = `${((freshNorm[j]?.weight || 0) * 100).toFixed(0)}%`;
        });
        onUpdate(false);
      });

      row.appendChild(swatch);
      row.appendChild(sel);
      row.appendChild(slider);
      row.appendChild(pctLabel);

      if (ql.slots.length > 2) {
        const rmBtn = document.createElement("button");
        rmBtn.type = "button";
        rmBtn.className = "ql-remove-btn";
        rmBtn.title = "Remove strategy slot";
        rmBtn.setAttribute("aria-label", `Remove blend slot ${idx + 1}`);
        rmBtn.textContent = "×";
        rmBtn.addEventListener("click", () => {
          ql.slots.splice(idx, 1);
          ql.bootCacheKey = null;
          onUpdate(true);
        });
        row.appendChild(rmBtn);
      }

      dom.qlBlendSlots.appendChild(row);
    });
  } else if (isStress) {
    // Populate Stress Fan focal strategy dropdown if needed
    if (dom.qlStressSelect.options.length !== manifest.strategies.length + 1) {
      dom.qlStressSelect.innerHTML = "";
      const blendOpt = document.createElement("option");
      blendOpt.value = "__blend__";
      blendOpt.textContent = "★ Active Custom Blend";
      dom.qlStressSelect.appendChild(blendOpt);
      manifest.strategies.forEach((st) => {
        const opt = document.createElement("option");
        opt.value = st.id;
        opt.textContent = `${st.label} (${st.family})`;
        dom.qlStressSelect.appendChild(opt);
      });
    }
    dom.qlStressSelect.value = ql.stressTarget;
    dom.qlBlockSelect.value = String(ql.meanBlockLength);
  } else if (isCorr && dom.qlCorrActions) {
    dom.qlCorrActions.querySelectorAll("[data-corr-matrix]").forEach((btn) => {
      btn.setAttribute(
        "aria-checked",
        String(btn.getAttribute("data-corr-matrix") === ql.matrixMode),
      );
    });
    if (dom.qlPboScope) {
      dom.qlPboScope.value = ql.pboScope;
    }
  }
}

export function renderQuantLabReadout(ql, dom, strategyMetaById = null) {
  if (!dom.qlReadout) return;
  if (ql.subMode === "blend" && ql.lastBlend) {
    const m = ql.lastBlend.metrics;
    const ew = ql.lastBlend.ewMetrics;
    const items = [
      {
        label: "Blend Net Ret",
        val: fmtPct(m.netReturn, 1, true),
        cls: m.netReturn >= 0 ? "is-positive" : "is-negative",
        sub: `EW ${fmtPct(ew.netReturn, 1, true)}`,
      },
      {
        label: "CAGR / Vol",
        val: `${fmtPct(m.cagr, 1, true)} / ${fmtPct(m.vol, 1, false)}`,
        cls: "",
        sub: ql.rebalMode === "buy_and_hold" ? "Buy & Hold" : "Daily Rebal",
      },
      {
        label: "Blend Sharpe",
        val: fmtNum(m.sharpe, 2),
        cls: m.sharpe >= ew.sharpe ? "is-positive" : "",
        sub: `EW ${fmtNum(ew.sharpe, 2)}`,
      },
      {
        label: "Max Drawdown",
        val: `-${(m.maxDrawdown * 100).toFixed(1)}%`,
        cls: m.maxDrawdown <= ew.maxDrawdown ? "is-positive" : "is-negative",
        sub: `EW -${(ew.maxDrawdown * 100).toFixed(1)}%`,
      },
      {
        label: "Numeraire E_T",
        val: fmtEVal(m.numeraireE),
        cls: m.numeraireE >= 1.0 ? "is-positive" : "is-negative",
        sub: `Peak ${fmtEVal(m.maxNumeraireE)}`,
      },
    ];
    dom.qlReadout.innerHTML = items
      .map(
        (it) => `
        <div class="ql-stat">
          <span class="ql-stat-label">${it.label}</span>
          <span class="ql-stat-val ${it.cls}">${it.val}</span>
          <span class="ql-stat-sub">${it.sub}</span>
        </div>
      `,
      )
      .join("");
  } else if (ql.subMode === "stress") {
    const boot = ql.lastBoot;
    if (!boot || !boot.valid) {
      dom.qlReadout.innerHTML = `
        <div class="ql-stat ql-stat-wide">
          <span class="ql-stat-label">Window Guard</span>
          <span class="ql-stat-val">${boot ? boot.reason : "Insufficient observations"}</span>
        </div>
      `;
      return;
    }
    const s = boot.summary;
    const items = [
      {
        label: "P(Beat EW)",
        val: `${(s.probBeatEw * 100).toFixed(0)}%`,
        cls: s.probBeatEw >= 0.5 ? "is-positive" : "is-negative",
        sub: `${boot.nPaths} paired paths`,
      },
      {
        label: "P(MaxDD > 20%)",
        val: `${(s.probMaxDd20 * 100).toFixed(0)}%`,
        cls: s.probMaxDd20 <= 0.35 ? "is-positive" : "is-negative",
        sub: `P95 DD -${(s.p95MaxDd * 100).toFixed(1)}%`,
      },
      {
        label: "P50 Terminal",
        val: fmtPct(s.medianTerminalReturn, 1, true),
        cls: s.medianTerminalReturn >= 0 ? "is-positive" : "is-negative",
        sub: `Med SR ${fmtNum(s.medianSharpe, 2)}`,
      },
      {
        label: "5th–95th Band",
        val: `${fmtPct(s.p05TerminalReturn, 0, true)} to ${fmtPct(s.p95TerminalReturn, 0, true)}`,
        cls: "",
        sub: `L=${boot.meanBlockLength}d · N=${boot.nObs}d`,
      },
      {
        label: "Median MaxDD",
        val: `-${(s.medianMaxDd * 100).toFixed(1)}%`,
        cls: "",
        sub: `Seed #${boot.seed % 10000}`,
      },
    ];
    dom.qlReadout.innerHTML = items
      .map(
        (it) => `
        <div class="ql-stat">
          <span class="ql-stat-label">${it.label}</span>
          <span class="ql-stat-val ${it.cls}">${it.val}</span>
          <span class="ql-stat-sub">${it.sub}</span>
        </div>
      `,
      )
      .join("");
  } else if (ql.subMode === "corr_pbo") {
    const corr = ql.lastCorr;
    const pbo = ql.lastPbo;
    const shortOf = (id) =>
      (strategyMetaById && strategyMetaById.get(id)?.short_label) || id;

    if (!pbo || !pbo.valid) {
      const meanRho = corr
        ? `${corr.meanOffDiag >= 0 ? "+" : ""}${corr.meanOffDiag.toFixed(2)}`
        : "n/a";
      const matDim = corr ? `${corr.ids.length}×${corr.ids.length}` : "n/a";
      const items = [
        {
          label: "CSCV PBO Guard",
          val: "≥200d Req",
          cls: "",
          sub: pbo ? `Window has ${pbo.nObs}d` : "Insufficient data",
          title: pbo ? pbo.reason : "",
        },
        {
          label: "Ward Matrix",
          val: matDim,
          cls: "",
          sub: corr ? `${corr.nObs}d active window` : "Need ≥10d",
          title: "",
        },
        {
          label: "Mean Pair Corr",
          val: meanRho,
          cls: "",
          sub: "Off-diagonal average",
          title: "",
        },
        {
          label: "CSCV Scope",
          val: `${pbo ? pbo.nStrategies : 0} strats`,
          cls: "",
          sub: "S=10 (252 splits)",
          title: "",
        },
        {
          label: "Stateful Caveat ⓘ",
          val: "Rank Stability",
          cls: "",
          sub: "Hover for note",
          title: STATEFUL_CSCV_CAVEAT,
        },
      ];
      dom.qlReadout.innerHTML = items
        .map(
          (it) => `
          <div class="ql-stat${it.title ? " ql-stat-info" : ""}"${it.title ? ` title="${it.title}"` : ""}>
            <span class="ql-stat-label">${it.label}</span>
            <span class="ql-stat-val ${it.cls}">${it.val}</span>
            <span class="ql-stat-sub">${it.sub}</span>
          </div>
        `,
        )
        .join("");
      return;
    }

    const topWinner = pbo.topIsWinners[0] || null;
    const btl = pbo.minBtl;
    const btlVal =
      btl && btl.minBtlYearsRawK !== null
        ? `${btl.minBtlYearsRawK.toFixed(1)}y`
        : "∞ (SR≤0)";
    const btlCls =
      btl && btl.sufficientRawK === true
        ? "is-positive"
        : btl && btl.sufficientRawK === false
          ? "is-negative"
          : "";
    const obsYrs =
      btl && btl.observedYears !== null ? `${btl.observedYears.toFixed(1)}y obs` : "";
    const btlTitle = btl
      ? `Bailey et al. (2014) MinBTL for top SR=${pbo.topSharpe.toFixed(2)} (${shortOf(pbo.topStrategyId)}) across K=${pbo.nStrategies} trials · Variance inflation=${btl.varianceInflation.toFixed(2)}× · ${
          btl.minBtlYearsNeff !== null
            ? `MinBTL(N_eff=${pbo.effectiveTrials.toFixed(2)})=${btl.minBtlYearsNeff.toFixed(1)}y`
            : `MinBTL(N_eff) guarded because N_eff=${pbo.effectiveTrials.toFixed(2)} < 2`
        }`
      : "";

    const pboCls =
      pbo.pbo < 0.4 ? "is-positive" : pbo.pbo > 0.6 ? "is-negative" : "";
    const meanLamSign = pbo.meanLogit >= 0 ? "+" : "";
    const medLamSign = pbo.medianLogit >= 0 ? "+" : "";
    const rsSign = pbo.isOosRankCorr >= 0 ? "+" : "";

    const items = [
      {
        label: "CSCV PBO (S=10) ⓘ",
        val: `${(pbo.pbo * 100).toFixed(1)}%`,
        cls: pboCls,
        sub: `IS/OOS r_s ${rsSign}${pbo.isOosRankCorr.toFixed(2)}`,
        title: STATEFUL_CSCV_CAVEAT,
      },
      {
        label: "Mean / Med Logit",
        val: `${meanLamSign}${pbo.meanLogit.toFixed(2)} / ${medLamSign}${pbo.medianLogit.toFixed(2)}`,
        cls: pbo.meanLogit >= 0 ? "is-positive" : "is-negative",
        sub: `${pbo.nSplits} splits · K=${pbo.nStrategies}`,
        title: "Mean and median out-of-sample rank logit across C(10, 5) = 252 splits",
      },
      {
        label: "Top IS Winner",
        val: topWinner ? shortOf(topWinner.id) : "n/a",
        cls: "",
        sub: topWinner ? `Won ${(topWinner.share * 100).toFixed(0)}% of splits` : "",
        title: pbo.topIsWinners
          .slice(0, 4)
          .map((w) => `${shortOf(w.id)}: ${(w.share * 100).toFixed(1)}%`)
          .join(" · "),
      },
      {
        label: "MinBTL (Raw K) ⓘ",
        val: btlVal,
        cls: btlCls,
        sub: `${obsYrs} · SR ${fmtNum(pbo.topSharpe, 2)}`,
        title: btlTitle,
      },
      {
        label: "Scope / N_eff ⓘ",
        val: `N_eff ${pbo.effectiveTrials.toFixed(2)}`,
        cls: "",
        sub: `${pbo.nObs}d · Stateful caveat`,
        title: STATEFUL_CSCV_CAVEAT,
      },
    ];

    dom.qlReadout.innerHTML = items
      .map(
        (it) => `
        <div class="ql-stat${it.title ? " ql-stat-info" : ""}"${it.title ? ` title="${it.title}"` : ""}>
          <span class="ql-stat-label">${it.label}</span>
          <span class="ql-stat-val ${it.cls}">${it.val}</span>
          <span class="ql-stat-sub">${it.sub}</span>
        </div>
      `,
      )
      .join("");
  }
}

export function bindQuantLabEvents(ql, { dom, manifest, onUpdate }) {
  dom.quantLabControls.querySelectorAll("[data-ql-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const next = btn.getAttribute("data-ql-mode");
      if (next && next !== ql.subMode) {
        ql.subMode = next;
        onUpdate(true);
      }
    });
  });

  dom.qlBlendActions.querySelectorAll("[data-rebal]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const next = btn.getAttribute("data-rebal");
      if (next && next !== ql.rebalMode) {
        ql.rebalMode = next;
        ql.bootCacheKey = null;
        onUpdate(true);
      }
    });
  });

  dom.qlBlendActions.querySelectorAll("[data-ql-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.getAttribute("data-ql-preset");
      if (key && DEFAULT_BLEND_PRESETS[key]) {
        ql.slots = DEFAULT_BLEND_PRESETS[key].map((s) => ({ ...s }));
        ql.bootCacheKey = null;
        onUpdate(true);
      }
    });
  });

  dom.qlAddSlotBtn.addEventListener("click", () => {
    if (ql.slots.length >= 4 || !manifest) return;
    const used = new Set(ql.slots.map((s) => s.id));
    const candidate =
      manifest.strategies.find((s) => !used.has(s.id) && s.id !== "equal_weight") ||
      manifest.strategies[0];
    ql.slots.push({ id: candidate.id, rawWeight: 20 });
    ql.bootCacheKey = null;
    onUpdate(true);
  });

  dom.qlStressSelect.addEventListener("change", () => {
    ql.stressTarget = dom.qlStressSelect.value;
    ql.bootCacheKey = null;
    onUpdate(true);
  });

  dom.qlBlockSelect.addEventListener("change", () => {
    ql.meanBlockLength = Number(dom.qlBlockSelect.value) || 10;
    ql.bootCacheKey = null;
    onUpdate(true);
  });

  dom.qlReseedBtn.addEventListener("click", () => {
    ql.seed = (ql.seed + 7919) >>> 0;
    ql.bootCacheKey = null;
    onUpdate(true);
  });

  if (dom.qlCorrActions) {
    dom.qlCorrActions.querySelectorAll("[data-corr-matrix]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const next = btn.getAttribute("data-corr-matrix");
        if (next && next !== ql.matrixMode) {
          ql.matrixMode = next;
          ql.corrPboCacheKey = null;
          onUpdate(true);
        }
      });
    });
  }

  if (dom.qlPboScope) {
    dom.qlPboScope.addEventListener("change", () => {
      ql.pboScope = dom.qlPboScope.value;
      ql.corrPboCacheKey = null;
      onUpdate(true);
    });
  }
}

export function buildQuantLabTooltipHtml(
  ql,
  { ds, strategyMetaById, theme, hoverIndex },
) {
  if (ql.subMode === "blend" && ql.lastBlend) {
    const b = ql.lastBlend;
    if (hoverIndex < 0 || hoverIndex >= b.length) return null;
    const dt = ds.dates[Math.min(b.endIdx, b.startIdx + hoverIndex)] || "";
    const rows = [
      {
        label: "Custom Blend",
        color: "var(--accent)",
        val: fmtPct(b.blendCum[hoverIndex], 1, true),
        dashed: false,
      },
      {
        label: "Equal-Weight",
        color: getStrategyColor("equal_weight", theme),
        val: fmtPct(b.ewCum[hoverIndex], 1, true),
        dashed: true,
      },
      ...b.components.map((c) => ({
        label: `${strategyMetaById.get(c.id)?.short_label || c.id} (${(c.weight * 100).toFixed(0)}%)`,
        color: getStrategyColor(c.id, theme),
        val: fmtPct(c.cum[hoverIndex], 1, true),
        dashed: false,
      })),
    ];
    return `
      <div class="tooltip-header">
        <span>${dt}</span>
        <span class="tooltip-sub">Custom Blend</span>
      </div>
      <div class="tooltip-list">
        ${rows
          .map(
            (r) => `
          <div class="tooltip-row">
            <span class="tooltip-name">
              <span class="chip-swatch${r.dashed ? " is-dashed" : ""}" style="background:${r.color}"></span>
              <span>${r.label}</span>
            </span>
            <span class="tooltip-val">${r.val}</span>
          </div>
        `,
          )
          .join("")}
      </div>
    `;
  }

  if (ql.subMode === "stress" && ql.lastBoot && ql.lastBoot.valid) {
    const boot = ql.lastBoot;
    if (hoverIndex < 0 || hoverIndex >= boot.sampleIndices.length) return null;
    const startIdx = ql.lastBlend ? ql.lastBlend.startIdx : 0;
    const dayIdx = Math.min(
      ds.dates.length - 1,
      startIdx + boot.sampleIndices[hoverIndex],
    );
    const dt = ds.dates[dayIdx] || "";
    return `
      <div class="tooltip-header">
        <span>${dt}</span>
        <span class="tooltip-sub">Block Bootstrap (${boot.nPaths}×)</span>
      </div>
      <div class="tooltip-list">
        <div class="tooltip-row"><span class="tooltip-name">95th Percentile</span><span class="tooltip-val">${fmtPct(boot.p95[hoverIndex], 1, true)}</span></div>
        <div class="tooltip-row"><span class="tooltip-name">75th Percentile</span><span class="tooltip-val">${fmtPct(boot.p75[hoverIndex], 1, true)}</span></div>
        <div class="tooltip-row"><span class="tooltip-name"><span class="chip-swatch" style="background:var(--accent)"></span><span>P50 Median</span></span><span class="tooltip-val">${fmtPct(boot.p50[hoverIndex], 1, true)}</span></div>
        <div class="tooltip-row"><span class="tooltip-name"><span class="chip-swatch" style="background:var(--positive)"></span><span>Realized Path</span></span><span class="tooltip-val">${fmtPct(boot.realized[hoverIndex], 1, true)}</span></div>
        <div class="tooltip-row"><span class="tooltip-name">25th Percentile</span><span class="tooltip-val">${fmtPct(boot.p25[hoverIndex], 1, true)}</span></div>
        <div class="tooltip-row"><span class="tooltip-name">5th Percentile</span><span class="tooltip-val">${fmtPct(boot.p05[hoverIndex], 1, true)}</span></div>
        <div class="tooltip-row"><span class="tooltip-name"><span class="chip-swatch is-dashed" style="background:${getStrategyColor("equal_weight", theme)}"></span><span>EW P50 Median</span></span><span class="tooltip-val">${fmtPct(boot.ewP50[hoverIndex], 1, true)}</span></div>
      </div>
    `;
  }
  return null;
}

export function buildCorrPboTooltipHtml(
  ql,
  { strategyMetaById, theme, hoverHeatmapCell, hoverHistBin, corrPboHit },
) {
  if (hoverHeatmapCell && corrPboHit && corrPboHit.heatmap) {
    const hm = corrPboHit.heatmap;
    const { r, c } = hoverHeatmapCell;
    if (r >= 0 && r < hm.m && c >= 0 && c < hm.m) {
      const idA = hm.ids[r];
      const idB = hm.ids[c];
      const metaA = strategyMetaById.get(idA);
      const metaB = strategyMetaById.get(idB);
      const rho = hm.matrix[r][c];
      const sign = rho >= 0 ? "+" : "";
      const r2 = rho * rho * 100;
      const dist = Math.sqrt(Math.max(0, 0.5 * (1 - rho)));
      return `
        <div class="tooltip-header">
          <span>Pairwise Correlation</span>
          <span class="tooltip-sub">Ward Order</span>
        </div>
        <div class="tooltip-list">
          <div class="tooltip-row">
            <span class="tooltip-name">
              <span class="chip-swatch" style="background:${getStrategyColor(idA, theme)}"></span>
              <span>${metaA ? metaA.short_label : idA}</span>
            </span>
            <span class="tooltip-val">${metaA ? metaA.family : ""}</span>
          </div>
          <div class="tooltip-row">
            <span class="tooltip-name">
              <span class="chip-swatch" style="background:${getStrategyColor(idB, theme)}"></span>
              <span>${metaB ? metaB.short_label : idB}</span>
            </span>
            <span class="tooltip-val">${metaB ? metaB.family : ""}</span>
          </div>
          <div class="tooltip-row"><span class="tooltip-name">Pearson ρ</span><span class="tooltip-val">${sign}${rho.toFixed(3)}</span></div>
          <div class="tooltip-row"><span class="tooltip-name">Shared Var (R²)</span><span class="tooltip-val">${r2.toFixed(1)}%</span></div>
          <div class="tooltip-row"><span class="tooltip-name">Ward Dist d_ij</span><span class="tooltip-val">${dist.toFixed(3)}</span></div>
        </div>
      `;
    }
  }

  if (
    hoverHistBin !== null &&
    hoverHistBin !== undefined &&
    corrPboHit &&
    corrPboHit.histBars &&
    corrPboHit.histBars[hoverHistBin] &&
    ql.lastPbo &&
    ql.lastPbo.valid
  ) {
    const bar = corrPboHit.histBars[hoverHistBin];
    const loStr = `${bar.lo >= 0 ? "+" : ""}${bar.lo.toFixed(2)}`;
    const hiStr = `${bar.hi >= 0 ? "+" : ""}${bar.hi.toFixed(2)}`;
    const sideLabel = bar.isOverfit ? "Overfit Tail (λ < 0)" : "Persistent (λ ≥ 0)";
    const sideCls = bar.isOverfit ? " val-neg" : " val-pos";
    return `
      <div class="tooltip-header">
        <span>Logit Bin [${loStr}, ${hiStr}]</span>
        <span class="tooltip-sub">CSCV S=10</span>
      </div>
      <div class="tooltip-list">
        <div class="tooltip-row"><span class="tooltip-name">Classification</span><span class="tooltip-val${sideCls}">${sideLabel}</span></div>
        <div class="tooltip-row"><span class="tooltip-name">Split Count</span><span class="tooltip-val">${bar.count} / ${ql.lastPbo.nSplits}</span></div>
        <div class="tooltip-row"><span class="tooltip-name">Share of Splits</span><span class="tooltip-val">${bar.pct.toFixed(1)}%</span></div>
        <div class="tooltip-row"><span class="tooltip-name">Overall PBO</span><span class="tooltip-val">${(ql.lastPbo.pbo * 100).toFixed(1)}%</span></div>
      </div>
    `;
  }

  return null;
}
