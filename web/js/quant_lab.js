/**
 * Quant Lab controller:
 *   Sub-mode A — Custom Blend Composer (2–4 strategies, auto-normalized live
 *                sliders, daily-rebalanced vs buy-and-hold synthesis, live KPIs)
 *   Sub-mode B — Stationary Block-Bootstrap Stress Fan (Politis & Romano 1994,
 *                200 seeded geometric-block paths, paired with Equal-Weight)
 */

import { getStrategyColor } from "./charts.js";
import {
  computeDailyReturns,
  fmtEVal,
  fmtNum,
  fmtPct,
  normalizeAllocations,
  runStationaryBlockBootstrap,
  synthesizeCustomBlend,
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
    { id: "online_erc", rawWeight: 30 },
    { id: "fixed_share_adahedge", rawWeight: 20 },
    { id: "risk_managed_eg", rawWeight: 20 },
  ],
};

export function createQuantLabState() {
  return {
    subMode: "blend", // "blend" | "stress"
    rebalMode: "daily_rebal", // "daily_rebal" | "buy_and_hold"
    slots: DEFAULT_BLEND_PRESETS.v4_triad.map((s) => ({ ...s })),
    stressTarget: "__blend__",
    meanBlockLength: 10,
    nPaths: 200,
    seed: 20260401,
    lastBlend: null,
    lastBoot: null,
    bootCacheKey: null,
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

export function computeQuantLabData(
  ql,
  { ds, bps, zoomRange, manifest, getTrace, rfDaily = null },
) {
  if (!ds || !manifest) return { blend: null, boot: null };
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
  }

  return { blend: ql.lastBlend, boot: ql.lastBoot, startIdx, endIdx };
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

  dom.quantLabControls.querySelectorAll("[data-ql-mode]").forEach((btn) => {
    btn.setAttribute(
      "aria-selected",
      String(btn.getAttribute("data-ql-mode") === ql.subMode),
    );
  });

  dom.qlBlendActions.classList.toggle("hidden", !isBlend);
  dom.qlBlendSlots.classList.toggle("hidden", !isBlend);
  dom.qlStressActions.classList.toggle("hidden", isBlend);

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
  } else {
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
  }
}

export function renderQuantLabReadout(ql, dom) {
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
