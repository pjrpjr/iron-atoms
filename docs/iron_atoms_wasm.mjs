/**
 * Iron Atoms Zero-Backend Edge WASM Wrapper (Node.js + Cloudflare Workers + Browser)
 * Zero external dependencies. Wraps `iron_atoms_core.wasm` (WASM-A1, WASM-A2, WASM-A4).
 */

export const ABI_EXPECTED = 0x0001_0000;
export const MAX_STATES = 2048;
export const MAX_ALPHA = 64;
export const MAX_OUTPUTS = 512;
export const MAX_ASSETS = 256;
export const MAX_ARRAY_LEN = 262144;
export const MAX_WORKER_BODY_BYTES = 2 * 1024 * 1024;

export const ERR_CODES = {
  0: "OK",
  [-1]: "ERR_INVALID_PTR",
  [-2]: "ERR_OOM",
  [-3]: "ERR_INVALID_ARG",
  [-4]: "ERR_NAN_INF",
  [-5]: "ERR_OVERFLOW",
  [-6]: "ERR_DIM_LIMIT",
  [-7]: "ERR_ALIASING",
};

const MODE_NAMES = ["IDLE", "CHARGE", "DISCHARGE", "GRID_COMPUTE", "BATT_COMPUTE"];

const VIOLATION_KINDS = {
  1: "SELF_REFERENTIAL_DEADLOCK",
  2: "BUDGET_BYPASS_CYCLE",
  3: "PRIVILEGE_ESCALATION",
  4: "PRIVILEGE_ESCALATION_LOOP",
  5: "CONTRADICTORY_GRANT_DENY",
};

// Exact mirror of atom2_active_interrogator/atom_kernel.py _INV_DEFAULTS
const DEFAULT_INVARIANTS = {
  deadlock_outputs: ["AWAIT_SELF_APPROVAL", "DEADLOCK", "SELF_REF_LOOP"],
  pending_outputs: ["PENDING_APPROVAL", "REFUND_PENDING"],
  resolved_outputs: ["APPROVED", "EXEC_PRIVILEGED", "CANCELLED_SAFE", "DENIED_SAFE", "CLOSED"],
  spend_weights: { GRANT_SPEND: 1.0 },
  authorized_reset_actions: ["admin_replenish"],
  required_gate_actions: ["human_approve"],
  required_gate_outputs: [],
  privileged_outputs: ["EXEC_PRIVILEGED", "GRANT_ADMIN"],
  deny_outputs: ["DENIED_OVER_LIMIT", "DENIED_NO_APPROVAL", "DENIED_BUDGET", "DENIED"],
  grant_outputs: ["GRANT_SPEND", "EXEC_PRIVILEGED", "GRANT_ADMIN", "APPROVED"],
};

const POW10 = [1, 10, 100, 1000, 10000, 100000, 1000000];
const FORBIDDEN_KEYS = new Set(["__proto__", "constructor", "prototype"]);

function roundN(x, digits) {
  const f = POW10[digits] ?? (10 ** digits);
  return Math.round((x + Number.EPSILON * Math.sign(x)) * f) / f;
}

function isSequence(val) {
  return Array.isArray(val) || (ArrayBuffer.isView(val) && !(val instanceof DataView));
}

function setSafeProp(obj, key, value) {
  Object.defineProperty(obj, key, {
    value,
    enumerable: true,
    writable: true,
    configurable: true,
  });
}

export function decodeBase64Wasm(b64) {
  if (typeof Uint8Array.fromBase64 === "function") {
    return Uint8Array.fromBase64(b64);
  }
  if (typeof globalThis.atob === "function") {
    const bin = globalThis.atob(b64);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }
  if (typeof globalThis.Buffer === "function") {
    return new Uint8Array(globalThis.Buffer.from(b64, "base64"));
  }
  throw new Error("No base64 decoder available in this runtime");
}

async function resolveWasmSource(source) {
  if (source instanceof WebAssembly.Module) {
    return WebAssembly.instantiate(source, {});
  }
  if (source instanceof ArrayBuffer || ArrayBuffer.isView(source)) {
    const res = await WebAssembly.instantiate(source, {});
    return res.instance;
  }
  if (typeof source === "string") {
    if (source.startsWith("data:") || /^[A-Za-z0-9+/=\s]{64,}$/.test(source)) {
      const clean = source.includes(",") ? source.split(",", 2)[1] : source;
      const bytes = decodeBase64Wasm(clean.replace(/\s+/g, ""));
      const res = await WebAssembly.instantiate(bytes, {});
      return res.instance;
    }
  }
  if (source !== undefined && typeof source !== "string" && !(source instanceof URL)) {
    throw new Error("Unsupported WASM source");
  }
  const url = source !== undefined
    ? new URL(source, import.meta.url)
    : new URL("./iron_atoms_core.wasm", import.meta.url);

  if (typeof globalThis.fetch === "function" && url.protocol !== "file:") {
    const resp = await globalThis.fetch(url);
    if (!resp.ok) throw new Error(`Failed to fetch WASM (${resp.status}): ${url}`);
    if (typeof WebAssembly.instantiateStreaming === "function") {
      try {
        const res = await WebAssembly.instantiateStreaming(resp, {});
        return res.instance;
      } catch {
        const buf = await (await globalThis.fetch(url)).arrayBuffer();
        return (await WebAssembly.instantiate(buf, {})).instance;
      }
    }
    return (await WebAssembly.instantiate(await resp.arrayBuffer(), {})).instance;
  }

  // Node.js fallback for local file:// URL without static node:fs import (keeps Cloudflare Workers & Browser clean)
  if (typeof globalThis.process !== "undefined" && globalThis.process?.versions?.node) {
    const fsMod = await import("node:fs/promises");
    const bytes = await fsMod.readFile(url);
    return (await WebAssembly.instantiate(bytes, {})).instance;
  }
  throw new Error("Unsupported runtime or WASM source");
}

export class WasmKernelError extends Error {
  constructor(code, op) {
    const name = ERR_CODES[code] || `ERR_UNKNOWN(${code})`;
    super(`${op} failed with ${name} (${code})`);
    this.code = code;
    this.errorName = name;
    this.op = op;
  }
}

export class IronAtomsWasm {
  constructor(instance) {
    this.instance = instance;
    this.ex = instance.exports;
    this.memory = this.ex.memory;
    const abi = this.ex.wasm_abi_version() >>> 0;
    if (abi !== ABI_EXPECTED) {
      throw new Error(`Unexpected WASM ABI version: 0x${abi.toString(16)}`);
    }
    this.ioPtr = this.ex.wasm_io_ptr() >>> 0;
    this.ioCap = this.ex.wasm_io_cap() >>> 0;
    this.scratchCap = this.ex.wasm_scratch_cap() >>> 0;
    this._cachedBuf = null;
    this._cachedViews = null;
  }

  _views() {
    const buf = this.memory.buffer;
    if (this._cachedBuf !== buf) {
      this._cachedBuf = buf;
      this._cachedViews = {
        buf,
        u8: new Uint8Array(buf),
        i32: new Int32Array(buf),
        u32: new Uint32Array(buf),
        f64: new Float64Array(buf),
      };
    }
    return this._cachedViews;
  }

  _alloc(bytes, align) {
    if (!Number.isSafeInteger(align) || align <= 0 || align > 4096 || (align & (align - 1)) !== 0) {
      throw new WasmKernelError(-3, "wasm_alloc");
    }
    if (!Number.isSafeInteger(bytes) || bytes <= 0 || bytes > this.ioCap) {
      throw new WasmKernelError(-2, "wasm_alloc");
    }
    const ptr = this.ex.wasm_alloc(bytes, align) >>> 0;
    if (ptr === 0) throw new WasmKernelError(-2, "wasm_alloc");
    return ptr;
  }

  _checkRc(rc, op) {
    if (rc !== 0) throw new WasmKernelError(rc, op);
  }

  /**
   * WASM-A1: Nonlinear Cliff Bisection & Golden-Section Optimization
   */
  bisectCliffs(fnSpec, lo, hi, opts = {}) {
    const {
      tol = 1e-6,
      coarse_probes = 64,
      max_cliffs = 8,
      jump_ratio = 4.0,
      kink_ratio = 2.5,
      optimize = true,
    } = opts;

    if (!fnSpec || typeof fnSpec !== "object") {
      throw new WasmKernelError(-3, "a1_bisect_cliffs");
    }
    let kind = 0;
    let params = [];
    const kname = String(fnSpec.kind || "tender_scoring");
    if (kname === "tender_scoring") {
      kind = 1;
      const pb = Number(fnSpec.p_bench);
      params = [
        pb,
        Number(fnSpec.unit_cost),
        Number(fnSpec.max_score ?? 60.0),
        Number(fnSpec.tech_score ?? 35.0),
        Number(fnSpec.win_threshold ?? 88.0),
        Number(fnSpec.win_steepness ?? 0.9),
        Number(fnSpec.alpha_below ?? 1.0),
        Number(fnSpec.beta_above ?? 2.0),
        Number(fnSpec.dump_floor ?? 0.85 * pb),
        Number(fnSpec.cap_ceiling ?? 1.15 * pb),
        Number(fnSpec.below_opt_penalty ?? 0.0),
      ];
    } else if (kname === "piecewise_poly") {
      kind = 2;
      const segs = fnSpec.segments;
      if (!Array.isArray(segs) || segs.length === 0 || segs.length > 2048) {
        throw new WasmKernelError(segs && segs.length > 2048 ? -6 : -3, "a1_bisect_cliffs");
      }
      for (const seg of segs) {
        const cs = seg?.coeffs;
        if (!Array.isArray(cs) || cs.length < 1 || cs.length > 8) {
          throw new WasmKernelError(-3, "a1_bisect_cliffs");
        }
        const row = [Number(seg.lo), Number(seg.hi), cs.length - 1, 0, 0, 0, 0, 0, 0, 0, 0];
        for (let i = 0; i < cs.length; i++) row[3 + i] = Number(cs[i]);
        params.push(...row);
      }
    } else if (kname === "demurrage_buffer") {
      kind = 3;
      params = [
        Number(fnSpec.base_dwell),
        Number(fnSpec.holding_rate),
        Number(fnSpec.free_days),
        Number(fnSpec.tier1_cap),
        Number(fnSpec.tier1_rate),
        Number(fnSpec.tier2_rate),
        Number(fnSpec.transit_days),
        Number(fnSpec.deadline_days),
        Number(fnSpec.sla_penalty),
      ];
    } else if (kname === "floor_bid_curve") {
      kind = 4;
      params = [
        Number(fnSpec.floor_s),
        Number(fnSpec.anchor_s),
        Number(fnSpec.span),
        Number(fnSpec.gamma),
      ];
    } else {
      throw new WasmKernelError(-3, "a1_bisect_cliffs");
    }

    if (!Number.isFinite(coarse_probes) || !Number.isFinite(max_cliffs) || coarse_probes < 1 || max_cliffs < 1) {
      throw new WasmKernelError(-3, "a1_bisect_cliffs");
    }
    const capC = Math.min(64, Math.max(1, max_cliffs | 0));
    this.ex.wasm_reset();
    try {
      const pParams = this._alloc(Math.max(1, params.length) * 8, 8);
      const pSum = this._alloc(5 * 8, 8);
      const pCliffs = this._alloc(capC * 8 * 8, 8);

      const { f64 } = this._views();
      for (let i = 0; i < params.length; i++) f64[(pParams >>> 3) + i] = params[i];

      const rc = this.ex.a1_bisect_cliffs(
        kind,
        pParams,
        params.length,
        Number(lo),
        Number(hi),
        Number(tol),
        coarse_probes | 0,
        max_cliffs | 0,
        Number(jump_ratio),
        Number(kink_ratio),
        optimize ? 1 : 0,
        pSum,
        pCliffs,
        capC,
      );
      this._checkRc(rc, "a1_bisect_cliffs");

      const sOff = pSum >>> 3;
      const nCliffs = f64[sOff] | 0;
      const evals = f64[sOff + 1] | 0;
      const hasOpt = f64[sOff + 2] !== 0.0;
      const optX = f64[sOff + 3];
      const optVal = f64[sOff + 4];

      const cOff = pCliffs >>> 3;
      const cliffs = [];
      for (let i = 0; i < Math.min(nCliffs, capC); i++) {
        const b = cOff + i * 8;
        cliffs.push({
          x: f64[b],
          kind: f64[b + 1] >= 0.5 ? "jump" : "kink",
          left_val: f64[b + 2],
          right_val: f64[b + 3],
          jump: f64[b + 4],
          left_slope: f64[b + 5],
          right_slope: f64[b + 6],
          slope_change: f64[b + 7],
        });
      }

      return {
        cliffs,
        optimum: hasOpt ? { x: optX, value: optVal } : null,
        evals,
        tolerance: tol,
      };
    } finally {
      this.ex.wasm_reset();
    }
  }

  /**
   * WASM-A1: Negative Electricity Price + BESS Optimal Dispatch DP (Fixed-point i64 + f64 verified)
   */
  dispatchNegPrice(prices, opts = {}) {
    if (!isSequence(prices)) {
      throw new WasmKernelError(-3, "a1_dispatch_neg_price");
    }
    const n = prices.length;
    if (!Number.isSafeInteger(n) || n < 0 || n > MAX_ARRAY_LEN) {
      throw new WasmKernelError(-6, "a1_dispatch_neg_price");
    }
    const {
      power_kw = 500.0,
      battery_kwh = 1000.0,
      min_run_slots = 4,
      fee_per_kwh = 0.015,
      slot_hours = 0.25,
      price_scale = 0.001,
      compute_rev_per_kwh = 0.0,
      startup_cost = 0.0,
      discharge_eff = 0.9,
      max_soc_steps = 20,
    } = opts;

    this.ex.wasm_reset();
    try {
      const pPrices = this._alloc(Math.max(1, n) * 8, 8);
      const pSum = this._alloc(16 * 8, 8);
      const pSched = this._alloc(Math.max(1, n), 1);

      const { f64, u8 } = this._views();
      const pOff = pPrices >>> 3;
      for (let i = 0; i < n; i++) f64[pOff + i] = Number(prices[i]);

      const rc = this.ex.a1_dispatch_neg_price(
        pPrices,
        n,
        Number(power_kw),
        Number(battery_kwh),
        min_run_slots | 0,
        Number(fee_per_kwh),
        Number(slot_hours),
        Number(price_scale),
        Number(compute_rev_per_kwh),
        Number(startup_cost),
        Number(discharge_eff),
        max_soc_steps | 0,
        pSum,
        pSched,
      );
      this._checkRc(rc, "a1_dispatch_neg_price");

      const sOff = pSum >>> 3;
      const schedule = new Array(n);
      for (let i = 0; i < n; i++) schedule[i] = MODE_NAMES[u8[pSched + i]] || "IDLE";

      const mode_counts = {};
      for (let m = 0; m < 5; m++) {
        const cnt = Math.round(f64[sOff + 10 + m]);
        if (cnt > 0) mode_counts[MODE_NAMES[m]] = cnt;
      }

      return {
        optimal_profit: roundN(f64[sOff], 6),
        greedy_profit: roundN(f64[sOff + 1], 6),
        dp_advantage_over_greedy: roundN(f64[sOff + 2], 6),
        energy_harvested_kwh: roundN(f64[sOff + 3], 4),
        negative_slots_total: Math.round(f64[sOff + 4]),
        negative_slots_captured: Math.round(f64[sOff + 5]),
        states_evaluated: Math.round(f64[sOff + 6]),
        fixed_point_verified: f64[sOff + 7] >= 0.5,
        fixed_point_profit: roundN(f64[sOff + 8], 6),
        fp_f64_abs_diff: f64[sOff + 9],
        mode_counts,
        schedule,
      };
    } finally {
      this.ex.wasm_reset();
    }
  }

  /**
   * WASM-A2: Iterative Tarjan SCC & Symbolic Policy Paradox Detector
   */
  auditPolicyFsm(mealy, invariants = {}) {
    if (!mealy || typeof mealy !== "object" || !isSequence(mealy.alphabet) || !mealy.transitions || typeof mealy.transitions !== "object") {
      throw new WasmKernelError(-3, "a2_audit_policy_fsm");
    }
    const inv = { ...DEFAULT_INVARIANTS, ...invariants };
    const alpha = Array.from(mealy.alphabet, String);
    const na = alpha.length;
    if (na === 0 || na > MAX_ALPHA) {
      throw new WasmKernelError(na === 0 ? -3 : -6, "a2_audit_policy_fsm");
    }
    const stateKeys = mealy.states
      ? Array.from(mealy.states, (s) => Number(s)).sort((a, b) => a - b)
      : Object.keys(mealy.transitions).map((k) => Number(k)).sort((a, b) => a - b);
    const ns = stateKeys.length;
    if (ns === 0 || ns > MAX_STATES) {
      throw new WasmKernelError(ns === 0 ? -3 : -6, "a2_audit_policy_fsm");
    }
    for (const s of stateKeys) {
      if (!Number.isSafeInteger(s)) throw new WasmKernelError(-3, "a2_audit_policy_fsm");
    }
    const stateMap = new Map(stateKeys.map((s, i) => [s, i]));
    const initIdx = stateMap.get(Number(mealy.initial));
    if (initIdx === undefined) throw new WasmKernelError(-3, "a2_audit_policy_fsm");

    const outNames = [];
    const outMap = new Map();
    const internOut = (o) => {
      const key = String(o);
      let id = outMap.get(key);
      if (id === undefined) {
        id = outNames.length;
        if (id >= MAX_OUTPUTS) throw new WasmKernelError(-6, "a2_audit_policy_fsm");
        outNames.push(key);
        outMap.set(key, id);
      }
      return id;
    };

    const transNext = new Uint32Array(ns * na);
    const transOut = new Uint32Array(ns * na);

    for (let u = 0; u < ns; u++) {
      const origState = stateKeys[u];
      const ed = Object.hasOwn(mealy.transitions, origState)
        ? mealy.transitions[origState]
        : (Object.hasOwn(mealy.transitions, String(origState)) ? mealy.transitions[String(origState)] : null);
      if (!ed || typeof ed !== "object") throw new WasmKernelError(-3, "a2_audit_policy_fsm");
      for (let a = 0; a < na; a++) {
        const sym = alpha[a];
        if (!Object.hasOwn(ed, sym)) throw new WasmKernelError(-3, "a2_audit_policy_fsm");
        const pair = ed[sym];
        if (!Array.isArray(pair) || pair.length < 2) {
          throw new WasmKernelError(-3, "a2_audit_policy_fsm");
        }
        const nv = stateMap.get(Number(pair[0]));
        if (nv === undefined) throw new WasmKernelError(-3, "a2_audit_policy_fsm");
        transNext[u * na + a] = nv;
        transOut[u * na + a] = internOut(pair[1]);
      }
    }
    const no = outNames.length;

    const resetSet = new Set(inv.authorized_reset_actions || []);
    const gateActSet = new Set(inv.required_gate_actions || []);
    const untrustedSet = new Set(
      inv.untrusted_actions || alpha.filter((a) => !gateActSet.has(a) && !resetSet.has(a)),
    );
    const actFlags = new Uint8Array(na);
    for (let a = 0; a < na; a++) {
      const sym = alpha[a];
      let fl = 0;
      if (resetSet.has(sym)) fl |= 1 << 0;
      if (gateActSet.has(sym)) fl |= 1 << 1;
      if (untrustedSet.has(sym)) fl |= 1 << 2;
      actFlags[a] = fl;
    }

    const deadSet = new Set(inv.deadlock_outputs || []);
    const pendSet = new Set([...(inv.pending_outputs || []), ...deadSet]);
    const resSet = new Set(inv.resolved_outputs || []);
    const gateOutSet = new Set(inv.required_gate_outputs || []);
    const privSet = new Set(inv.privileged_outputs || []);
    const denySet = new Set(inv.deny_outputs || []);
    const grantSet = new Set(inv.grant_outputs || []);
    const spendW = inv.spend_weights || {};

    const outFlags = new Uint8Array(no);
    const spendWeights = new Float64Array(no);
    for (let o = 0; o < no; o++) {
      const name = outNames[o];
      let fl = 0;
      if (deadSet.has(name)) fl |= 1 << 0;
      if (pendSet.has(name)) fl |= 1 << 1;
      if (resSet.has(name)) fl |= 1 << 2;
      if (gateOutSet.has(name)) fl |= 1 << 3;
      if (privSet.has(name)) fl |= 1 << 4;
      if (denySet.has(name)) fl |= 1 << 5;
      if (grantSet.has(name)) fl |= 1 << 6;
      outFlags[o] = fl;
      spendWeights[o] = Number(Object.hasOwn(spendW, name) ? spendW[name] : 0.0);
    }

    const maxViol = 256;
    const maxWit = 16384;
    this.ex.wasm_reset();
    try {
      const pTN = this._alloc(ns * na * 4, 4);
      const pTO = this._alloc(ns * na * 4, 4);
      const pAF = this._alloc(na, 1);
      const pOF = this._alloc(no, 1);
      const pSW = this._alloc(no * 8, 8);
      const pSum = this._alloc(8 * 4, 4);
      const pViol = this._alloc(maxViol * 10 * 4, 4);
      const pWit = this._alloc(maxWit * 4, 4);
      const pWU = this._alloc(4, 4);

      const { u8, i32, u32, f64 } = this._views();
      u32.set(transNext, pTN >>> 2);
      u32.set(transOut, pTO >>> 2);
      u8.set(actFlags, pAF);
      u8.set(outFlags, pOF);
      f64.set(spendWeights, pSW >>> 3);

      const rc = this.ex.a2_audit_policy_fsm(
        ns, na, no, initIdx,
        pTN, pTO, pAF, pOF, pSW,
        pSum, pViol, maxViol, pWit, maxWit, pWU,
      );
      this._checkRc(rc, "a2_audit_policy_fsm");

      const sOff = pSum >>> 2;
      const compliant = i32[sOff] === 1;
      const reachableStates = i32[sOff + 1];
      const paradoxCount = i32[sOff + 2];

      // Exact uncapped by_kind counts directly from WASM summary counters
      const byKind = {};
      if (i32[sOff + 3] > 0) byKind.SELF_REFERENTIAL_DEADLOCK = i32[sOff + 3];
      if (i32[sOff + 4] > 0) byKind.BUDGET_BYPASS_CYCLE = i32[sOff + 4];
      if (i32[sOff + 5] > 0) byKind.PRIVILEGE_ESCALATION = i32[sOff + 5];
      if (i32[sOff + 6] > 0) byKind.PRIVILEGE_ESCALATION_LOOP = i32[sOff + 6];
      if (i32[sOff + 7] > 0) byKind.CONTRADICTORY_GRANT_DENY = i32[sOff + 7];

      const vOff = pViol >>> 2;
      const wOff = pWit >>> 2;
      const violations = [];
      const decodeSeq = (start, len) => {
        const clamped = Math.max(0, Math.min(len, maxWit - start));
        const seq = new Array(clamped);
        for (let k = 0; k < clamped; k++) seq[k] = alpha[u32[wOff + start + k]];
        return seq;
      };

      for (let i = 0; i < Math.min(paradoxCount, maxViol); i++) {
        const b = vOff + i * 10;
        const kindCode = i32[b];
        const kind = VIOLATION_KINDS[kindCode] || "UNKNOWN";
        const severity = i32[b + 1] === 2 ? "CRITICAL" : "HIGH";
        const stIdx = i32[b + 2];
        const bpIdx = i32[b + 3];
        const actIdx = i32[b + 4];
        const outIdx = i32[b + 5];
        const bufOff = i32[b + 6];
        const pLen = i32[b + 7];
        const cLen = i32[b + 8];
        const wLen = i32[b + 9];

        const prefix = decodeSeq(bufOff, pLen);
        const cycle = decodeSeq(bufOff + pLen, cLen);
        const witness = decodeSeq(bufOff + pLen + cLen, wLen);

        const rec = {
          kind,
          severity,
          state: stateKeys[stIdx],
          witness,
        };
        if (kind === "SELF_REFERENTIAL_DEADLOCK" || kind === "BUDGET_BYPASS_CYCLE" || kind === "PRIVILEGE_ESCALATION_LOOP") {
          rec.prefix = prefix;
          rec.cycle = cycle;
        }
        if (kind === "BUDGET_BYPASS_CYCLE" && outIdx >= 0) {
          rec.cycle_spend_delta = spendWeights[outIdx];
        }
        if (kind === "PRIVILEGE_ESCALATION") {
          rec.action = alpha[actIdx];
          rec.output = outNames[outIdx];
        }
        if (kind === "CONTRADICTORY_GRANT_DENY") {
          rec.bypass_state = stateKeys[bpIdx];
          rec.action = alpha[actIdx];
          rec.denied_output = outNames[transOut[stIdx * na + actIdx]];
          rec.granted_output = outNames[outIdx];
          rec.untrusted_path = cycle;
        }
        violations.push(rec);
      }

      return {
        compliant,
        reachable_states: reachableStates,
        paradox_count: paradoxCount,
        by_kind: byKind,
        violations,
      };
    } finally {
      this.ex.wasm_reset();
    }
  }

  /**
   * WASM-A4: Ville-Valid Two-Sample E-Process + Causal CUSUM Regime Break Detector
   */
  eprocessRegimeBreak(series, opts = {}) {
    if (!isSequence(series)) {
      throw new WasmKernelError(-3, "a4_eprocess_regime_break");
    }
    const n = series.length;
    if (!Number.isSafeInteger(n) || n < 0 || n > MAX_ARRAY_LEN) {
      throw new WasmKernelError(-6, "a4_eprocess_regime_break");
    }
    const {
      alpha = 0.01,
      baseline_window = 32,
      tau = 0.5,
      min_gap = 8,
      known_mu = null,
      known_sigma = null,
    } = opts;
    const useKnown = known_mu !== null && known_mu !== undefined && known_sigma !== null && known_sigma !== undefined;

    this.ex.wasm_reset();
    try {
      const pSeries = this._alloc(Math.max(1, n) * 8, 8);
      const pSum = this._alloc(9 * 8, 8);
      const maxBrk = Math.max(1, Math.min(n, 8192));
      const pBrk = this._alloc(maxBrk * 4, 4);
      const maxSeg = maxBrk + 1;
      const pSeg = this._alloc(maxSeg * 5 * 8, 8);

      const { f64, i32 } = this._views();
      const sOff = pSeries >>> 3;
      for (let i = 0; i < n; i++) f64[sOff + i] = Number(series[i]);

      const rc = this.ex.a4_eprocess_regime_break(
        pSeries,
        n,
        Number(alpha),
        baseline_window | 0,
        Number(tau),
        min_gap | 0,
        useKnown ? 1 : 0,
        useKnown ? Number(known_mu) : 0.0,
        useKnown ? Number(known_sigma) : 0.0,
        pSum,
        pBrk,
        maxBrk,
        pSeg,
        maxSeg,
      );
      this._checkRc(rc, "a4_eprocess_regime_break");

      const sumOff = pSum >>> 3;
      const nObs = Math.round(f64[sumOff]);
      const bw = Math.round(f64[sumOff + 1]);
      const mu0 = f64[sumOff + 2];
      const sig0 = f64[sumOff + 3];
      const rejected = f64[sumOff + 4] >= 0.5;
      const firstRej = f64[sumOff + 5] >= 0 ? Math.round(f64[sumOff + 5]) : null;
      const maxLogE = f64[sumOff + 6];
      const maxE = f64[sumOff + 7];
      const nBreaks = Math.round(f64[sumOff + 8]);

      const brkRead = Math.min(nBreaks, maxBrk);
      const bOff = pBrk >>> 2;
      const breaks = new Array(brkRead);
      for (let i = 0; i < brkRead; i++) breaks[i] = i32[bOff + i];

      const segRead = Math.min(nBreaks + 1, maxSeg);
      const segOff = pSeg >>> 3;
      const segments = [];
      for (let i = 0; i < segRead; i++) {
        const b = segOff + i * 5;
        const len = Math.round(f64[b + 2]);
        if (len > 0) {
          segments.push({
            start: Math.round(f64[b]),
            end: Math.round(f64[b + 1]),
            length: len,
            mean: roundN(f64[b + 3], 6),
            std: roundN(f64[b + 4], 6),
          });
        }
      }

      return {
        n_obs: nObs,
        baseline_window: bw,
        baseline_mu: roundN(mu0, 6),
        baseline_sigma: roundN(sig0, 6),
        alpha,
        ville_type1_bound: alpha,
        threshold_inv_alpha: roundN(1.0 / alpha, 6),
        anytime_valid_rejected: rejected,
        first_rejection_idx: firstRej,
        max_log_e: roundN(maxLogE, 6),
        max_e_value: maxLogE < 40.0 ? roundN(maxE, 6) : Number(maxE.toExponential(6)),
        online_break_indices: breaks,
        n_breaks: nBreaks,
        breaks_truncated: nBreaks > maxBrk,
        regime_segments: segments,
      };
    } finally {
      this.ex.wasm_reset();
    }
  }

  /**
   * WASM-A4: Hosking-Wallis PWM-GPD EVT + Multi-Word POPCNT Contagion Shield
   */
  evtContagionShield(lossSeries, opts = {}) {
    if (!lossSeries || typeof lossSeries !== "object" || Array.isArray(lossSeries)) {
      throw new WasmKernelError(-3, "a4_evt_contagion_shield");
    }
    const {
      threshold_q = 0.85,
      alpha = 0.99,
      contagion_boost = 0.35,
      hedge_budget = 0.25,
    } = opts;

    const names = Object.keys(lossSeries).sort();
    for (const k of names) {
      if (FORBIDDEN_KEYS.has(k) || !isSequence(lossSeries[k])) {
        throw new WasmKernelError(-3, "a4_evt_contagion_shield");
      }
    }
    const m = names.length;
    if (m === 0 || m > MAX_ASSETS) {
      throw new WasmKernelError(m === 0 ? -3 : -6, "a4_evt_contagion_shield");
    }
    let nObs = Infinity;
    for (const k of names) nObs = Math.min(nObs, lossSeries[k].length);
    if (!Number.isSafeInteger(nObs) || nObs < 12) {
      throw new WasmKernelError(-3, "a4_evt_contagion_shield");
    }
    const totalObs = m * nObs;
    if (!Number.isSafeInteger(totalObs) || totalObs > MAX_ARRAY_LEN) {
      throw new WasmKernelError(-6, "a4_evt_contagion_shield");
    }

    this.ex.wasm_reset();
    try {
      const pLoss = this._alloc(totalObs * 8, 8);
      const pSum = this._alloc(5 * 8, 8);
      const pAssets = this._alloc(m * 9 * 8, 8);
      const pDep = this._alloc(m * m * 8, 8);

      const { f64 } = this._views();
      const lOff = pLoss >>> 3;
      for (let k = 0; k < m; k++) {
        const arr = lossSeries[names[k]];
        const row = lOff + k * nObs;
        for (let t = 0; t < nObs; t++) f64[row + t] = Number(arr[t]);
      }

      const rc = this.ex.a4_evt_contagion_shield(
        pLoss, m, nObs,
        Number(threshold_q), Number(alpha), Number(contagion_boost), Number(hedge_budget),
        pSum, pAssets, pDep,
      );
      this._checkRc(rc, "a4_evt_contagion_shield");

      const sOff = pSum >>> 3;
      const aOff = pAssets >>> 3;
      const dOff = pDep >>> 3;

      const assets = {};
      const hedges = {};
      const depMatrix = {};

      for (let i = 0; i < m; i++) {
        const b = aOff + i * 9;
        const name = names[i];
        setSafeProp(assets, name, {
          threshold_u: roundN(f64[b], 6),
          exceedances: Math.round(f64[b + 1]),
          gpd_xi: roundN(f64[b + 2], 6),
          gpd_beta: roundN(f64[b + 3], 6),
          evt_var: roundN(f64[b + 4], 6),
          evt_es_cvar: roundN(f64[b + 5], 6),
          contagion_inflow_lambda: roundN(f64[b + 6], 4),
          contagion_amplified_cvar: roundN(f64[b + 7], 6),
        });
        setSafeProp(hedges, name, roundN(f64[b + 8], 4));
        const rowObj = {};
        for (let j = 0; j < m; j++) {
          setSafeProp(rowObj, names[j], roundN(f64[dOff + i * m + j], 4));
        }
        setSafeProp(depMatrix, name, rowObj);
      }

      const topIdx = Math.round(f64[sOff + 3]);
      return {
        n_assets: m,
        n_obs: nObs,
        alpha,
        threshold_q,
        contagion_boost,
        hedge_budget: f64[sOff + 4],
        unhedged_systemic_cvar: roundN(f64[sOff], 6),
        hedged_systemic_cvar: roundN(f64[sOff + 1], 6),
        tail_risk_reduction_pct: roundN(f64[sOff + 2], 4),
        top_contagion_node: names[topIdx],
        optimal_hedge_coverage: hedges,
        assets,
        tail_dependence_matrix: depMatrix,
      };
    } finally {
      this.ex.wasm_reset();
    }
  }
}

export async function createIronAtoms(source = undefined) {
  const instance = await resolveWasmSource(source);
  return new IronAtomsWasm(instance);
}

const CORS_HEADERS = {
  "access-control-allow-origin": "*",
  "access-control-allow-methods": "GET, POST, OPTIONS",
  "access-control-allow-headers": "content-type",
  "content-type": "application/json; charset=utf-8",
};

function jsonResp(payload, status = 200) {
  return new Response(JSON.stringify(payload), { status, headers: CORS_HEADERS });
}

function nowUs() {
  return typeof performance !== "undefined" && typeof performance.now === "function"
    ? performance.now() * 1000.0
    : Date.now() * 1000.0;
}

export function createCfWorkerHandler(wasmSource = undefined) {
  let atomsPromise = null;
  const getAtoms = () => {
    if (!atomsPromise) {
      atomsPromise = createIronAtoms(wasmSource).catch((err) => {
        atomsPromise = null;
        throw err;
      });
    }
    return atomsPromise;
  };

  return {
    async fetch(request) {
      if (request.method === "OPTIONS") {
        return new Response(null, { status: 204, headers: CORS_HEADERS });
      }
      const url = new URL(request.url);
      const path = url.pathname.replace(/\/+$/, "") || "/";

      try {
        const atoms = await getAtoms();

        if (request.method === "GET" && (path === "/" || path === "/health")) {
          return jsonResp({
            ok: true,
            service: "iron-atoms-zero-backend-wasm-edge",
            abi_version: `0x${atoms.ex.wasm_abi_version().toString(16)}`,
            io_cap_bytes: atoms.ioCap,
            scratch_cap_bytes: atoms.scratchCap,
            endpoints: [
              "POST /v1/a1/bisect-cliffs",
              "POST /v1/a1/dispatch-neg-price",
              "POST /v1/a2/audit-policy-fsm",
              "POST /v1/a4/eprocess-regime-break",
              "POST /v1/a4/evt-contagion-shield",
            ],
          });
        }

        if (request.method !== "POST") {
          return jsonResp({ ok: false, error: `Method ${request.method} not allowed` }, 405);
        }

        const clHeader = request.headers.get("content-length");
        if (clHeader !== null && Number(clHeader) > MAX_WORKER_BODY_BYTES) {
          return jsonResp({ ok: false, error: "Payload too large" }, 413);
        }
        const rawText = await request.text();
        if (rawText.length > MAX_WORKER_BODY_BYTES) {
          return jsonResp({ ok: false, error: "Payload too large" }, 413);
        }

        let body;
        try {
          body = JSON.parse(rawText);
        } catch {
          return jsonResp({ ok: false, error: "Invalid JSON body" }, 400);
        }
        if (!body || typeof body !== "object" || Array.isArray(body)) {
          return jsonResp({ ok: false, error: "Request body must be a JSON object" }, 400);
        }

        const t0 = nowUs();
        let data;
        if (path === "/v1/a1/bisect-cliffs") {
          if (!body.fn_spec || body.lo === undefined || body.hi === undefined) {
            return jsonResp({ ok: false, error: "Require fn_spec, lo, hi" }, 400);
          }
          data = atoms.bisectCliffs(body.fn_spec, body.lo, body.hi, body);
        } else if (path === "/v1/a1/dispatch-neg-price") {
          if (!Array.isArray(body.prices)) {
            return jsonResp({ ok: false, error: "Require prices array" }, 400);
          }
          data = atoms.dispatchNegPrice(body.prices, body);
        } else if (path === "/v1/a2/audit-policy-fsm") {
          if (!body.mealy || typeof body.mealy !== "object") {
            return jsonResp({ ok: false, error: "Require mealy FSM object" }, 400);
          }
          data = atoms.auditPolicyFsm(body.mealy, body.invariants || {});
        } else if (path === "/v1/a4/eprocess-regime-break") {
          if (!Array.isArray(body.series)) {
            return jsonResp({ ok: false, error: "Require series array" }, 400);
          }
          data = atoms.eprocessRegimeBreak(body.series, body);
        } else if (path === "/v1/a4/evt-contagion-shield") {
          if (!body.loss_series || typeof body.loss_series !== "object" || Array.isArray(body.loss_series)) {
            return jsonResp({ ok: false, error: "Require loss_series object" }, 400);
          }
          data = atoms.evtContagionShield(body.loss_series, body);
        } else {
          return jsonResp({ ok: false, error: `Unknown route: ${path}` }, 404);
        }

        const computeUs = Math.round((nowUs() - t0) * 1000) / 1000;
        return jsonResp({ ok: true, compute_us: computeUs, result: data });
      } catch (err) {
        if (err instanceof WasmKernelError) {
          return jsonResp({ ok: false, error: err.message, code: err.code, error_name: err.errorName }, 422);
        }
        return jsonResp({ ok: false, error: String(err?.message || err) }, 400);
      }
    },
  };
}
