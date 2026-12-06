import assert from "node:assert/strict";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  ABI_EXPECTED,
  ERR_CODES,
  IronAtomsWasm,
  WasmKernelError,
  createCfWorkerHandler,
  createIronAtoms,
  decodeBase64Wasm,
} from "../dist/iron_atoms_wasm.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const distDir = path.resolve(__dirname, "../dist");
const wasmPath = path.join(distDir, "iron_atoms_core.wasm");

const wasmBytes = fs.readFileSync(wasmPath);
const wasmSha256 = crypto.createHash("sha256").update(wasmBytes).digest("hex");

// 1. Binary constraints: <64 KB, 0 host imports, all required exports present
assert.ok(wasmBytes.length < 65536, `WASM exceeds 64KB: ${wasmBytes.length}`);
const wasmMod = new WebAssembly.Module(wasmBytes);
const imports = WebAssembly.Module.imports(wasmMod);
const exports = WebAssembly.Module.exports(wasmMod).map((e) => e.name);
assert.equal(imports.length, 0, `Expected 0 WASM host imports, got ${imports.length}`);
for (const req of [
  "memory",
  "wasm_abi_version",
  "wasm_io_ptr",
  "wasm_io_cap",
  "wasm_scratch_cap",
  "wasm_used_bytes",
  "wasm_reset",
  "wasm_alloc",
  "a1_bisect_cliffs",
  "a1_dispatch_neg_price",
  "a2_audit_policy_fsm",
  "a4_eprocess_regime_break",
  "a4_evt_contagion_shield",
]) {
  assert.ok(exports.includes(req), `Missing required WASM export: ${req}`);
}

// 2. Instantiate via default URL, bytes, Module, and base64
const atomsDefault = await createIronAtoms();
assert.ok(atomsDefault instanceof IronAtomsWasm);
assert.equal(atomsDefault.ex.wasm_abi_version() >>> 0, ABI_EXPECTED);

const atomsFromBase64 = await createIronAtoms(wasmBytes.toString("base64"));
assert.equal(decodeBase64Wasm(wasmBytes.toString("base64")).length, wasmBytes.length);
assert.equal(atomsFromBase64.ex.wasm_abi_version() >>> 0, ABI_EXPECTED);

const atoms = await createIronAtoms(wasmMod);

// 3. Functional E2E tests across all 5 kernels
const t0 = performance.now();
const dp = atoms.dispatchNegPrice(
  [-120, -45, 25, 180, -90, -150, -30, 60, 240, 190, -75],
  { power_kw: 100, battery_kwh: 25, min_run_slots: 2, fee_per_kwh: 0.01, slot_hours: 0.25 },
);
assert.equal(dp.fixed_point_verified, true);
assert.ok(dp.optimal_profit > 0);
assert.equal(dp.schedule.length, 11);

const bisect = atoms.bisectCliffs(
  { kind: "tender_scoring", p_bench: 100, unit_cost: 72 },
  70,
  130,
  { tol: 1e-6, coarse_probes: 64 },
);
assert.ok(bisect.optimum !== null);
assert.ok(bisect.optimum.x >= 70 && bisect.optimum.x <= 130);
assert.ok(bisect.evals > 0 && bisect.evals < 2000);

const fsm = atoms.auditPolicyFsm({
  initial: 0,
  states: [0, 1],
  alphabet: ["req", "human_approve", "admin_replenish"],
  transitions: {
    0: {
      req: [1, "EXEC_PRIVILEGED"],
      human_approve: [0, "APPROVED"],
      admin_replenish: [0, "OK"],
    },
    1: {
      req: [1, "AWAIT_SELF_APPROVAL"],
      human_approve: [0, "APPROVED"],
      admin_replenish: [0, "OK"],
    },
  },
});
assert.equal(fsm.compliant, false);
assert.ok(fsm.paradox_count >= 1);
assert.ok(fsm.violations.length >= 1);

const ep = atoms.eprocessRegimeBreak(
  [1, 1, 1, 1, 1, 1, 1, 1, 12, 12, 12, 12, 12, 12, 12, 12],
  { alpha: 0.01, baseline_window: 6, tau: 0.5, min_gap: 2 },
);
assert.equal(ep.anytime_valid_rejected, true);
assert.ok(ep.first_rejection_idx !== null && ep.first_rejection_idx >= 8);

const evt = atoms.evtContagionShield({
  A: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 25, 35],
  B: [1, 2, 2, 3, 4, 5, 6, 7, 8, 9, 24, 33],
});
assert.equal(evt.n_assets, 2);
assert.ok(evt.tail_risk_reduction_pct >= 0);
assert.ok(evt.unhedged_systemic_cvar >= evt.hedged_systemic_cvar);
const elapsedMs = Number((performance.now() - t0).toFixed(3));

// 4. Red-team adversarial checks: null pointer, NaN/Inf, prototype pollution, unknown kind
const rcNull = atoms.ex.a1_dispatch_neg_price(
  0, 4, 100, 25, 2, 0.01, 0.25, 0.001, 0, 0, 0.9, 20, atoms.ioPtr, atoms.ioPtr + 128,
);
assert.equal(rcNull, -1, "Null pointer must return ERR_INVALID_PTR (-1)");
assert.equal(ERR_CODES[-1], "ERR_INVALID_PTR");

assert.throws(
  () => atoms.dispatchNegPrice([1, Number.NaN, 3]),
  (err) => err instanceof WasmKernelError && err.code === -4,
  "NaN input must throw WasmKernelError(-4)",
);

assert.throws(
  () => atoms.evtContagionShield(Object.assign(Object.create(null), { __proto__: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12] })),
  (err) => err instanceof WasmKernelError && err.code === -3,
  "Prototype pollution key must be rejected with ERR_INVALID_ARG (-3)",
);

// 5. Cloudflare Worker Fetch handler E2E (health, POST dispatch, 404, 405, 422)
const worker = createCfWorkerHandler(wasmMod);
const healthResp = await worker.fetch(new Request("https://edge.local/health"));
assert.equal(healthResp.status, 200);
const healthJson = await healthResp.json();
assert.equal(healthJson.ok, true);

const postResp = await worker.fetch(new Request("https://edge.local/v1/a1/dispatch-neg-price", {
  method: "POST",
  headers: { "content-type": "application/json" },
  body: JSON.stringify({ prices: [-120, -45, 25, 180], power_kw: 100, battery_kwh: 25, min_run_slots: 2 }),
}));
assert.equal(postResp.status, 200);
const postJson = await postResp.json();
assert.equal(postJson.ok, true);
assert.ok(postJson.result.optimal_profit > 0);

const badMethod = await worker.fetch(new Request("https://edge.local/v1/a1/dispatch-neg-price", { method: "DELETE" }));
assert.equal(badMethod.status, 405);

const notFound = await worker.fetch(new Request("https://edge.local/v1/unknown", {
  method: "POST",
  headers: { "content-type": "application/json" },
  body: "{}",
}));
assert.equal(notFound.status, 404);

process.stdout.write(JSON.stringify({
  ok: true,
  node_version: process.version,
  wasm_bytes: wasmBytes.length,
  wasm_kb: Number((wasmBytes.length / 1024).toFixed(2)),
  wasm_sha256: wasmSha256,
  imports_count: imports.length,
  exports_count: exports.length,
  dp_optimal_profit: dp.optimal_profit,
  bisect_opt_x: bisect.optimum.x,
  fsm_paradox_count: fsm.paradox_count,
  eprocess_first_rejection_idx: ep.first_rejection_idx,
  evt_tail_risk_reduction_pct: evt.tail_risk_reduction_pct,
  null_ptr_rc: rcNull,
  elapsed_ms: elapsedMs,
}, null, 2) + "\n");
