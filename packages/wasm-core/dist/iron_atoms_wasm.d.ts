/**
 * TypeScript declarations for `@iron-atoms/wasm-core` (`iron_atoms_wasm.mjs`).
 * Zero external runtime dependencies.
 */

export declare const ABI_EXPECTED: 0x00010000;
export declare const MAX_STATES: 2048;
export declare const MAX_ALPHA: 64;
export declare const MAX_OUTPUTS: 512;
export declare const MAX_ASSETS: 256;
export declare const MAX_ARRAY_LEN: 262144;
export declare const MAX_WORKER_BODY_BYTES: 2097152;

export type WasmErrorCode = 0 | -1 | -2 | -3 | -4 | -5 | -6 | -7;

export declare const ERR_CODES: Readonly<Record<WasmErrorCode, string>>;

export type NumericSequence = ArrayLike<number>;

export type WasmSource =
  | WebAssembly.Module
  | ArrayBuffer
  | ArrayBufferView
  | URL
  | string
  | undefined;

export interface RawWasmExports extends WebAssembly.Exports {
  readonly memory: WebAssembly.Memory;
  wasm_abi_version(): number;
  wasm_io_ptr(): number;
  wasm_io_cap(): number;
  wasm_scratch_cap(): number;
  wasm_used_bytes(): number;
  wasm_reset(): void;
  wasm_alloc(bytes: number, align: number): number;
  a1_bisect_cliffs(
    kind: number,
    pParams: number,
    nParams: number,
    lo: number,
    hi: number,
    tol: number,
    coarseProbes: number,
    maxCliffs: number,
    jumpRatio: number,
    kinkRatio: number,
    optimize: number,
    pSum: number,
    pCliffs: number,
    capCliffs: number,
  ): number;
  a1_dispatch_neg_price(
    pPrices: number,
    n: number,
    powerKw: number,
    batteryKwh: number,
    minRunSlots: number,
    feePerKwh: number,
    slotHours: number,
    priceScale: number,
    computeRevPerKwh: number,
    startupCost: number,
    dischargeEff: number,
    maxSocSteps: number,
    pSum: number,
    pSched: number,
  ): number;
  a2_audit_policy_fsm(
    ns: number,
    na: number,
    no: number,
    initIdx: number,
    pTransNext: number,
    pTransOut: number,
    pActFlags: number,
    pOutFlags: number,
    pSpendWeights: number,
    pSum: number,
    pViol: number,
    maxViol: number,
    pWit: number,
    maxWit: number,
    pWitUsed: number,
  ): number;
  a4_eprocess_regime_break(
    pSeries: number,
    n: number,
    alpha: number,
    baselineWindow: number,
    tau: number,
    minGap: number,
    useKnown: number,
    knownMu: number,
    knownSigma: number,
    pSum: number,
    pBrk: number,
    maxBrk: number,
    pSeg: number,
    maxSeg: number,
  ): number;
  a4_evt_contagion_shield(
    pLoss: number,
    m: number,
    nObs: number,
    thresholdQ: number,
    alpha: number,
    contagionBoost: number,
    hedgeBudget: number,
    pSum: number,
    pAssets: number,
    pDep: number,
  ): number;
}

export interface TenderScoringSpec {
  kind?: "tender_scoring";
  p_bench: number;
  unit_cost: number;
  max_score?: number;
  tech_score?: number;
  win_threshold?: number;
  win_steepness?: number;
  alpha_below?: number;
  beta_above?: number;
  dump_floor?: number;
  cap_ceiling?: number;
  below_opt_penalty?: number;
}

export interface PiecewisePolySegment {
  lo: number;
  hi: number;
  coeffs: readonly number[];
}

export interface PiecewisePolySpec {
  kind: "piecewise_poly";
  segments: readonly PiecewisePolySegment[];
}

export interface DemurrageBufferSpec {
  kind: "demurrage_buffer";
  base_dwell: number;
  holding_rate: number;
  free_days: number;
  tier1_cap: number;
  tier1_rate: number;
  tier2_rate: number;
  transit_days: number;
  deadline_days: number;
  sla_penalty: number;
}

export interface FloorBidCurveSpec {
  kind: "floor_bid_curve";
  floor_s: number;
  anchor_s: number;
  span: number;
  gamma: number;
}

export type CliffFnSpec =
  | TenderScoringSpec
  | PiecewisePolySpec
  | DemurrageBufferSpec
  | FloorBidCurveSpec;

export interface BisectCliffsOptions {
  tol?: number;
  coarse_probes?: number;
  max_cliffs?: number;
  jump_ratio?: number;
  kink_ratio?: number;
  optimize?: boolean;
}

export interface DetectedCliff {
  x: number;
  kind: "jump" | "kink";
  left_val: number;
  right_val: number;
  jump: number;
  left_slope: number;
  right_slope: number;
  slope_change: number;
}

export interface BisectOptimum {
  x: number;
  value: number;
}

export interface BisectCliffsResult {
  cliffs: DetectedCliff[];
  optimum: BisectOptimum | null;
  evals: number;
  tolerance: number;
}

export type DispatchMode = "IDLE" | "CHARGE" | "DISCHARGE" | "GRID_COMPUTE" | "BATT_COMPUTE";

export interface DispatchNegPriceOptions {
  power_kw?: number;
  battery_kwh?: number;
  min_run_slots?: number;
  fee_per_kwh?: number;
  slot_hours?: number;
  price_scale?: number;
  compute_rev_per_kwh?: number;
  startup_cost?: number;
  discharge_eff?: number;
  max_soc_steps?: number;
}

export interface DispatchNegPriceResult {
  optimal_profit: number;
  greedy_profit: number;
  dp_advantage_over_greedy: number;
  energy_harvested_kwh: number;
  negative_slots_total: number;
  negative_slots_captured: number;
  states_evaluated: number;
  fixed_point_verified: boolean;
  fixed_point_profit: number;
  fp_f64_abs_diff: number;
  mode_counts: Partial<Record<DispatchMode, number>>;
  schedule: DispatchMode[];
}

export interface MealyFsmInput {
  initial: number;
  alphabet: readonly string[];
  states?: readonly number[];
  transitions: Record<number | string, Record<string, readonly [number, string]>>;
}

export interface PolicyAuditInvariants {
  deadlock_outputs?: readonly string[];
  pending_outputs?: readonly string[];
  resolved_outputs?: readonly string[];
  spend_weights?: Record<string, number>;
  authorized_reset_actions?: readonly string[];
  required_gate_actions?: readonly string[];
  required_gate_outputs?: readonly string[];
  privileged_outputs?: readonly string[];
  deny_outputs?: readonly string[];
  grant_outputs?: readonly string[];
  untrusted_actions?: readonly string[];
}

export type PolicyViolationKind =
  | "SELF_REFERENTIAL_DEADLOCK"
  | "BUDGET_BYPASS_CYCLE"
  | "PRIVILEGE_ESCALATION"
  | "PRIVILEGE_ESCALATION_LOOP"
  | "CONTRADICTORY_GRANT_DENY"
  | "UNKNOWN";

export interface PolicyViolation {
  kind: PolicyViolationKind;
  severity: "CRITICAL" | "HIGH";
  state: number;
  witness: string[];
  prefix?: string[];
  cycle?: string[];
  cycle_spend_delta?: number;
  action?: string;
  output?: string;
  bypass_state?: number;
  denied_output?: string;
  granted_output?: string;
  untrusted_path?: string[];
}

export interface AuditPolicyFsmResult {
  compliant: boolean;
  reachable_states: number;
  paradox_count: number;
  by_kind: Partial<Record<Exclude<PolicyViolationKind, "UNKNOWN">, number>>;
  violations: PolicyViolation[];
}

export interface EprocessOptions {
  alpha?: number;
  baseline_window?: number;
  tau?: number;
  min_gap?: number;
  known_mu?: number | null;
  known_sigma?: number | null;
}

export interface RegimeSegment {
  start: number;
  end: number;
  length: number;
  mean: number;
  std: number;
}

export interface EprocessResult {
  n_obs: number;
  baseline_window: number;
  baseline_mu: number;
  baseline_sigma: number;
  alpha: number;
  ville_type1_bound: number;
  threshold_inv_alpha: number;
  anytime_valid_rejected: boolean;
  first_rejection_idx: number | null;
  max_log_e: number;
  max_e_value: number;
  online_break_indices: number[];
  n_breaks: number;
  breaks_truncated: boolean;
  regime_segments: RegimeSegment[];
}

export interface EvtContagionOptions {
  threshold_q?: number;
  alpha?: number;
  contagion_boost?: number;
  hedge_budget?: number;
}

export interface EvtAssetRisk {
  threshold_u: number;
  exceedances: number;
  gpd_xi: number;
  gpd_beta: number;
  evt_var: number;
  evt_es_cvar: number;
  contagion_inflow_lambda: number;
  contagion_amplified_cvar: number;
}

export interface EvtContagionResult {
  n_assets: number;
  n_obs: number;
  alpha: number;
  threshold_q: number;
  contagion_boost: number;
  hedge_budget: number;
  unhedged_systemic_cvar: number;
  hedged_systemic_cvar: number;
  tail_risk_reduction_pct: number;
  top_contagion_node: string;
  optimal_hedge_coverage: Record<string, number>;
  assets: Record<string, EvtAssetRisk>;
  tail_dependence_matrix: Record<string, Record<string, number>>;
}

export interface CfWorkerHandler {
  fetch(request: Request): Promise<Response>;
}

export declare function decodeBase64Wasm(b64: string): Uint8Array;

export declare class WasmKernelError extends Error {
  readonly code: number;
  readonly errorName: string;
  readonly op: string;
  constructor(code: number, op: string);
}

export declare class IronAtomsWasm {
  readonly instance: WebAssembly.Instance;
  readonly ex: RawWasmExports;
  readonly memory: WebAssembly.Memory;
  readonly ioPtr: number;
  readonly ioCap: number;
  readonly scratchCap: number;

  constructor(instance: WebAssembly.Instance);

  bisectCliffs(
    fnSpec: CliffFnSpec,
    lo: number,
    hi: number,
    opts?: BisectCliffsOptions,
  ): BisectCliffsResult;

  dispatchNegPrice(
    prices: NumericSequence,
    opts?: DispatchNegPriceOptions,
  ): DispatchNegPriceResult;

  auditPolicyFsm(
    mealy: MealyFsmInput,
    invariants?: PolicyAuditInvariants,
  ): AuditPolicyFsmResult;

  eprocessRegimeBreak(
    series: NumericSequence,
    opts?: EprocessOptions,
  ): EprocessResult;

  evtContagionShield(
    lossSeries: Record<string, NumericSequence>,
    opts?: EvtContagionOptions,
  ): EvtContagionResult;
}

export declare function createIronAtoms(source?: WasmSource): Promise<IronAtomsWasm>;

export declare function createCfWorkerHandler(wasmSource?: WasmSource): CfWorkerHandler;
