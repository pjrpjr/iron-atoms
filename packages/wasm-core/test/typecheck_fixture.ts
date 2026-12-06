import {
  ABI_EXPECTED,
  ERR_CODES,
  IronAtomsWasm,
  WasmKernelError,
  createCfWorkerHandler,
  createIronAtoms,
  decodeBase64Wasm,
  type AuditPolicyFsmResult,
  type BisectCliffsResult,
  type CfWorkerHandler,
  type DispatchNegPriceResult,
  type EprocessResult,
  type EvtContagionResult,
} from "../dist/iron_atoms_wasm.mjs";
import cfWorker, { createCfWorkerHandler as cfFactory } from "../dist/cf_worker.js";

async function checkTypes(): Promise<void> {
  const abi: 0x00010000 = ABI_EXPECTED;
  const errName: string = ERR_CODES[-1];
  const bytes: Uint8Array = decodeBase64Wasm("AAAA");
  const atoms: IronAtomsWasm = await createIronAtoms(bytes);

  const dp: DispatchNegPriceResult = atoms.dispatchNegPrice([-100, 50], {
    power_kw: 100,
    battery_kwh: 25,
    min_run_slots: 2,
  });
  const bis: BisectCliffsResult = atoms.bisectCliffs(
    { kind: "tender_scoring", p_bench: 100, unit_cost: 70 },
    70,
    130,
  );
  const fsm: AuditPolicyFsmResult = atoms.auditPolicyFsm({
    initial: 0,
    alphabet: ["req"],
    transitions: { 0: { req: [0, "OK"] } },
  });
  const ep: EprocessResult = atoms.eprocessRegimeBreak([1, 1, 1, 2, 2, 2], { alpha: 0.01 });
  const evt: EvtContagionResult = atoms.evtContagionShield({
    A: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
  });

  const handler1: CfWorkerHandler = createCfWorkerHandler();
  const handler2: CfWorkerHandler = cfFactory();
  const handler3: CfWorkerHandler = cfWorker;
  const err = new WasmKernelError(-1, "test");
  void [abi, errName, dp, bis, fsm, ep, evt, handler1, handler2, handler3, err];
}

void checkTypes;
