import type { CfWorkerHandler, WasmSource } from "./iron_atoms_wasm.mjs";

export declare function createCfWorkerHandler(wasmSource?: WasmSource): CfWorkerHandler;

declare const worker: CfWorkerHandler;
export default worker;
