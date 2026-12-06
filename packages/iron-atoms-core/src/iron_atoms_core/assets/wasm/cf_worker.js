/**
 * Iron Atoms Zero-Backend Cloudflare Worker
 * Deploy with: `wrangler deploy` (`iron_atoms_core.wasm` + `iron_atoms_wasm.mjs` + `cf_worker.js`)
 * Zero external dependencies, $0 backend cost.
 */

import wasmModule from "./iron_atoms_core.wasm";
import { createCfWorkerHandler } from "./iron_atoms_wasm.mjs";

export { createCfWorkerHandler };
export default createCfWorkerHandler(wasmModule);
