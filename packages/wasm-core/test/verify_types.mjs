import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import * as wasmMod from "../dist/iron_atoms_wasm.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const pkgRoot = path.resolve(__dirname, "..");
const pkgJson = JSON.parse(fs.readFileSync(path.join(pkgRoot, "package.json"), "utf8"));
const dmtsPath = path.join(pkgRoot, "dist/iron_atoms_wasm.d.mts");
const dtsPath = path.join(pkgRoot, "dist/iron_atoms_wasm.d.ts");
const cfDtsPath = path.join(pkgRoot, "dist/cf_worker.d.ts");
const fixturePath = path.join(pkgRoot, "test/typecheck_fixture.ts");

const dmtsText = fs.readFileSync(dmtsPath, "utf8");
const dtsText = fs.readFileSync(dtsPath, "utf8");
const cfDtsText = fs.readFileSync(cfDtsPath, "utf8");

// 1. Check package.json points to existing files for main, types, exports, and files
assert.equal(pkgJson.name, "@iron-atoms/wasm-core");
assert.equal(pkgJson.type, "module");
assert.deepEqual(pkgJson.dependencies, {});
assert.equal(pkgJson.types, "./dist/iron_atoms_wasm.d.mts");
assert.equal(dmtsText, dtsText, "iron_atoms_wasm.d.mts and iron_atoms_wasm.d.ts must stay byte-identical");
assert.ok(fs.existsSync(path.join(pkgRoot, pkgJson.main)), `Missing main: ${pkgJson.main}`);
assert.ok(fs.existsSync(path.join(pkgRoot, pkgJson.types)), `Missing types: ${pkgJson.types}`);

for (const [subpath, target] of Object.entries(pkgJson.exports)) {
  if (typeof target === "string") {
    assert.ok(fs.existsSync(path.join(pkgRoot, target)), `Missing export ${subpath} -> ${target}`);
  } else {
    for (const [cond, fileRel] of Object.entries(target)) {
      assert.ok(fs.existsSync(path.join(pkgRoot, fileRel)), `Missing export ${subpath}.${cond} -> ${fileRel}`);
    }
  }
}

for (const f of pkgJson.files) {
  assert.ok(fs.existsSync(path.join(pkgRoot, f)), `Missing files entry: ${f}`);
}

// 2. Verify EVERY runtime export from iron_atoms_wasm.mjs has a matching declaration in .d.mts
const runtimeExports = Object.keys(wasmMod).sort();
const missingExports = [];
for (const sym of runtimeExports) {
  const rx = new RegExp(`export\\s+declare\\s+(?:const|function|class)\\s+${sym}\\b`);
  if (!rx.test(dmtsText)) {
    missingExports.push(sym);
  }
}
assert.deepEqual(missingExports, [], `Runtime exports missing from .d.mts: ${missingExports.join(", ")}`);

// 3. Verify EVERY public method on IronAtomsWasm prototype is declared in .d.mts
const protoMethods = Object.getOwnPropertyNames(wasmMod.IronAtomsWasm.prototype)
  .filter((m) => m !== "constructor" && !m.startsWith("_"))
  .sort();
const missingMethods = [];
for (const method of protoMethods) {
  const rx = new RegExp(`\\b${method}\\s*\\(`);
  if (!rx.test(dmtsText)) {
    missingMethods.push(method);
  }
}
assert.deepEqual(missingMethods, [], `IronAtomsWasm methods missing from .d.mts: ${missingMethods.join(", ")}`);

// 4. Verify cf_worker.d.ts imports exact ./iron_atoms_wasm.mjs extension & declares exports
assert.match(cfDtsText, /from\s+"\.\/iron_atoms_wasm\.mjs"/);
assert.match(cfDtsText, /export\s+declare\s+function\s+createCfWorkerHandler\b/);
assert.match(cfDtsText, /export\s+default\s+worker\b/);

// 5. Verify balanced braces in all declaration files
for (const [name, txt] of [["iron_atoms_wasm.d.mts", dmtsText], ["iron_atoms_wasm.d.ts", dtsText], ["cf_worker.d.ts", cfDtsText]]) {
  let depth = 0;
  for (const ch of txt) {
    if (ch === "{") depth += 1;
    else if (ch === "}") depth -= 1;
    assert.ok(depth >= 0, `Unbalanced '}' in ${name}`);
  }
  assert.equal(depth, 0, `Unclosed '{' in ${name}`);
}

// 6. Run real TypeScript compiler (`tsc --noEmit`) under BOTH nodenext & bundler if tsc is available
let tscChecked = false;
let tscVersion = null;
const tscProbe = spawnSync("tsc", ["--version"], { encoding: "utf8" });
if (tscProbe.status === 0) {
  tscVersion = tscProbe.stdout.trim();
  for (const mode of ["nodenext", "bundler"]) {
    const args = [
      "--noEmit",
      "--strict",
      "--target", "es2022",
      "--module", mode === "nodenext" ? "nodenext" : "esnext",
      "--moduleResolution", mode,
      "--lib", "es2022,dom",
      "--skipLibCheck",
      fixturePath,
    ];
    const res = spawnSync("tsc", args, { cwd: pkgRoot, encoding: "utf8" });
    assert.equal(res.status, 0, `tsc (${mode}) failed:\n${res.stdout}\n${res.stderr}`);
  }
  tscChecked = true;
}

process.stdout.write(JSON.stringify({
  ok: true,
  package_name: pkgJson.name,
  version: pkgJson.version,
  runtime_exports_verified: runtimeExports.length,
  class_methods_verified: protoMethods.length,
  dmts_bytes: Buffer.byteLength(dmtsText, "utf8"),
  dts_bytes: Buffer.byteLength(dtsText, "utf8"),
  cf_dts_bytes: Buffer.byteLength(cfDtsText, "utf8"),
  tsc_checked: tscChecked,
  tsc_version: tscVersion,
}, null, 2) + "\n");
