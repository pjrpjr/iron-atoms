# Security Policy

## Security Guarantees

This repository is engineered as a **zero-dependency, zero-secret open-source distribution**:

1. **Zero Embedded Credentials**: No API keys, OAuth tokens, private keys, wallet keys, internal host paths, or environment-specific endpoints are stored in source files, tests, or packaged distributions.
2. **Pure-AST Static Gate**: Every Python module in the release tree is scanned by the bundled Atom-2 Pure-AST semantic auditor (`scan_python_tree`), enforcing zero findings across:
   - `UNSAFE_TARFILE_EXTRACTALL`
   - `UNSAFE_SHELL_OR_EVAL`
   - `UNCLOSED_SQLITE_WITH_CONN`
   - `SILENT_BROAD_EXCEPT_PASS`
   - `HARDCODED_SECRET_LITERAL`
3. **Zero-Trust WASM Memory Safety**: The `<64 KB` Rust `no_std` WebAssembly binary (`iron_atoms_core.wasm`) declares `0` host imports, validates all pointers/bounds/aliasing/NaN-Inf inputs at the ABI boundary, and never accesses the filesystem or network.
4. **Strict Scheme & Secret Redaction in HTTP Client**: `IronAtomsClient` accepts only `http://` and `https://` schemes, rejects `NaN`/`Infinity` JSON payloads, enforces `Idempotency-Key` headers, and redacts bearer/API tokens from error diagnostics.

## Reporting a Vulnerability

Please report suspected security vulnerabilities privately to the repository maintainers via GitHub Security Advisories rather than opening a public issue. Include a minimal reproducible proof-of-concept and affected package version (`iron-atoms-core` or `@iron-atoms/wasm-core`).
