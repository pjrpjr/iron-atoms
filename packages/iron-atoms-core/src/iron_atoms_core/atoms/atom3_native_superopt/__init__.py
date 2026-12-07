"""Atom 3 (`atom3_native_superopt`): Zero-Copy CPython C-API / Rust Native Superoptimizer."""
from __future__ import annotations

from .atom_kernel import (
    DEFAULT_CLOUD_SNAPSHOT,
    NativeSuperoptAtom,
    compile_c_ctypes,
    compile_cpython_ext,
    compile_rust_cdylib,
    execute,
    race_species_local_or_cloud,
)

__all__ = [
    "DEFAULT_CLOUD_SNAPSHOT",
    "NativeSuperoptAtom",
    "compile_c_ctypes",
    "compile_cpython_ext",
    "compile_rust_cdylib",
    "race_species_local_or_cloud",
    "execute",
]
