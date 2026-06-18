"""
Verify mosaicml-streaming 0.14.0 resolves the 0.13.0 dependency conflicts.

0.13.0 hard-pinned:
  torch        >=1.10,<3       (loose, but in practice broke with torch 2.10 surfaces)
  transformers >=4.21.3,<5     (HARD blocker for transformers 5+)
  numpy        >=1.21.5,<2.2.0 (HARD blocker for numpy 2.2+)
  paramiko     >=2.11.0,<5     (transitive conflict for security envs)

This script asserts that with 0.14.0 installed:
  - streaming itself imports and reports version 0.14.0
  - StreamingDataset is importable (the core API our customers use)
  - The four packages above are at versions that 0.13.0 would have rejected
  - GPU + basic CUDA sanity still works
"""

import importlib
import sys


def get_version(pkg):
    try:
        mod = importlib.import_module(pkg)
        return getattr(mod, "__version__", "installed")
    except ImportError:
        return None


def assert_min(name, actual, minimum):
    """Soft assert — print pass/fail rather than raising, so we see all checks."""
    if actual is None:
        print(f"  [FAIL] {name:14s} NOT INSTALLED")
        return False
    # crude version compare (works for X.Y[.Z][+suffix])
    actual_tuple = tuple(int(p) for p in actual.split("+")[0].split(".")[:3] if p.isdigit())
    minimum_tuple = tuple(int(p) for p in minimum.split(".")[:3] if p.isdigit())
    ok = actual_tuple >= minimum_tuple
    tag = "PASS" if ok else "FAIL"
    print(f"  [{tag}] {name:14s} {actual:20s} (need >= {minimum})")
    return ok


def main():
    print("=" * 60)
    print("mosaicml-streaming 0.14.0 — compatibility audit")
    print("=" * 60)
    print(f"\nPython: {sys.version}\n")

    # --- streaming itself ---
    print("--- streaming ---")
    streaming_ver = get_version("streaming")
    assert streaming_ver is not None, "streaming not installed"
    print(f"  mosaicml-streaming   {streaming_ver}")
    assert streaming_ver.startswith("0.14"), f"expected 0.14.x (dev0 OK), got {streaming_ver}"
    from streaming import StreamingDataset, StreamingDataLoader  # noqa: F401
    print("  StreamingDataset / StreamingDataLoader imports OK")

    # --- the four dimensions 0.13.0 blocked ---
    print("\n--- dimensions that 0.13.0 pinned away ---")
    results = []
    results.append(assert_min("torch",        get_version("torch"),        "2.8"))
    results.append(assert_min("transformers", get_version("transformers"), "5.0"))
    results.append(assert_min("numpy",        get_version("numpy"),        "2.2"))
    results.append(assert_min("paramiko",     get_version("paramiko"),     "5.0"))

    # --- the eager import that broke under transformers 5 in 0.13.0 ---
    print("\n--- eager dataloader import (the actual 0.13.0 breakage) ---")
    try:
        from streaming.base import dataloader  # noqa: F401
        print("  [PASS] streaming.base.dataloader imports under transformers 5")
    except ImportError as e:
        print(f"  [FAIL] {e}")
        results.append(False)

    # --- GPU sanity ---
    print("\n--- GPU sanity ---")
    import torch
    print(f"  CUDA available:   {torch.cuda.is_available()}")
    print(f"  CUDA version:     {torch.version.cuda}")
    print(f"  Device count:     {torch.cuda.device_count()}")
    if torch.cuda.is_available():
        print(f"  Device name:      {torch.cuda.get_device_name(0)}")
        c = (torch.randn(1000, 1000, device="cuda") @ torch.randn(1000, 1000, device="cuda")).sum().item()
        print(f"  Matmul sum:       {c:.2f}")

    print("\n" + "=" * 60)
    n_pass = sum(results)
    print(f"Result: {n_pass} / {len(results)} compatibility checks passed")
    print("=" * 60)
    sys.exit(0 if n_pass == len(results) else 1)


if __name__ == "__main__":
    main()
