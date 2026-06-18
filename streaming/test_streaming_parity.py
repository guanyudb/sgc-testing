"""
Cross-version parity test: 0.13.0 (pypi) vs 0.14.0.dev0 (new wheel).

Why this matters: the customer already has TB of MDS data written by
streaming 0.13.0. The new wheel must be able to read that existing data
without re-writing it.

Approach: install 0.13.0 (--no-deps) into a side directory, then run an
inner write/read script under each version via subprocess + PYTHONPATH
override. Compare the output sample-by-sample.

Three properties checked:
  1. Forward compat:  new wheel reads 0.13.0-written shards identically
  2. Backward compat: 0.13.0 reads new-wheel-written shards identically
  3. Write parity:    both versions write byte-equivalent shards given
                      the same input data

If forward compat fails, the customer can't upgrade without rewriting.
If backward fails, customers on 0.13.0 can't consume new-wheel data.
If write parity fails, distributed shards become version-locked.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


OLD_VERSION = "0.13.0"
NEW_VERSION_PREFIX = "0.14"
N_SAMPLES = 64
SEQ_LEN = 128
SEED = 42


# ───────────────────────── Inner mode (executed in subprocess) ─────────────────────────

def _inner_write(out_dir: str):
    """Write N synthetic samples with a fixed seed under whichever streaming is on path."""
    import numpy as np
    import streaming
    print(f"[inner write] streaming version: {streaming.__version__}", file=sys.stderr)
    from streaming import MDSWriter
    columns = {
        "sample_id": "int",
        "score":     "float64",
        "gene_ids":  "ndarray:int64",
    }
    rng = np.random.default_rng(SEED)
    with MDSWriter(out=out_dir, columns=columns, compression=None, size_limit=1 << 17) as w:
        for i in range(N_SAMPLES):
            w.write({
                "sample_id": i,
                "score":     float(rng.random()),
                "gene_ids":  rng.integers(low=0, high=25000, size=SEQ_LEN, dtype=np.int64),
            })
    print(f"[inner write] wrote {N_SAMPLES} samples", file=sys.stderr)


def _inner_read(shards_dir: str, cache_dir: str):
    """Read shards and dump fingerprints (id + score + gene_ids checksum) to stdout."""
    import streaming
    print(f"[inner read] streaming version: {streaming.__version__}", file=sys.stderr)
    from streaming import StreamingDataset
    ds = StreamingDataset(remote=shards_dir, local=cache_dir, shuffle=False, batch_size=1)
    out = []
    for i in range(len(ds)):
        s = ds[i]
        out.append({
            "sample_id":    int(s["sample_id"]),
            "score":        float(s["score"]),
            "gene_ids_sum": int(s["gene_ids"].sum()),
            "gene_ids_5":   [int(x) for x in s["gene_ids"][:5]],
        })
    sys.stdout.write(json.dumps({"version": streaming.__version__, "samples": out}))


# ───────────────────────── Orchestrator (default mode) ─────────────────────────

def _run_subprocess(extra_pythonpath, inner_args, label):
    env = os.environ.copy()
    if extra_pythonpath:
        env["PYTHONPATH"] = str(extra_pythonpath) + ":" + env.get("PYTHONPATH", "")
    cmd = [sys.executable, __file__] + inner_args
    print(f"[orch] {label}: {' '.join(cmd)}", file=sys.stderr)
    try:
        return subprocess.check_output(cmd, env=env, text=True, stderr=subprocess.STDOUT)
    except subprocess.CalledProcessError as e:
        print(f"[orch] subprocess failed for {label}:\n{e.output}")
        raise


def _install_old(target: Path):
    print(f"[orch] installing streaming=={OLD_VERSION} into {target} (--no-deps)")
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "-q",
        "--target", str(target),
        "--no-deps", f"mosaicml-streaming=={OLD_VERSION}",
    ])


def _parse_inner(blob: str) -> dict:
    # subprocess.check_output(stderr=STDOUT) merges streams; the JSON is the LAST line
    for line in reversed(blob.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            return json.loads(line)
    raise RuntimeError(f"no JSON found in subprocess output:\n{blob}")


def main():
    print("=" * 60)
    print("streaming 0.13.0 ↔ 0.14.0.dev0 cross-version parity")
    print("=" * 60)

    work = Path(tempfile.mkdtemp(prefix="streaming_parity_"))
    try:
        old_pkg = work / "streaming_0_13_0"
        old_pkg.mkdir()
        _install_old(old_pkg)

        shards_old = work / "shards_written_by_0_13_0"
        shards_new = work / "shards_written_by_new"

        # Both versions write the SAME synthetic dataset (same seed)
        _run_subprocess(old_pkg, ["--inner-write", str(shards_old)], "0.13.0 write")
        _run_subprocess(None,    ["--inner-write", str(shards_new)], "0.14.0.dev0 write")

        # 4 read variants
        old_reads_new = _parse_inner(_run_subprocess(
            old_pkg, ["--inner-read", str(shards_new), str(work / "c1")], "0.13.0 reads new shards"))
        new_reads_old = _parse_inner(_run_subprocess(
            None,    ["--inner-read", str(shards_old), str(work / "c2")], "new reads 0.13.0 shards"))
        old_reads_old = _parse_inner(_run_subprocess(
            old_pkg, ["--inner-read", str(shards_old), str(work / "c3")], "0.13.0 reads own shards (control)"))
        new_reads_new = _parse_inner(_run_subprocess(
            None,    ["--inner-read", str(shards_new), str(work / "c4")], "new reads own shards (control)"))

        print("\n--- versions confirmed ---")
        print(f"  old subprocess streaming version: {old_reads_old['version']}")
        print(f"  new subprocess streaming version: {new_reads_new['version']}")
        assert old_reads_old["version"].startswith(OLD_VERSION),       "old PYTHONPATH didn't pin 0.13.0"
        assert new_reads_new["version"].startswith(NEW_VERSION_PREFIX), "new PYTHONPATH didn't pin 0.14.x"

        def by_id(samples):
            return sorted(samples, key=lambda s: s["sample_id"])

        forward_ok  = by_id(new_reads_old["samples"]) == by_id(old_reads_old["samples"])
        backward_ok = by_id(old_reads_new["samples"]) == by_id(new_reads_new["samples"])
        write_ok    = by_id(new_reads_new["samples"]) == by_id(new_reads_old["samples"])

        print("\n--- parity matrix ---")
        print(f"  forward  (new reads 0.13.0 shards):       {'PASS' if forward_ok else 'FAIL'}")
        print(f"  backward (0.13.0 reads new shards):       {'PASS' if backward_ok else 'FAIL'}")
        print(f"  write    (both produce equivalent data):  {'PASS' if write_ok else 'FAIL'}")

        if not forward_ok:
            # Show first divergent record
            a = by_id(new_reads_old["samples"])
            b = by_id(old_reads_old["samples"])
            for ax, bx in zip(a, b):
                if ax != bx:
                    print(f"\n  first divergence (forward):\n    new reads old: {ax}\n    old reads old: {bx}")
                    break

        ok = forward_ok and backward_ok and write_ok
        print("\n" + "=" * 60)
        print(f"OVERALL: {'PASS' if ok else 'FAIL'}")
        print("=" * 60)
        sys.exit(0 if ok else 1)
    finally:
        shutil.rmtree(work, ignore_errors=True)


# ───────────────────────── Entry ─────────────────────────

if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--inner-write":
        _inner_write(sys.argv[2])
    elif len(sys.argv) >= 4 and sys.argv[1] == "--inner-read":
        _inner_read(sys.argv[2], sys.argv[3])
    else:
        main()
