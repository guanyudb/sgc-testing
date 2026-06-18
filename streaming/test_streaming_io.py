"""
End-to-end functional test for mosaicml-streaming 0.14.0.dev0.

Mirrors the same write -> read -> iterate cycle used in Geneformer + the
existing SGC_geneformer/ pipeline. Synthetic data only — no external
dependencies — so this can run on any SGC node.

What we verify:
  1. MDSWriter writes shards to a local directory (basic + complex types)
  2. StreamingDataset reads the shards back, count matches
  3. Sample-level fidelity: every field round-trips byte-identical
  4. StreamingDataLoader (the multi-worker subclass) yields full epoch
     under DDP-shaped settings (num_workers, batch_size, drop_last)
  5. Reshuffle determinism across two passes with the same seed
"""

import os
import shutil
import sys
import tempfile

import numpy as np
import torch


N_SAMPLES = 256
SEQ_LEN = 1024  # matches the geneformer/teddy max_seq_len shape


def generate_sample(i: int) -> dict:
    """One synthetic sample. Mirrors the shape Geneformer feeds streaming:
    a fixed-length int64 sequence + a few scalar metadata fields."""
    rng = np.random.default_rng(seed=i)
    return {
        "sample_id":  i,
        "label":      i % 7,
        "score":      float(rng.random()),
        "gene_ids":   rng.integers(low=0, high=25000, size=SEQ_LEN, dtype=np.int64),
        "metadata":   f"sample_{i:04d}_xyz",
    }


def write_dataset(out_dir: str) -> None:
    from streaming import MDSWriter
    columns = {
        "sample_id": "int",
        "label":     "int",
        "score":     "float64",
        "gene_ids":  "ndarray:int64",
        "metadata":  "str",
    }
    print(f"[1/5] Writing {N_SAMPLES} synthetic samples → {out_dir}")
    with MDSWriter(out=out_dir, columns=columns, compression=None, size_limit=1 << 20) as out:
        for i in range(N_SAMPLES):
            out.write(generate_sample(i))
    files = sorted(os.listdir(out_dir))
    shards = [f for f in files if f.endswith(".mds")]
    print(f"      Shards written: {len(shards)} ({files[:5]}{'...' if len(files) > 5 else ''})")
    assert any(f == "index.json" for f in files), "MDS index.json missing"
    assert len(shards) >= 1, "expected at least one .mds shard"


def read_and_verify_count(remote_dir: str, local_dir: str) -> None:
    from streaming import StreamingDataset
    print("[2/5] Reading dataset with StreamingDataset")
    ds = StreamingDataset(remote=remote_dir, local=local_dir, shuffle=False, batch_size=1)
    length = len(ds)
    print(f"      len(ds)={length}  (expected {N_SAMPLES})")
    assert length == N_SAMPLES, f"length mismatch: {length} vs {N_SAMPLES}"


def read_and_verify_content(remote_dir: str, local_dir: str) -> None:
    from streaming import StreamingDataset
    print("[3/5] Verifying sample-level fidelity (write/read round-trip)")
    ds = StreamingDataset(remote=remote_dir, local=local_dir, shuffle=False, batch_size=1)
    failures = 0
    for i in range(N_SAMPLES):
        expected = generate_sample(i)
        got = ds[i]
        if got["sample_id"] != expected["sample_id"]: failures += 1
        if got["label"]     != expected["label"]:     failures += 1
        if abs(got["score"] - expected["score"]) > 1e-9: failures += 1
        if got["metadata"]  != expected["metadata"]:  failures += 1
        if not np.array_equal(got["gene_ids"], expected["gene_ids"]):
            failures += 1
    print(f"      Mismatches: {failures}")
    assert failures == 0, f"{failures} field mismatches across {N_SAMPLES} samples"


def loader_epoch(remote_dir: str, local_dir: str) -> None:
    from streaming import StreamingDataset, StreamingDataLoader
    print("[4/5] StreamingDataLoader: batch=32, num_workers=2, drop_last=True")
    ds = StreamingDataset(remote=remote_dir, local=local_dir, shuffle=True, shuffle_seed=42, batch_size=32)
    loader = StreamingDataLoader(ds, batch_size=32, num_workers=2, drop_last=True)
    n_batches, n_samples = 0, 0
    last_batch_shape = None
    for batch in loader:
        n_batches += 1
        n_samples += batch["sample_id"].shape[0]
        last_batch_shape = tuple(batch["gene_ids"].shape)
    print(f"      Iterated {n_batches} batches, {n_samples} samples, "
          f"last gene_ids batch shape: {last_batch_shape}")
    expected = (N_SAMPLES // 32) * 32  # drop_last=True
    assert n_samples == expected, f"sample count mismatch: {n_samples} vs {expected}"
    assert last_batch_shape == (32, SEQ_LEN), f"shape mismatch: {last_batch_shape}"


def deterministic_shuffle(remote_dir: str, local_dir_a: str, local_dir_b: str) -> None:
    from streaming import StreamingDataset, StreamingDataLoader
    print("[5/5] Deterministic shuffle: same seed yields same iteration order")

    def collect_ids(local: str) -> list[int]:
        # Note: ds[i] returns the sample at index i (deterministic position).
        # Shuffle only applies when iterating via __iter__ / DataLoader.
        ds = StreamingDataset(remote=remote_dir, local=local,
                              shuffle=True, shuffle_seed=12345, batch_size=1)
        loader = StreamingDataLoader(ds, batch_size=1, num_workers=0)
        return [int(b["sample_id"][0]) for b in loader]

    ids_a = collect_ids(local_dir_a)
    ids_b = collect_ids(local_dir_b)
    print(f"      ids_a[:8]={ids_a[:8]}")
    print(f"      ids_b[:8]={ids_b[:8]}")
    assert ids_a == ids_b, "shuffle is not deterministic across runs with same seed"
    # also confirm it's actually shuffled vs sorted
    assert ids_a != list(range(N_SAMPLES)), "shuffle appears to be a no-op"


def main():
    print("=" * 60)
    print("mosaicml-streaming functional smoke test")
    print("=" * 60)

    import streaming
    print(f"\nstreaming version: {streaming.__version__}")
    print(f"torch version:     {torch.__version__}")
    print(f"numpy version:     {np.__version__}\n")

    tmp = tempfile.mkdtemp(prefix="mds_test_")
    out = os.path.join(tmp, "shards")
    cache_a = os.path.join(tmp, "cache_a")
    cache_b = os.path.join(tmp, "cache_b")
    cache_c = os.path.join(tmp, "cache_c")
    cache_d = os.path.join(tmp, "cache_d")

    try:
        write_dataset(out)
        read_and_verify_count(out, cache_a)
        read_and_verify_content(out, cache_b)
        loader_epoch(out, cache_c)
        deterministic_shuffle(out, cache_d, os.path.join(tmp, "cache_e"))
        print("\n" + "=" * 60)
        print("ALL CHECKS PASSED — streaming 0.14.0.dev0 functions equivalently")
        print("=" * 60)
        sys.exit(0)
    except AssertionError as e:
        print(f"\nFAIL: {e}")
        sys.exit(1)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
