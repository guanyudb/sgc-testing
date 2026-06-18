"""
Two more production-relevant features:

  A. Compression — zstd shards round-trip cleanly
  B. Multi-stream weighted blend — Stream(remote=..., proportion=...) for
     mixing CxG + Ranchos + PBMC etc. (the Merck Teddy pattern)
"""

import os
import shutil
import sys
import tempfile

import numpy as np
from streaming import MDSWriter, Stream, StreamingDataset


SEQ_LEN = 128


def gen(i: int, tag: str) -> dict:
    rng = np.random.default_rng(seed=hash((tag, i)) & 0xFFFFFFFF)
    return {
        "sample_id": i,
        "source":    tag,
        "gene_ids":  rng.integers(low=0, high=25000, size=SEQ_LEN, dtype=np.int64),
    }


def write(out_dir: str, n: int, tag: str, compression):
    columns = {"sample_id": "int", "source": "str", "gene_ids": "ndarray:int64"}
    with MDSWriter(out=out_dir, columns=columns, compression=compression, size_limit=1 << 17) as w:
        for i in range(n):
            w.write(gen(i, tag))


def test_compression(tmp: str) -> bool:
    print("\n[A] Compression: zstd shards round-trip")
    out = os.path.join(tmp, "zstd_shards")
    cache = os.path.join(tmp, "zstd_cache")
    N = 200
    write(out, N, "zstd_src", compression="zstd")

    shard_files = [f for f in os.listdir(out) if f.endswith(".mds.zstd") or f.endswith(".mds")]
    print(f"     shards: {shard_files[:3]}{'...' if len(shard_files) > 3 else ''}")

    ds = StreamingDataset(remote=out, local=cache, shuffle=False, batch_size=1)
    seen = []
    for i in range(len(ds)):
        s = ds[i]
        seen.append(int(s["sample_id"]))
        expected = gen(seen[-1], "zstd_src")
        if not np.array_equal(s["gene_ids"], expected["gene_ids"]):
            print(f"     FAIL: gene_ids mismatch at sample_id={seen[-1]}")
            return False
    print(f"     len={len(ds)}, saw {len(set(seen))} unique sample_ids (expected {N})")
    return len(set(seen)) == N


def test_multistream(tmp: str) -> bool:
    print("\n[B] Multi-stream weighted blend: 3 sources, custom proportions")

    # 3 distinct sources, different sizes
    sources = [
        ("cxg",     500, 0.5),
        ("ranchos", 200, 0.3),
        ("pbmc",    100, 0.2),
    ]
    streams = []
    for tag, n, proportion in sources:
        out = os.path.join(tmp, f"src_{tag}")
        write(out, n, tag, compression=None)
        streams.append(Stream(remote=out, local=os.path.join(tmp, f"cache_{tag}"),
                              proportion=proportion))
        print(f"     {tag:8s}: wrote {n} samples, proportion={proportion}")

    # epoch_size = how many samples per epoch; with proportions, dataset draws
    # proportionally from each stream
    ds = StreamingDataset(
        streams=streams,
        shuffle=True, shuffle_seed=99,
        batch_size=4,
        epoch_size=400,
    )
    print(f"     len(ds)={len(ds)}")

    # ds[i] returns by catalog layout (concatenation of streams) — bypasses
    # proportional sampling. We need to iterate to draw proportionally.
    from streaming import StreamingDataLoader
    loader = StreamingDataLoader(ds, batch_size=4, num_workers=0)
    counts = {tag: 0 for tag, _, _ in sources}
    for batch in loader:
        for src in batch["source"]:
            counts[src] += 1
    total = sum(counts.values())
    print(f"     observed counts: {counts}, total={total}")

    # Expect roughly proportional split; tolerate ±15% absolute
    ok = True
    for tag, _, prop in sources:
        expected = total * prop
        delta = abs(counts[tag] - expected)
        tol = 0.15 * total
        marker = "OK" if delta <= tol else "FAIL"
        print(f"     {tag:8s}: expected ~{expected:.0f}, got {counts[tag]}, delta={delta:.0f} [{marker}]")
        if delta > tol:
            ok = False
    return ok


def main():
    print("=" * 60)
    print("Streaming advanced features (compression + multi-stream)")
    print("=" * 60)
    tmp = tempfile.mkdtemp(prefix="mds_adv_")
    try:
        a = test_compression(tmp)
        b = test_multistream(tmp)
        print("\n" + "=" * 60)
        print(f"Compression:    {'PASS' if a else 'FAIL'}")
        print(f"Multi-stream:   {'PASS' if b else 'FAIL'}")
        print("=" * 60)
        sys.exit(0 if (a and b) else 1)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
