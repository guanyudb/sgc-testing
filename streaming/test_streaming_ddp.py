"""
DDP rank-partitioning test for mosaicml-streaming.

Each rank should see a non-overlapping slice of the dataset; the union
across ranks should cover the full epoch exactly. This is the property
that breaks at scale if partition_algo / num_canonical_nodes is mis-set.

Launched via torchrun:
  torchrun --nnodes=1 --nproc_per_node=2 test_streaming_ddp.py
"""

import os
import shutil
import sys
import tempfile

import numpy as np
import torch
import torch.distributed as dist
from streaming import MDSWriter, StreamingDataset, StreamingDataLoader


N_SAMPLES  = 640
SEQ_LEN    = 256
BATCH_SIZE = 16


def gen(i: int) -> dict:
    rng = np.random.default_rng(seed=i)
    return {
        "sample_id": i,
        "gene_ids":  rng.integers(low=0, high=25000, size=SEQ_LEN, dtype=np.int64),
    }


def write_shards_rank0(out_dir: str) -> None:
    columns = {"sample_id": "int", "gene_ids": "ndarray:int64"}
    with MDSWriter(out=out_dir, columns=columns, compression=None, size_limit=1 << 19) as w:
        for i in range(N_SAMPLES):
            w.write(gen(i))


def main():
    rank       = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    print(f"[rank {rank}/{world_size}] starting (local_rank={local_rank})")

    dist.init_process_group(backend="gloo")  # gloo works without CUDA needed

    # /tmp is node-local on multi-node SGC, but MDSWriter with the same input
    # + seed is reproducible — each rank can write its own byte-identical copy.
    # streaming's partition logic depends on (deterministic) catalog metadata,
    # not on shared storage, so independent local copies work.
    tmp = "/tmp/mds_ddp_test"
    remote = os.path.join(tmp, "shards")
    cache  = os.path.join(tmp, f"cache_rank_{rank}")

    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(remote, exist_ok=True)
    write_shards_rank0(remote)
    print(f"[rank {rank}] wrote {N_SAMPLES} samples to local {remote}")
    dist.barrier()

    ds = StreamingDataset(
        remote=remote, local=cache,
        shuffle=True, shuffle_seed=42,
        batch_size=BATCH_SIZE,
        num_canonical_nodes=1,   # NCN=1 → physical nodes can scale freely
    )
    loader = StreamingDataLoader(ds, batch_size=BATCH_SIZE, num_workers=0, drop_last=False)

    my_ids = []
    for batch in loader:
        my_ids.extend(int(x) for x in batch["sample_id"].tolist())
    print(f"[rank {rank}] saw {len(my_ids)} samples; first 5: {my_ids[:5]}")

    # Gather to rank 0
    gathered = [None] * world_size
    dist.all_gather_object(gathered, my_ids)

    if rank == 0:
        all_ids = [s for sub in gathered for s in sub]
        unique = set(all_ids)
        per_rank_counts = [len(sub) for sub in gathered]
        overlaps = 0
        for i in range(world_size):
            for j in range(i + 1, world_size):
                overlaps += len(set(gathered[i]) & set(gathered[j]))

        print(f"\n--- Verification (rank 0) ---")
        print(f"  per-rank counts: {per_rank_counts}")
        print(f"  total samples:   {len(all_ids)}")
        print(f"  unique samples:  {len(unique)} (expected {N_SAMPLES})")
        print(f"  cross-rank overlap: {overlaps}")

        ok = (
            len(unique) == N_SAMPLES
            and overlaps == 0
            and all(c > 0 for c in per_rank_counts)
        )
        if ok:
            print("\nALL CHECKS PASSED — DDP partitioning is correct")
            exit_code = 0
        else:
            print("\nFAIL: partition violated coverage / disjoint invariants")
            exit_code = 1
    else:
        exit_code = 0  # only rank 0 owns success/failure

    dist.barrier()
    shutil.rmtree(tmp, ignore_errors=True)
    dist.destroy_process_group()
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
