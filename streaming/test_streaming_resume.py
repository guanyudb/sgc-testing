"""
Mid-epoch checkpoint/resume test for mosaicml-streaming.

Why this matters: streaming's signature feature is exact resume mid-epoch
via StreamingDataLoader.state_dict() / load_state_dict(). For a long
pretrain that crashes at step 80,000 of 100,000, you do NOT want to redo
or skip samples. This test asserts:

  1. Iterate K batches, save state
  2. Create a brand-new loader (simulating a fresh job), load state
  3. Finish the epoch from the new loader
  4. Union of (pre-resume, post-resume) sample_ids == full epoch exactly,
     no duplicates, no skips
"""

import os
import shutil
import sys
import tempfile

import numpy as np
from streaming import MDSWriter, StreamingDataset, StreamingDataLoader


N_SAMPLES   = 320
SEQ_LEN     = 256
BATCH_SIZE  = 16
RESUME_AT_BATCH = 8       # halfway through


def gen(i: int) -> dict:
    rng = np.random.default_rng(seed=i)
    return {
        "sample_id": i,
        "gene_ids":  rng.integers(low=0, high=25000, size=SEQ_LEN, dtype=np.int64),
    }


def write_shards(out_dir: str) -> None:
    columns = {"sample_id": "int", "gene_ids": "ndarray:int64"}
    with MDSWriter(out=out_dir, columns=columns, compression=None, size_limit=1 << 18) as w:
        for i in range(N_SAMPLES):
            w.write(gen(i))


def main():
    print("=" * 60)
    print("Mid-epoch checkpoint/resume test")
    print("=" * 60)
    tmp = tempfile.mkdtemp(prefix="mds_resume_")
    remote = os.path.join(tmp, "shards")
    cache_pre  = os.path.join(tmp, "cache_pre")
    cache_post = os.path.join(tmp, "cache_post")

    try:
        write_shards(remote)
        print(f"[1] Wrote {N_SAMPLES} samples to {remote}")

        # --- pre-resume run: iterate RESUME_AT_BATCH batches, save state
        ds_pre = StreamingDataset(remote=remote, local=cache_pre, shuffle=True,
                                  shuffle_seed=7, batch_size=BATCH_SIZE)
        loader_pre = StreamingDataLoader(ds_pre, batch_size=BATCH_SIZE,
                                         num_workers=2, drop_last=False)
        pre_ids = []
        state = None
        for i, batch in enumerate(loader_pre):
            pre_ids.extend(int(x) for x in batch["sample_id"].tolist())
            if i + 1 == RESUME_AT_BATCH:
                state = loader_pre.state_dict()
                print(f"[2] Iterated {i+1} batches ({len(pre_ids)} samples) → saved state")
                break
        assert state is not None, "failed to capture state_dict mid-epoch"

        # --- simulate job restart: NEW dataset / loader, load state
        ds_post = StreamingDataset(remote=remote, local=cache_post, shuffle=True,
                                   shuffle_seed=7, batch_size=BATCH_SIZE)
        loader_post = StreamingDataLoader(ds_post, batch_size=BATCH_SIZE,
                                          num_workers=2, drop_last=False)
        loader_post.load_state_dict(state)
        print(f"[3] Loaded state into fresh loader")

        post_ids = []
        for batch in loader_post:
            post_ids.extend(int(x) for x in batch["sample_id"].tolist())
        print(f"[4] Post-resume yielded {len(post_ids)} samples")

        all_ids = pre_ids + post_ids
        unique = set(all_ids)

        print(f"\n--- Verification ---")
        print(f"  pre-resume:  {len(pre_ids)} samples")
        print(f"  post-resume: {len(post_ids)} samples")
        print(f"  total:       {len(all_ids)} samples")
        print(f"  unique:      {len(unique)} samples (expected {N_SAMPLES})")
        print(f"  duplicates:  {len(all_ids) - len(unique)}")

        assert len(all_ids)   == N_SAMPLES, f"epoch size: {len(all_ids)} vs {N_SAMPLES}"
        assert len(unique)    == N_SAMPLES, f"saw only {len(unique)} unique"
        assert set(range(N_SAMPLES)) == unique, "some samples missing from epoch"

        print(f"\nALL CHECKS PASSED — resume yields exact one-pass coverage")
        sys.exit(0)
    except AssertionError as e:
        print(f"\nFAIL: {e}")
        sys.exit(1)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
