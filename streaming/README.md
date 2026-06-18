# SGC Streaming Test Suite

End-to-end compatibility + functional test suite for `mosaicml-streaming` on Databricks Serverless GPU (SGC). Used to verify a candidate wheel against the same workload pattern customers run in production (Geneformer / Teddy pretraining, ESM-2 embedding, etc.) before recommending an upgrade.

Originally written to validate `mosaicml-streaming==0.14.0.dev0` resolved the four hard-pin conflicts in `0.13.0` (`torch<3`, `transformers<5`, `numpy<2.2`, `paramiko<5`) without breaking runtime behavior.

## What it tests

| # | Script | What it asserts | Why it matters |
|---|--------|-----------------|----------------|
| 1 | `test_streaming_compat.py` | The candidate wheel installs and imports cleanly alongside torch/transformers/numpy/paramiko at versions `0.13.0` could not coexist with; `streaming.base.dataloader` imports under transformers 5 (the real 0.13.0 runtime break). | Confirms the pin-removal is real, not a label change. |
| 2 | `test_streaming_io.py` | `MDSWriter` → `StreamingDataset` round-trip is byte-perfect over 256 synthetic samples (int/float/str/`ndarray[int64]`). `StreamingDataLoader` produces the expected number of batches with correct shapes. Same shuffle seed → same iteration order. | Confirms the core write/read API and shape invariants haven't drifted. |
| 3 | `test_streaming_resume.py` | Iterate K batches → `loader.state_dict()` → create a fresh loader → `load_state_dict()` → finish the epoch. Pre+post samples cover the full epoch exactly once, **zero duplicates, zero skips**. | Mid-epoch resume is streaming's signature feature. Customers running multi-day pretrains depend on this for crash recovery. |
| 4 | `test_streaming_advanced.py` | (a) zstd-compressed shards round-trip cleanly. (b) Multi-stream weighted blend (`Stream(proportion=...)`) draws samples in target proportions over a full epoch. | Compression is the production storage default; multi-stream blending is how customers mix datasets (CxG + Ranchos + PBMC for Teddy, etc.). |
| 5 | `test_streaming_parity.py` | Cross-version: install `0.13.0` (pypi) side-by-side via `--target`, write/read sample data under each version via subprocess + `PYTHONPATH` override. Verify (forward) new wheel reads 0.13.0 shards; (backward) 0.13.0 reads new wheel shards; (write) both produce equivalent data. | Customers already have TB of MDS data written by 0.13.0. Upgrade must NOT require re-writing. |
| DDP | `test_streaming_ddp.py` | Launch under `torchrun`, each rank iterates a `StreamingDataset` configured with the same shards. Union of (sample_id) across ranks = full epoch, zero cross-rank overlap, balanced per-rank counts. | Production runs at 16-32 ranks. Partitioning correctness is what prevents silent data duplication/loss across nodes. |

## Running

### Prerequisites

- `sgcli` v0.1.0+ installed (`uv tool install /path/to/databricks_serverless_gpu_cli-0.1.0-py3-none-any.whl`)
- A Databricks profile authenticated against an SGC-enabled workspace (`databricks auth login --profile SGCCLI`)
- The Databricks CLI (`databricks`) on your PATH (comes with the workspace auth setup)

### One-time setup: upload the wheel

The candidate wheel is bundled in `wheels/`. SGC nodes install from UC Volume paths, so upload it once with:

```bash
./setup.sh                              # default: SGCCLI profile, main.guanyu_chen.sgc volume
./setup.sh -p my-profile -c main \      # override profile/catalog/schema/volume
           -s my_schema -v sgc
```

`setup.sh` is idempotent — it creates the volume + wheels/ subdir if they don't exist, then `databricks fs cp`s the wheel. Run it once per workspace.

### Configure the wheel path

Edit `dependencies.yaml` to match wherever `setup.sh` put the wheel:

```yaml
version: '4'
dependencies:
  - /Volumes/<catalog>/<schema>/<volume>/wheels/mosaicml_streaming-<version>-py3-none-any.whl
  - torch>=2.8
  - transformers>=5.0
  - numpy>=2.2
  - paramiko>=5.0
```

The four version overrides force pip to resolve a stack that `0.13.0` could not — adjust as needed for whatever pin you're stress-testing.

### Configure the workload

Edit `train_workload.yaml` if you need different compute. Defaults:
- `gpus: 4 gpu_type: a10` (cheap, fast to acquire — 4 separate single-A10 nodes)
- The DDP test scales with this; for 16-rank testing, set `gpus: 16` and `--nnodes=16` in the torchrun line

### Submit

From the repo root:

```bash
sgcli run -f SGC_streaming_test/train_workload.yaml -p <YOUR_PROFILE> --watch
```

A green run takes ~5-7 minutes (~3 min for pip resolution + dep install, ~2-4 min for the tests themselves).

## Reading the output

Every test prints `ALL CHECKS PASSED` or a clearly-marked `FAIL:` line on its own row. `set -e` in the launch script means the first failure short-circuits the run, so the bottom of the log tells you the failing test. Each test also exits with a non-zero status on failure for clean composability.

End-of-run success looks like:

```
[INFO] Job status: SUCCESS
```

## Adding a new test

1. Drop `test_streaming_<feature>.py` in this directory.
2. Make it self-contained: synthetic data, idempotent, cleans up its own `/tmp/` paths.
3. Exit 0 on pass, non-zero on fail (use the `sys.exit(0 if ok else 1)` pattern).
4. Add a line in `train_workload.yaml` under the existing block.
5. Update this README's test table.

Pattern to copy from: `test_streaming_resume.py` (clean structure, generates data, verifies invariants, cleans up).

## Known gotchas (lessons learned the hard way)

### Single-process tests inherit SGC's distributed env

SGC sets `WORLD_SIZE`/`RANK`/`MASTER_ADDR`/`MASTER_PORT` so multi-node torchrun jobs auto-coordinate. If your single-process test happens to call into code that touches `torch.distributed` (streaming does, for shared-memory shard coordination), it will block on a barrier forever waiting for ranks that don't exist.

Fix: wrap single-proc invocations with `env RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 LOCAL_WORLD_SIZE=1 MASTER_ADDR=localhost MASTER_PORT=29500 python3 ...`. This is already in `train_workload.yaml` as `$SINGLE_PROC`.

### UC Volume FUSE is read-only-ish from SGC nodes

`databricks fs cp` works for getting wheels into a volume, but **inside an SGC job**, `os.makedirs("/Volumes/<cat>/<schema>/<vol>/some/path")` may fail with `OSError: [Errno 95] Operation not supported` on the schema-parent path. FUSE write semantics aren't reliable for arbitrary filesystem ops.

Workaround used here: for the DDP test, each rank writes its own deterministic copy of the shards to `/tmp/`. `MDSWriter` with fixed input + seed is byte-reproducible across nodes, so partition logic works fine without shared storage.

If you do need cross-rank shared data: write from the orchestrator workspace (not from inside the job) using the Databricks SDK / `dbfs cp`.

### A10 nodes emit NCCL/OFI warnings

A10 has no EFA hardware. NCCL probes for the OFI plugin at init, fails, falls back to socket — non-fatal but covers the diagnostic output with 3 WARN lines per init. Silence with `NCCL_NET_PLUGIN: "none"` in `env_variables` (already set).

### `ds[i]` is NOT shuffled; iterate via DataLoader

`StreamingDataset[i]` returns the sample at index `i` in the catalog layout. Shuffle and stream proportion-weighting only kick in during `__iter__` / `StreamingDataLoader` iteration. Tests that assert shuffle order or proportional sampling MUST iterate; checking `ds[i]` will silently look like "shuffle is a no-op."

### MDSWriter output is byte-deterministic given same input + seed

The DDP test relies on this. If a future streaming release breaks determinism (e.g., embeds timestamps in `index.json`), the DDP test will fail with "ranks see different sample counts" — switch to the broadcast-from-rank-0 strategy at that point.

## File reference

| File | Purpose |
|------|---------|
| `dependencies.yaml` | Pip requirements (sgcli reads this); points at the candidate wheel + the four pinned dimensions |
| `train_workload.yaml` | SGC workload definition; orchestrates the test sequence |
| `test_streaming_compat.py` | Dep + import compatibility audit |
| `test_streaming_io.py` | Core write/read/iterate functional smoke |
| `test_streaming_resume.py` | Mid-epoch checkpoint/resume |
| `test_streaming_advanced.py` | Compression + multi-stream blending |
| `test_streaming_parity.py` | Cross-version parity with the previous pypi release |
| `test_streaming_ddp.py` | Distributed (torchrun) rank partitioning |
| `wheels/` | Bundled candidate wheel(s) — uploaded to UC Volume by `setup.sh` |
| `setup.sh` | One-time helper: uploads the wheel to a UC Volume |
| `run.sh` | Convenience wrapper (sets profile, submits, streams logs) |

## Maintenance

Bump the wheel pin in `dependencies.yaml` and the version checked in `test_streaming_compat.py` (the `streaming_ver.startswith("0.14")` assertion). Keep `test_streaming_parity.py`'s `OLD_VERSION` constant pointing at the last shipped pypi version.

When the candidate becomes the released version, this same suite serves as a regression test against future pypi bumps.
