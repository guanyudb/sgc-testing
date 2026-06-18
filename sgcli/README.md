# sgcli — CLI Functionality Tests

End-to-end smoke tests for the `sgcli` CLI itself: snapshot upload, multi-node `torchrun` launch, error propagation, run-status reporting.

These verify a candidate `sgcli` wheel works against your workspace before you trust it for real workloads (Geneformer pretrains, ESM-2 embedding, etc.).

## What it tests

| Folder | GPU | GPUs | Expected outcome | What it proves |
|--------|-----|------|------------------|----------------|
| `hello_world/`     | H100 | 8 | SUCCESS | Snapshot upload + multi-process torchrun on single H100 node |
| `hello_world_a10/` | A10  | 2 | SUCCESS | Multi-node coordination (A10 is 1 GPU/node → 2 nodes, 1 proc each) |
| `error/`           | H100 | 8 | FAILED  | Error propagation + run-status reporting (init-time `RuntimeError`) |
| `error_a10/`       | A10  | 2 | FAILED  | Multi-node error propagation |

The pattern: each test runs the same simple torch CUDA matmul (`train_hello_world.py`) or intentional crash (`train.py`). What's exercised is the **CLI infrastructure** — snapshot tarball creation, dependency install, `torchrun` rendezvous, log streaming, status reporting — not the model code.

## Running

### Prerequisites

- `sgcli` v0.1.0+ installed locally
- A Databricks profile authenticated against an SGC-enabled workspace
- This repo cloned somewhere on disk

### Configure the snapshot path

Every workload yaml has a placeholder you need to update once:

```bash
# From the repo root
sed -i '' "s|<UPDATE_THIS_to_local_path_of_sgc-testing>|$(pwd)|g" sgcli/*/train*.yaml
# Linux: drop the empty quotes after -i
```

Or edit each file by hand — there are only 4:
- `sgcli/hello_world/train_workload.yaml`
- `sgcli/hello_world_a10/train_workload.yaml`
- `sgcli/error/train.yaml`
- `sgcli/error_a10/train.yaml`

Replace `<UPDATE_THIS_to_local_path_of_sgc-testing>` with the absolute path to your local clone of `sgc-testing` (the **parent** of the `sgcli/` folder — sgcli passes this as `repo_path` to `code_source.snapshot`).

### Submit a single test

```bash
sgcli run -f sgcli/hello_world/train_workload.yaml -p <YOUR_PROFILE> --watch
```

### Submit all four in parallel

```bash
./sgcli/run.sh -p <YOUR_PROFILE>          # fire and forget
./sgcli/run.sh -p <YOUR_PROFILE> --watch  # stream logs (interleaved)
```

## Pinning a specific sgcli wheel

The `wheels/` directory bundles every sgcli release we've shipped, so you can `uv tool install` whichever version you want to test against:

```bash
# Install the latest stable release
uv tool install --python 3.12 sgcli/wheels/databricks_serverless_gpu_cli-0.1.0-py3-none-any.whl --reinstall

# Or test a specific historical version
uv tool install --python 3.12 sgcli/wheels/databricks_serverless_gpu_cli-0.0.7+fix-py3-none-any.whl --reinstall
```

See `wheels/` for the full list. The `+fix` suffix versions are hotfixes on top of the corresponding base release.

## Wheel inventory

| Version | Status | Notes |
|---------|--------|-------|
| 0.1.0 | latest | DCS (custom docker image) support, env v5 |
| 0.1.0+dev0 | dev | development build |
| 0.0.7+fix | hotfix | Fixes macOS snapshot root-path bug (AppleDouble `._*` files) |
| 0.0.7 | stable | Glob cancel, priority scheduling, perf wins |
| 0.0.6+fix | hotfix | On top of 0.0.6 |
| 0.0.6 | stable | `--json` mode, runtime variable interpolation |
| 0.0.6 (pre-hotfix) | archived | Pre-hotfix snapshot |
| 0.0.5 | stable | Dry-run, color output |
| 0.0.4 | stable | Permission granting |
| 0.0.3 | stable | Uncommitted-changes support, non-git folders |

## File reference

| File / folder | Purpose |
|---------------|---------|
| `wheels/` | All sgcli wheels (use these with `uv tool install`) |
| `hello_world/` | H100 hello world — snapshot + torchrun |
| `hello_world_a10/` | A10 hello world — multi-node coordination |
| `error/` | H100 intentional init error — verifies status reporting |
| `error_a10/` | A10 intentional init error |
| `run.sh` | Submit all 4 tests in parallel |

## Adding a new test

1. Create a folder under `sgcli/`: e.g. `sgcli/my_test/`
2. Add `train_workload.yaml`, `dependencies.yaml`, and your script
3. Use `repo_path: <UPDATE_THIS_to_local_path_of_sgc-testing>` and `include_paths: [sgcli/my_test]`
4. Add the yaml path to the `JOBS` array in `run.sh`

## Gotchas

- **A10 = 1 GPU per node.** With `gpus: 4 gpu_type: a10` you get 4 separate nodes. Use `torchrun --nnodes=N --nproc_per_node=1` and grab `NODE_RANK`/`MASTER_ADDR`/`MASTER_PORT` from SGC's env.
- **H100 = 8 GPUs per node.** With `gpus: 8 gpu_type: H100` you get 1 node. Use `torchrun --nnodes=1 --nproc_per_node=8`.
- **`error/` tests will show `[INFO] Job status: FAILED`** — that's the expected result. The intent is to verify SGC reports failures cleanly, not to land green runs.
