# sgc-testing

Standardized test suites for Databricks Serverless GPU (SGC). Each subfolder is a self-contained test repo for a specific component — same shape, same conventions, so you can run any of them with a one-command setup + one-command submit.

## What's inside

| Suite | Verifies | Detail |
|-------|----------|--------|
| [`streaming/`](streaming/README.md) | `mosaicml-streaming` library compatibility + runtime behavior | API/dep audit, write/read fidelity, mid-epoch resume, compression, multi-source blending, cross-version parity (0.13.0 ↔ candidate), DDP partitioning |
| [`sgcli/`](sgcli/README.md) | `sgcli` CLI itself | Snapshot upload, multi-process / multi-node `torchrun`, error-status reporting, A10 vs H100 paths |

Both suites bundle the wheels they test (`{suite}/wheels/`), include a `setup.sh` for one-time workspace prep, and a `run.sh` to submit + watch.

## Setup once

```bash
git clone git@github.com:guanyudb/sgc-testing.git
cd sgc-testing

# Authenticate your Databricks profile (one-time per workspace)
databricks auth login --host https://<workspace>.cloud.databricks.com --profile <YOUR_PROFILE>
```

## Run a suite

### Streaming compatibility

```bash
cd streaming
./setup.sh -p <YOUR_PROFILE>        # uploads bundled wheel to a UC volume (idempotent)
./run.sh   -p <YOUR_PROFILE>        # submits the suite, streams logs
```

Takes ~5-7 min end-to-end. Green run looks like `[INFO] Job status: SUCCESS` with `ALL CHECKS PASSED` lines for each test. See `streaming/README.md` for the full breakdown.

### sgcli CLI smoke

```bash
# Pin a specific sgcli wheel locally first (the thing under test)
uv tool install --python 3.12 sgcli/wheels/databricks_serverless_gpu_cli-0.1.0-py3-none-any.whl --reinstall

# Update the workload yamls with your local clone path (one time)
sed -i '' "s|<UPDATE_THIS_to_local_path_of_sgc-testing>|$(pwd)|g" sgcli/*/train*.yaml

# Submit all four tests in parallel
./sgcli/run.sh -p <YOUR_PROFILE>
```

Two of the four are **expected to fail** (`error/`, `error_a10/`) — they validate that SGC reports failures cleanly. The other two should succeed. See `sgcli/README.md`.

## Conventions

Every suite follows the same shape:

```
<suite>/
├── README.md           # detailed docs for this suite
├── wheels/             # bundled wheels under test
├── setup.sh            # one-time workspace prep (uploads wheels, etc.)
├── run.sh              # submit + watch
├── dependencies.yaml   # pip pins (where applicable)
├── train_workload.yaml # SGC job spec
└── test_*.py           # individual tests
```

This means: if you can run one suite, you can run any of them. Same flags (`-p PROFILE`, `--watch`), same exit signal (`Job status: SUCCESS / FAILED`).

## When to use which

- **Trialing a new `mosaicml-streaming` wheel before recommending it to a customer** → `streaming/`
- **Trialing a new `sgcli` build (e.g., before promoting to release)** → `sgcli/`
- **Investigating why a customer's job is failing** → run both suites against the same workspace as a baseline; if these pass and theirs fails, the issue is in their code

## Adding a new suite

Mirror the conventions: a top-level subfolder, a README in the same structure, `setup.sh` + `run.sh`, and a `wheels/` directory if you're testing a wheel artifact. Then add a row to the table at the top of this README.

## Profiles in this org

| Profile | Workspace | Where it's useful |
|---------|-----------|-------------------|
| `SGCCLI` | e2-dogfood-staging | sgcli dev workspace; primary test target |
| `e2FE` | e2-demo-field-eng | FE shared workspace |
| `merck` | merck-sdcdbx-prd-lab-us-ws | customer (re-auth needed periodically) |
