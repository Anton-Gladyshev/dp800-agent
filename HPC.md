# Agent: Become HUMAN · HPC guide

[Quick start](README.md#quick-start-on-slurm) · [Two-page guide](docs/quickstart.md) · [Configure](#1-choose-a-setup) · [Slurm](#2-configure-the-scheduler) · [Submit](#3-submit-from-the-controller) · [Final evaluation](#4-finish-on-the-hpc) · [Windows](#windows-controller-with-a-jump-host-and-apptainer-workers) · [Migration](#migrate-an-existing-setup)

The **controller** runs Claude Code and Valency MCP, records decisions and submits trials. The **worker** keeps the DP800 images, runs training and saves checkpoints. Only the controller needs service credentials.

## 1. Choose a setup

Use Python 3.10–3.12 and the same release on both machines. Run commands from the repository root. Start the interactive guide with `python -m scripts.configure` or select a role directly.

| Where you run setup | Command | What to provide |
|---|---|---|
| Workstation with SSH access | `python -m scripts.configure --role controller` | SSH alias, absolute remote project path, optional jump host and model URL |
| Cluster receiving SSH jobs | `python -m scripts.configure --role worker` | Slurm resources, Python environment or Apptainer image, external resource directory |
| Connected login node with one shared checkout | `python -m scripts.configure --role shared` | Controller and worker settings in one project, without SSH |
| Controller without a submission route | `python -m scripts.configure --role manual` | Controller settings for [file handoff](#manual-handoff-for-pbs-lsf-or-restricted-ssh) |

For SSH, configure **both** machines. Use a remote path without spaces, accessible from login and compute nodes. The SSH account needs permission to invoke `sbatch`. For a shared checkout, run setup once. When editing a profile, press Enter to keep a value or type `-` to clear an optional setting.

```bash
python -m scripts.configure --check
```

This checks local settings offline. It needs no GPU and submits no jobs. Check SSH connectivity and cluster access separately. The tools read the Git-ignored `hpc/.env.controller` and `hpc/.env.cluster` files automatically. Existing environment variables take precedence. Keep credentials out of both files.

### Install dependencies

- **Controller.** Install `python -m pip install -r requirements-controller.txt`. [Connect Valency MCP](README.md#2-connect-valency-mcp) for literature-guided trials. The architecture comparison needs no model service. For [self-hosted Qwen3.6-27B](docs/workflow.md#self-hosted-qwen36-27b), supply the model URL during setup.
- **Native worker.** Activate the configured virtual environment. Install your site's matching PyTorch and torchvision builds, then `python -m pip install -r requirements.txt`. Use the optional Git-ignored `hpc/.env.worker` Bash file for custom activation or modules.
- **Apptainer worker.** Select Apptainer in setup and [build or reuse the image](#apptainer-on-the-worker). The runner selects the configured runtime automatically.

On the worker, [prepare the split](README.md#1-prepare-the-split) and complete any [offline weight checks](#optional-offline-encoder-inventory) before B0. For separate checkouts, copy the finalized `configs/b0.yaml` and `data/split.json` to the same relative paths on the controller. Keep worker paths in the configuration.

## 2. Configure the scheduler

The worker and shared profiles cover partition, account, GPU request (GRES), CPUs, memory and wall time. Leave optional fields blank for site or job defaults. The training template requests `gpu:1`, 6 CPUs, `48G` of memory and `04:00:00` for **all seeds of one trial**.

Use `bash hpc/submit.sh` for builds, smoke checks, validation panels and final evaluation. It applies the local Slurm profile. Direct `sbatch` calls bypass the profile's scheduler options, so supply any required flags explicitly.

### Apptainer on the worker

The default image is `$PWD/data/containers/dp800-cu118.sif` and the default bind path is `$PWD`. Choose a bind directory that covers the project, data and weights. The supplied V100-compatible template targets CUDA 11.8. Check compatibility with your GPUs before building.

For a new image, build once with the configured partition and account. The build needs no GPU.

```bash
bash hpc/submit.sh build
```

For a separate build partition, use `DP800_SLURM_PARTITION=your_partition bash hpc/submit.sh build` in place of that command.

Wait for the build to complete. For interactive preparation, run the data and weight commands inside the image. For example, with the default paths, use `apptainer shell -B "$PWD" "$PWD/data/containers/dp800-cu118.sif"` from the worker project root.

### Optional offline encoder inventory

The standard B0 starts with random initialization. To permit pretrained candidates, place trusted ImageNet files such as `resnet34.pth` in `data/external/imagenet/` and original MicroNet files in `data/external/microscopynet/`, or use the configured resource directory.

```bash
python -m scripts.check_weights --update-config configs/b0.yaml
python -m scripts.check_weights --check-config configs/b0.yaml
```

Run these commands in the worker environment before sharing the configuration. The [combined search](docs/workflow.md#prepare-the-shared-starting-recipe) has its own pinned inventory. Verify that inventory without regenerating it.

## 3. Submit from the controller

The first command launches B0 and two B1 architecture trials. The remaining commands run the optional agent comparisons and can incur Claude charges. Keep the controller session open while each job runs.

```bash
python -m scripts.compare_architectures --runner hpc/slurm_runner.sh
python -m agent.loop --agent-config configs/agent_b2.yaml --runner hpc/slurm_runner.sh
python -m agent.loop --agent-config configs/agent_b3.yaml --runner hpc/slurm_runner.sh
python -m agent.loop --agent-config configs/agent_b2_nolit.yaml --runner hpc/slurm_runner.sh
```

For B0 alone, run the `scripts.trial` command from the [pilot](README.md#3-submit-the-baseline-and-agent-trials). A later architecture comparison reuses that B0. See the [workflow reference](docs/workflow.md#plan-a-matched-comparison) to match human and agent budgets.

| Optional worker job | Run from the cluster project root |
|---|---|
| Check the pipeline on generated images without live model calls | `bash hpc/submit.sh smoke` |
| Compare predictions on validation images after all three architectures finish | `bash hpc/submit.sh panels --runs runs` |

### Worker downloads and exploratory runs

The standard B2 and B3 commands above search for resources and retain metadata. To enable worker downloads over SSH or in a configured shared checkout, append `--fetch-runner hpc/apptainer/jump_fetch.sh` to those agent commands. The helper needs download permission, Python 3 and access to the worker project. In shared mode, it runs directly on the login node. Use the same project-relative resource directory in the worker setup and the agent YAML `resource_dir`.

The matched comparison uses `weight_policy: fixed`. Only weights approved before B0 can enter training. The [combined search](docs/workflow.md#start-a-fresh-run) uses `weight_policy: discovery` and requires a fetch runner for remote execution. Keep exploratory runs separate.

### Optional held GPU jobs

If your site supports held allocations, export `DP800_HOLD_WORKER` and `DP800_HOLD_PYTHON` on the controller with the absolute worker project and Python executable paths. Use `--runner hpc/hold/hold_runner.sh` from the cluster login node.

The runner tries a free slot in a running `hold-*` job, then an immediate GPU allocation, then the SSH worker. Configure the SSH fallback first. The [hold job template](hpc/hold/hold_gpu.sbatch) writes `hold_%j.out` in the submission directory by default.

The immediate request defaults to `gpu:1` on the Slurm default partition. To target specific hardware, export `DP800_HOLD_GRES=gpu:l40s:1` or another site-supported GRES and optionally set `DP800_L40_PARTITION` on the controller.

## 4. Finish on the HPC

Complete all experiments and effort logs. Freeze the model choices before opening the held-out test set.

1. **Separate SSH checkouts.** Run `bash hpc/push_final.sh runs` once from the controller. It transfers the ledger and selections, preserves existing test records and marks success with `runs/handed_off`. Skip this transfer for a shared checkout.
2. **Worker.** Include only completed arms in the final submission. This example evaluates B0, B1 and B2. For the README pilot, omit B1.

```bash
bash hpc/submit.sh final runs B0 B1 B2
```

Collect `runs/report/`, `runs/<arm>/final_test/` and the worker ledger with its test-access records. For a different run root, use that directory in both the transfer and final commands.

See the [DP800 test results](docs/results.md) for a worked comparison of overlap, seed variation and martensite fraction error. Check the [trial IDs and selection history](docs/results.md#how-to-interpret-the-trial-ids) when matching reported scores to checkpoints.

## Windows controller with a jump host and Apptainer workers

Configure the workstation with `python -m scripts.configure --role controller` in PowerShell. Enter the optional jump host when prompted. Install Git Bash for the Windows launchers. Set `DP800_BASH` if Bash is outside `C:\Program Files\Git\bin\bash.exe`. Configure the cluster separately with the worker role.

```powershell
$env:PYTHONUTF8 = "1"
python -m scripts.compare_architectures --runner hpc/apptainer/jump_runner.cmd
python -m agent.loop --agent-config configs/agent_b2.yaml --runner hpc/apptainer/jump_runner.cmd
```

For optional worker downloads, append `--fetch-runner hpc/apptainer/jump_fetch.cmd` to the agent command. After freezing decisions, run `.\hpc\apptainer\push_final.cmd runs` once and follow [step 4](#4-finish-on-the-hpc) on the cluster.

If overriding `DP800_REMOTE` in Git Bash, export `MSYS2_ENV_CONV_EXCL=DP800_REMOTE` to preserve the POSIX path when Python inherits it. Keep shell and Slurm scripts in LF format. Leave the workstation awake while `sbatch --wait` holds the connection open.

## Manual handoff for PBS, LSF or restricted SSH

Choose the manual controller role and replace `--runner hpc/slurm_runner.sh` with `--stage`. Copy each printed request to its matching relative path on the worker. From an allocated job, activate the worker environment and substitute the actual request path.

```bash
export DP800_REQUIRE_CUDA=1
python -m scripts.worker runs/B0/baseline/request.json
```

Copy each `summary.json` back beside its request. Repeat the original controller command with `--stage --resume` until all results are collected. A pending proposal is reused.

After freezing decisions, transfer `runs/ledger.jsonl` and each agent's `runs/<arm>/state.json` once without overwriting existing test records. Run the [final evaluation and report commands](docs/workflow.md#freeze-decisions-and-evaluate-once) inside a GPU allocation.

## Migrate an existing setup

Before switching versions, record your site settings locally and let active jobs finish. Preserve any custom activation in `hpc/.env.worker`.

1. Run setup with the same SSH target, remote root, Slurm resources, Python or container paths, bind mounts, external resource directory and model URL. Preserve any [held GPU settings](#optional-held-gpu-jobs) separately.
2. Update launcher paths to `hpc/apptainer/` for the container, download and Windows helpers or `hpc/hold/` for held jobs. Check each machine with `python -m scripts.configure --check`.
3. Keep the same run directories, data, checkpoints and model names. Add `--resume` to the original controller command with the updated runner paths.

## Recovery

- After a disconnect, inspect the queue, `submission.log`, `slurm-*.out` and `error.txt`. Resume after completion to collect an existing summary.
- For a rejected or cancelled submission, confirm the job has left the queue before archiving stale `submitted/` or `worker.lock` entries. A partial seed starts over. A recorded failure remains in the ledger.
- After an interrupted final transfer, inspect the worker ledger before retrying. Keep existing test records.
- Use one controller per arm. Changing the split, budget, model choices or comparison protocol calls for a fresh run directory.
