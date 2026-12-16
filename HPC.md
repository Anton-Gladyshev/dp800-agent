# Agent: Become HUMAN · HPC guide

Use this guide to submit jobs from a workstation to a separate cluster. Start with the [Slurm quick start](README.md#quick-start-on-slurm) for the shortest path from setup to a Valency report.

| Location | Responsibilities |
|---|---|
| Connected workstation | Claude Code, Valency sign-in, trial requests, ledger and agent decisions |
| HPC shared project directory | Prepared images, split, training environment, GPU jobs, checkpoints and final reports |

The controller sends a small JSON training request and receives a summary. The worker needs neither a Valency login nor an API key. Keep credentials off the cluster. Use the same code release and relative directory structure on both machines.

## 1. Prepare both machines

Clone or extract the same release on each machine. Run commands from the repository root with Python 3.10–3.12. On the workstation install `python -m pip install -r requirements-controller.txt`. Add Matplotlib there only if you want to generate plots locally. The architecture comparison itself requires no LLM or plugin.

On the HPC, [install the worker dependencies and prepare the split](README.md#1-prepare-the-split). Use a project or scratch location visible from login and compute nodes. Follow local rules for installing packages and allocating compute. Preserve the environment with `python -m pip freeze > environment.txt` inside the training environment.

The default B0 trains from random initialization. To include pretrained encoders, complete the offline weight check in step 2 **before B0**. Then copy the finalized `configs/b0.yaml` and `data/split.json` from the HPC to the controller at the same relative paths. Use the worker's data root and keep both copies of the manifest identical. Raw images and model weights stay on the worker.

## 2. Configure the scheduler

**Slurm is an example.** For other schedulers, use the manual handoff below.

- Use the worker's optional `hpc/.env.worker` for local paths, Python activation or module setup. [Slurm environment isolation](https://slurm.schedmd.com/sbatch.html) with `--export=NIL` discards ordinary submit-shell variables. Build and GPU jobs load this Git-ignored Bash file from the project root through `hpc/site_env.sh`. Keep credentials out of it.
- Set your project account, partition, GPU request, CPU count, memory and wall time in the relevant `hpc/*.sbatch` headers. The training template requests one GPU, six CPUs, 48 GiB host RAM and four hours **per candidate across all seeds**. These are starting values. The scripts reject CPU fallback on GPU jobs.
- If extraction stripped executable permissions, run `chmod +x hpc/*.sh hpc/*.sbatch hpc/icesheet/*.sh hpc/icesheet/*.sbatch` on POSIX systems.
- On the workstation, use your existing SSH alias and specify the remote project root. Replace the sample values. The SSH helpers assume Bash, a simple absolute path without spaces, and permission to run `sbatch` through SSH.

```bash
export DP800_HOST=my-cluster
export DP800_REMOTE=/scratch/mygroup/dp800_agent
# Optional login host which can SSH to DP800_HOST in batch mode
# export DP800_JUMP=my-gateway
```

Training, optional fetching and final handoff all follow this route. If both processes share one project tree and the controller can call `sbatch` directly, leave all three SSH variables unset and skip the ledger transfer in step 4.

### Optional offline encoder inventory

The worker looks for trusted ImageNet files such as `data/external/imagenet/resnet34.pth` and original NASA filenames under `data/external/microscopynet/`. To move both directories, set `DP800_RESOURCE_DIR` in `hpc/.env.worker`. Individual overrides use `DP800_IMAGENET_DIR` and `DP800_MICRONET_DIR`. The worker loads only local checkpoints approved in the inventory. Missing files and digest mismatches fail the requested experiment.

If you intend to use these files, verify their origin and run the following in the worker's Python environment. For Apptainer use the container command in the Windows and V100 section. Skip this step if you have no pretrained files.

```bash
source hpc/site_env.sh
python -m scripts.check_weights --update-config configs/b0.yaml
python -m scripts.check_weights --check-config configs/b0.yaml
```

Keep the same inventory for every comparison arm. Use a fresh run directory if the files, split or baseline change.

## 3. Submit from the controller

The first command launches the matched architecture experiment. It runs B0 once and two B1 variants. The controller waits for one batch at a time. Leave the session running. The three agent commands are optional and use Claude credits. [Connect Valency MCP](README.md#2-connect-valency-mcp) on the workstation before running B2 or B3. These examples allow worker-side weight caching over SSH. Omit both `--fetch-runner` options for a metadata-only resource search, including when you use a shared tree without SSH.

```bash
python -m scripts.compare_architectures --runner hpc/slurm_runner.sh
python -m agent.loop --agent-config configs/agent_b2.yaml --runner hpc/slurm_runner.sh --fetch-runner hpc/icesheet/jump_fetch.sh
python -m agent.loop --agent-config configs/agent_b3.yaml --runner hpc/slurm_runner.sh --fetch-runner hpc/icesheet/jump_fetch.sh
python -m agent.loop --agent-config configs/agent_b2_nolit.yaml --runner hpc/slurm_runner.sh
```

For B0 alone, run `python -m scripts.trial --config configs/b0.yaml --arm B0 --tag baseline --runner hpc/slurm_runner.sh`. A later architecture comparison reuses that B0. The optional command `sbatch --export=NIL hpc/panels.sbatch --runs runs` runs on the cluster after all three architectures finish and renders validation panels without reading test images.

An optional synthetic pipeline check on a GPU is available as `sbatch --export=NIL hpc/smoke.sbatch`. It trains on generated images in a separate directory and makes no live LLM calls. It is independent of the real benchmark.

### Worker downloads and exploratory runs

The matched comparison uses `weight_policy: fixed`. B2 and B3 can cache newly discovered weights, but the B0 inventory determines which checkpoints are eligible for the comparison. The defaults enable `fetch_resources` and leave `fetch_datasets` off. Discovered datasets remain separate from the benchmark.

For a separate exploratory run, copy an agent YAML, set `weight_policy: discovery` and choose a new `runs` directory with its own B0. Pass the same training and fetch runners shown above. Keep these exploratory scores separate from the fixed-inventory comparison.

The controller passes `resource_max_gb` and `resource_dir` to the remote fetcher. Use a relative directory such as `data/external` that matches `DP800_RESOURCE_DIR` on the worker. The login node needs permission to download, a Python 3 interpreter named `python3` and access to the shared project tree. The helper requires a worker host even when the controller can submit directly. With `--stage` or `--runner` and neither CLI nor YAML fetch runner, automatic resource downloads stay off.

## 4. Finish on the HPC

Complete all experiments and effort logs first. In the **separate SSH directory** setup, run `bash hpc/push_final.sh runs` once from the controller. This transfers only the ledger and agent selections using the configured direct or two-hop route. The worker stages the transfer, checks for conflicting selections and installs the ledger last without replacing an existing ledger. Success creates `runs/handed_off` on the controller. After a disconnect, inspect the worker ledger before retrying. Keep any existing worker test records.

After freezing all choices, submit from the **HPC project root**. Keep just the completed arms in the command. The held-out test is a final evaluation, never a tuning step.

```bash
sbatch --export=NIL hpc/final.sbatch runs B0 B1 B2 B3 B2-noLit
```

The authoritative results are now on the HPC in `runs/report/` and `runs/<arm>/final_test/`. Keep the HPC ledger with the test-access records.

## Manual handoff for PBS, LSF or restricted SSH

Use `--stage` in place of `--runner hpc/slurm_runner.sh`. The controller prints request paths. For each request, copy only that file to the same relative path on the HPC. From an allocated job in the HPC project root, activate the environment and run the worker with the actual path.

```bash
export DP800_REQUIRE_CUDA=1
python -m scripts.worker runs/B0/baseline/request.json
```

Copy the resulting `summary.json` back beside the request on the controller. Repeat the original controller command with `--stage --resume`. Continue until all requests have been collected. The architecture comparison stages both B1 requests after B0. The agent stores a pending proposal before dispatch, so collecting its results does not repeat the proposal call.

When ready for final evaluation, transfer `runs/ledger.jsonl` and each agent's `runs/<arm>/state.json` once to the cluster without overwriting existing test records. Run the [final evaluation and report commands](docs/workflow.md#freeze-decisions-and-evaluate-once) inside a GPU allocation.

## Windows controller with a jump host and Apptainer workers

This template connects a Windows workstation to a Slurm cluster of V100 nodes (icesheet) through an optional SSH jump host. The files are in `hpc/icesheet/`. The bridge tests use local stand-ins for SSH and Slurm. Confirm site settings before submitting jobs.

**Worker.** The V100 template targets `sm_70` using PyTorch 2.7.1 with CUDA 11.8, SMP 0.5.0 and timm 1.0.22. On the worker copy, replace `hpc/worker_env.sh` and `hpc/train.sbatch` with their versions from `hpc/icesheet/`. Configure the account, partition and GPU type for your site, including the final and validation jobs. The training header requests one V100, four CPUs and `--gres-flags=disable-binding`.

For custom paths, create `hpc/.env.worker` on the HPC with your site's settings. The bind mount must cover the project and any external checkpoint directories.

```bash
DP800_SIF=/testpool/ops/user/Container/dp800/dp800-cu118.sif
DP800_BIND=/testpool
DP800_RESOURCE_DIR=data/external
```

Launch the build once with `sbatch hpc/icesheet/build.sbatch`. It uses a temporary directory on the node. After the build completes, training and evaluation use the same image and binding. To scan optional weights on CPU with the example paths above, run these from the HPC project root.

```bash
source hpc/site_env.sh
apptainer exec -B "$DP800_BIND" "$DP800_SIF" python -m scripts.check_weights --update-config configs/b0.yaml
```

**Line endings.** The repository sets LF for Bash, Slurm and Apptainer files. If you see `set: pipefail: invalid option name` on a worker copied from an older Windows checkout, convert all shell and batch scripts in both `hpc/` and `hpc/icesheet/` to LF.

**Controller.** Python cannot execute `.sh` files on Windows. Use `hpc/icesheet/jump_runner.cmd`, which calls Git Bash. It accepts Windows-style request paths and reaches the worker through an optional jump host.

```powershell
$env:PYTHONUTF8 = "1"          # the Claude CLI emits UTF-8; without this Windows Python decodes it as GBK or cp1252
$env:DP800_JUMP = "hpc"        # SSH alias of the jump host, omit for a direct connection
$env:DP800_HOST = "user@worker-login.example.org"
$env:DP800_REMOTE = "/testpool/ops/user/dp800_agent"
python -m scripts.compare_architectures --config configs/b0.yaml --runs runs --runner hpc/icesheet/jump_runner.cmd
python -m agent.loop --agent-config configs/agent_b2.yaml --runner hpc/icesheet/jump_runner.cmd --fetch-runner hpc/icesheet/jump_fetch.cmd
```

Use the same runners with `configs/agent_b3.yaml`. For `configs/agent_b2_nolit.yaml` use the training runner alone. Once every intended arm and effort entry is complete, run `.\hpc\icesheet\push_final.cmd runs` from PowerShell. Submit the final evaluation on the worker as described in step 4.

If you export these variables from Git Bash instead of PowerShell, also set `MSYS2_ENV_CONV_EXCL=DP800_REMOTE`. Otherwise Git Bash rewrites `/testpool/...` into a Windows path when Python inherits it, and the runner fails with exit status 2. Set `DP800_BASH` if Git Bash is not in `C:\Program Files\Git\bin\bash.exe`. Keep the computer awake while `sbatch --wait` holds the SSH connection open. After B0, the three agent controllers can run in parallel on a filesystem that supports file locking. Use one controller per arm. Keep the same runner flags when adding `--resume`.

**Interrupted jobs.** If a queued trial is cancelled, its controller exits. Move `runs/<arm>/<tag>/submitted` and `submission.log` aside on the worker, then repeat the controller command with `--resume`. A stored proposal is reused, so the LLM is not called again.

## Model backend

The controller uses Claude by default. To use the [self-hosted HU llm3 server](docs/workflow.md#self-hosted-model-server-hu-llm3), connect the workstation to the HU network or VPN and review [`configs/agent_b2_llm3.yaml`](configs/agent_b2_llm3.yaml).

## Recovery

- After a disconnect, inspect the queue, the trial's `submission.log`, `slurm-*.out`, and `error.txt` if present. Repeat the original command with `--resume` after completion. The runner can collect a finished summary without a new submission.
- If the scheduler rejected the job or terminated it before writing a summary, first confirm no job is queued or running. Archive the trial's stale `submitted/` directory and any stale `worker.lock` on the HPC before resubmitting. A partial seed starts over. A recorded failure remains in the ledger.
- Changing the budget, class mapping, split or baseline calls for a fresh run directory. Update `runs` in each agent YAML to match `--runs`. The Slurm bridge accepts one simple relative folder name for the run root.
