# Running the DP800 project on an HPC

Use this guide if the machine running Claude Code can submit jobs to a separate cluster. A server with a direct GPU allocation can instead use [README.md](README.md). Nothing in the package starts automatically.

| Location | Responsibilities |
|---|---|
| Connected workstation | Claude Code, Valency sign-in, trial requests, ledger and agent decisions |
| HPC shared project directory | Prepared images, split, training environment, GPU jobs, checkpoints and final reports |

The controller sends a small JSON training request and receives a summary. The worker needs neither a Valency login nor an API key. Keep credentials off the cluster. Use the same code release and relative directory structure on both machines.

## 1. Prepare both machines

Unzip into a **fresh** directory on each machine. Run commands from the extracted `dp800_agent` folder. Use Python 3.10–3.12. On the workstation install `python -m pip install -r requirements-controller.txt`. Add Matplotlib there only if you want to generate reports locally. The architecture comparison itself requires no LLM or plugin.

On the HPC, follow the server installation and data preparation in [README.md](README.md). Use a project or scratch location visible from login and compute nodes. The defaults use random weights and require no model downloads. Follow local rules for installing packages and allocating compute. Preserve the environment with `python -m pip freeze > environment.txt`.

Copy the finalized `configs/b0.yaml` and `data/split.json` from the HPC to the controller at the same relative paths. The data root in the configuration should be the path used by the worker. The controller does not need the raw images. Keep both copies of the manifest identical.

## 2. Configure the scheduler

**Slurm is an example.** For other schedulers, use the manual handoff below.

- Edit `hpc/worker_env.sh` on the cluster to activate your Python environment and load any required modules. The templates use [Slurm environment isolation](https://slurm.schedmd.com/sbatch.html) with `--export=NIL`. Set paths explicitly. If your site uses a different export policy, adapt the submission command to its requirements.
- Set your project account, partition, GPU request, CPU count, memory and wall time in the relevant `hpc/*.sbatch` headers. The training template requests one GPU, six CPUs, 48 GiB host RAM and four hours **per candidate across all seeds**. These are starting values. The scripts reject CPU fallback on GPU jobs.
- If extraction stripped executable permissions, run `chmod +x hpc/*.sh hpc/*.sbatch`.
- On the workstation, use your existing SSH alias and specify the remote project root. Replace the sample values. The SSH helpers assume Bash, a simple absolute path without spaces, and permission to run `sbatch` through SSH.

```bash
export DP800_HOST=my-cluster
export DP800_REMOTE=/scratch/mygroup/dp800_agent
```

If both processes share one project tree and the controller can call `sbatch` directly, leave both variables unset and skip the ledger transfer in step 4.

## 3. Submit from the controller

The first command launches the matched architecture experiment. It runs B0 once and two B1 variants. The controller waits for one batch at a time. Leave the session running. The three agent commands are optional and use Claude credits. Complete the Valency setup in the README first.

```bash
python -m scripts.compare_architectures --runner hpc/slurm_runner.sh
python -m agent.loop --agent-config configs/agent_b2.yaml --runner hpc/slurm_runner.sh
python -m agent.loop --agent-config configs/agent_b3.yaml --runner hpc/slurm_runner.sh
python -m agent.loop --agent-config configs/agent_b2_nolit.yaml --runner hpc/slurm_runner.sh
```

For B0 alone, run `python -m scripts.trial --config configs/b0.yaml --arm B0 --tag baseline --runner hpc/slurm_runner.sh`. A later architecture comparison reuses that B0. The optional command `sbatch --export=NIL hpc/panels.sbatch --runs runs` runs on the cluster after all three architectures finish and renders validation panels without reading test images.

An optional synthetic pipeline check on a GPU is available as `sbatch --export=NIL hpc/smoke.sbatch`. It trains on generated images in a separate directory and makes no live LLM calls. It is independent of the real benchmark.

## 4. Finish on the HPC

Complete the experiment and effort logs first. In the **separate SSH directory** setup, run `bash hpc/push_final.sh runs` once from the controller. It copies the ledger and arm selections, refuses to overwrite an existing remote ledger, and marks local runs as handed off. Existing weights stay on the HPC.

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

When ready for final evaluation, transfer `runs/ledger.jsonl` and each agent's `runs/<arm>/state.json` once to the cluster without overwriting existing test records. Use the final evaluation and report commands in the README inside an allocation.

## Windows controller with a jump host and Apptainer workers

This layout was tested with a Windows workstation as the controller, a login node as the SSH jump host and a Slurm cluster of V100 nodes (icesheet) as the worker. The files are in `hpc/icesheet/`.

**Worker.** V100 GPUs need PyTorch kernels for `sm_70`, and older drivers only accept CUDA 11.x builds. Build the container once with `sbatch hpc/icesheet/build.sbatch`. It uses `dp800-cu118.def` (PyTorch 2.7.1 + CUDA 11.8, SMP 0.5.0, timm 1.0.22). Fakeroot builds fail on network file systems, so the script builds in node-local `/tmp`. On the worker copy, replace `hpc/worker_env.sh` and `hpc/train.sbatch` with the files from `hpc/icesheet/`. The environment file runs every `python` call inside the container. Set `DP800_SIF` and `DP800_BIND` if your paths differ. The training header requests one V100, four CPUs and `--gres-flags=disable-binding`. Without that flag, Slurm leaves a GPU idle when the CPU cores tied to it are taken by other jobs. Change the partition and GPU type for your site.

**Line endings.** A Windows checkout can have CRLF line endings, which break the shell scripts on the worker (`set: pipefail: invalid option name`). Copy the code with `git archive HEAD` or run `sed -i 's/\r$//'` on `hpc/*.sh hpc/*.sbatch` after copying.

**Controller.** Python cannot execute `.sh` files on Windows. Use `hpc/icesheet/jump_runner.cmd`, which calls Git Bash. It accepts Windows-style request paths and reaches the worker through an optional jump host.

```powershell
$env:PYTHONUTF8 = "1"          # the Claude CLI emits UTF-8; without this Windows Python decodes it as GBK or cp1252
$env:DP800_JUMP = "hpc"        # SSH alias of the jump host, omit for a direct connection
$env:DP800_HOST = "user@worker-login.example.org"
$env:DP800_REMOTE = "/testpool/ops/user/dp800_agent"
python -m scripts.compare_architectures --config configs/b0.yaml --runs runs --runner hpc/icesheet/jump_runner.cmd
```

If you export these variables from Git Bash instead of PowerShell, also set `MSYS2_ENV_CONV_EXCL=DP800_REMOTE`. Otherwise Git Bash rewrites `/testpool/...` into a Windows path when Python inherits it, and the runner fails with exit status 2. Set `DP800_BASH` if Git Bash is not in `C:\Program Files\Git\bin\bash.exe`. Keep the computer awake for the whole run: each trial holds an SSH connection open while `sbatch --wait` runs. The three agent arms only append to the shared ledger, and each writes its own arm folder, so they can run as three parallel controllers once B0 exists.

**Interrupted jobs.** If a queued trial is cancelled, its controller exits. Move `runs/<arm>/<tag>/submitted` and `submission.log` aside on the worker, then repeat the controller command with `--resume`. A stored proposal is reused, so the LLM is not called again.

## Recovery

- After a disconnect, inspect the queue, the trial's `submission.log`, `slurm-*.out`, and `error.txt` if present. Repeat the original command with `--resume` after completion. The runner can collect a finished summary without a new submission.
- If the scheduler rejected the job or terminated it before writing a summary, first confirm no job is queued or running. Archive the trial's stale `submitted/` directory and any stale `worker.lock` on the HPC before resubmitting. A partial seed starts over. A recorded failure remains in the ledger.
- Changing the budget, class mapping, split or baseline calls for a fresh run directory. Update `runs` in each agent YAML to match `--runs`. The Slurm bridge accepts one simple relative folder name for the run root.
