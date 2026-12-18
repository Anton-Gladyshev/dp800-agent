# Agent: Become HUMAN

*Hypothesis-driven Understanding of Microstructures via Agentic literature Navigation.*

**Microscopy Hackathon 3 · Challenge 1.21 · DP800 steel phase segmentation** · [MIT License](LICENSE)

![Agent: Become HUMAN — phase segmentation in DP800 steel](docs/media/cover.png)

Can a paper help a model find tiny islands of martensite? The agent searches the literature with **Valency MCP**, proposes a change and tests it on DP800 micrographs. Follow each decision from citation to validation score.

**89.06% test mIoU** across three seeds on seven held-out fields. Claude + Valency led the ten trials in the team’s 17 December report. The self-hosted Qwen3.6-27B + Valency run reached **88.92%**.

**[Compare all ten trials](docs/results.md)** · [Results PDF](https://github.com/Anton-Gladyshev/dp800-agent/raw/refs/heads/main/docs/DP800-test-results-2026-12-17.pdf) · [CSV](docs/results.csv) · **[Watch the two-minute video](docs/media/become-human.mp4)**

<details>
<summary>Preview the Valency workflow</summary>

![A five-step example showing a missed phase, Valency search, hypothesis, HPC trial and evidence trace.](docs/media/workflow.gif)

</details>

[Two-page quickstart](docs/quickstart.md) · [Download PDF](https://github.com/Anton-Gladyshev/dp800-agent/raw/refs/heads/main/docs/Agent-Become-HUMAN-Quickstart.pdf) · [Animated tour](docs/index.html) · [HPC guide](HPC.md) · [Workflow reference](docs/workflow.md) · [Transfer notes](CHANGES.md)

**Play the tour offline.** Open `docs/index.html` after cloning the repository. Keep the `docs` folder together for the video, animations and result downloads.

## Current experiments

The [combined Valency search](docs/workflow.md#run-the-combined-search) starts from the [best line 1 recipe](configs/line1_best.yaml). The agent can test architectures, weights, training settings and data, including synthetic images informed by published figures. An optional CycleGAN stage (`synthetic.style: cyclegan`, trained with `python -m scripts.train_style` on training images only) can make those synthetic images look like our real SEM micrographs while keeping their exact masks ([arXiv 2602.01710](https://arxiv.org/abs/2602.01710)).

<details>
<summary>Compare the long-running Claude and self-hosted Qwen3.6-27B configurations</summary>

| Controller | Configuration | Run directory |
|---|---|---|
| Claude · USD 150 estimated limit | [Opus and Sonnet](configs/agent_synth_all.yaml) | `runs_synth_all` |
| Self-hosted Qwen3.6-27B · [Set `DP800_MODEL_URL`](docs/workflow.md#self-hosted-qwen36-27b) | [Qwen3.6-27B including figure reading](configs/agent_all_llm3.yaml) | `runs_all_llm3` |

Both allow up to 1,000 iterations. Each changed setting records its source, and at least one must cite a Valency record. The earlier [data-only study](configs/agent_synth_l1.yaml) is a separate comparison.

</details>

## Quick start on Slurm

Run a **three-round pilot** from the standard U-Net baseline. The example uses an SSH workstation and a cluster with a Python environment. For [shared checkouts, Apptainer, Windows or manual handoff](HPC.md), choose the matching setup in the HPC guide.

| Machine | What runs there |
|---|---|
| Workstation · controller | Claude Code, Valency sign-in, SSH submissions and the experiment log |
| Cluster · worker | DP800 images, GPU training, checkpoints and final evaluation |

Use Python 3.10–3.12 and Bash. Clone the repository and run the interactive setup **on each machine**. Setup uses only the Python standard library.

```bash
git clone https://github.com/Anton-Gladyshev/dp800-agent.git dp800_agent
cd dp800_agent
python3 -m venv .venv
source .venv/bin/activate
python -m scripts.configure
python -m scripts.configure --check
```

Choose **controller** on the workstation and enter the SSH alias and absolute project path. Choose **worker** on the cluster and enter your Slurm settings and virtual environment path. The tools load these local settings automatically. The check works offline and submits no jobs.

### 1. Prepare the split

**On the cluster**, install the site's PyTorch and torchvision builds. Set the [challenge subset](https://github.com/KalininGroup/2026_ML_for_Microscopy/tree/main/1.%20Data%20Analysis%20%26%20Reconstruction/1.21_Agent-Guided%20Model%20Design%20and%20Optimization%20for%20Phase%20Segmentation%20in%20Multiphase%20Steels) paths in [`configs/b0.yaml`](configs/b0.yaml). Credit the [original dataset](https://zenodo.org/records/11224127) and [paper](https://doi.org/10.1016/j.matdes.2024.113031).

Save the supplied split as `prepared_split.json`. Its `train`, `val` and `test` arrays should list 143, 20 and 7 mask filenames without extensions, respectively.

```bash
python -m pip install -r requirements.txt
python -m pip check
python -m scripts.make_split --config configs/b0.yaml --from-file prepared_split.json
python -m scripts.inspect_data --config configs/b0.yaml
```

Copy the finalized `configs/b0.yaml` and `data/split.json` to the same paths on the workstation.

<details>
<summary>Already have separate validation folders?</summary>

Set `data.val_pool` in `configs/b0.yaml` and replace `--from-file prepared_split.json` with `--from-folders`.

</details>

### 2. Connect Valency MCP

**On the workstation**, sign in to Claude Code and install the [official Valency connector](https://github.com/valency-oss/valency-connectors#claude-code) in user scope. Restart Claude Code after authorization.

```bash
python -m pip install -r requirements-controller.txt
claude plugin marketplace add valency-oss/valency-connectors --scope user
claude plugin install valency@valency-claude-plugin --scope user
claude mcp login plugin:valency:valency
claude mcp list
```

### 3. Submit the baseline and agent trials

Run these commands **on the workstation**. They submit GPU jobs. The Valency check and B2 agent can incur Claude charges.

```bash
python -m scripts.check_valency
python -m scripts.trial --config configs/b0.yaml --arm B0 --tag baseline --runner hpc/slurm_runner.sh
python -m agent.loop --agent-config configs/agent_b2.yaml --runner hpc/slurm_runner.sh
python -m scripts.valency_trace --runs runs --arm B2 --out runs/valency_B2.md
```

Open `runs/valency_B2.md` to see which papers informed each change and how it scored against the previous model.

[Compare U-Net, U-Net++ and Attention U-Net](docs/workflow.md#run-b0-and-researcher-trials) · [Audit a proposal](docs/workflow.md#audit-one-proposal) · [Evaluate frozen models](HPC.md#4-finish-on-the-hpc)

## License

The project code is available under the [MIT License](LICENSE). Third-party fonts, datasets and pretrained weights retain their own licenses.
