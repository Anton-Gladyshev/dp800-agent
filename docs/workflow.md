# DP800 experiment workflow

[Project and quick start](../README.md) · [Two-page quickstart](quickstart.md) · [HPC guide](../HPC.md) · [Transfer notes](../CHANGES.md) · [Test results](results.md) · [Video walkthrough](media/become-human.mp4)

[Combined search](#run-the-combined-search) · [Matched comparison](#plan-a-matched-comparison) · [Data and weights](#check-the-data-and-weights) · [B0 and B1](#run-b0-and-researcher-trials) · [Agents](#run-the-agent-arms) · [Evidence](#audit-one-proposal) · [Self-hosted Qwen3.6-27B](#self-hosted-qwen36-27b) · [Resources](#explore-resources-separately) · [Synthetic data](#study-synthetic-training-data) · [Validation](#read-the-validation-results) · [Final test](#freeze-decisions-and-evaluate-once)

From the repository root, run `python -m scripts.configure` to [choose a machine role](../HPC.md#1-choose-a-setup). Run `python -m scripts.configure --check` on each machine to validate the local settings offline. The controller and worker load their own profiles automatically.

The examples below show the underlying commands. For Slurm, add `--runner hpc/slurm_runner.sh` to training submissions and agent loops. For manual handoff use `--stage`. Keep the same runner flags on resume. Run data checks, validation panels and final evaluation on the worker.

## Run the combined search

The current B2 study combines model design with training-data experiments. Each proposal can change up to three [configuration keys](../agent/schema.py), including architecture, training or inference settings, discovered weights, open datasets and synthetic data. Validation and test stay on the original DP800 split. Use the [matched comparison](#plan-a-matched-comparison) to study the effect of literature access under a fixed weight inventory.

Choose **one** profile. Both allow up to 1,000 iterations. Set a smaller limit before starting a pilot.

| Profile | Model choices | Run directory and limits |
|---|---|---|
| [Claude](../configs/agent_synth_all.yaml) | Opus for diagnosis, Valency searches and proposals. Sonnet for full text and figures. | `runs_synth_all` · USD 3 per invocation, USD 150 estimated total |
| [Self-hosted Qwen3.6-27B](../configs/agent_all_llm3.yaml) | Qwen3.6-27B for every step, including figures. [Set the model URL](#self-hosted-qwen36-27b) on the controller. | `runs_all_llm3` · Zero recorded spend, so the USD setting does not stop the run |

### Prepare the shared starting recipe

Each profile needs its **own B0** trained from [the saved line 1 recipe](../configs/line1_best.yaml). This U-Net uses a ResNet-34 encoder pretrained on ImageNet then MicroNet, full-scale input, dataset normalization, combined cross-entropy and Lovász loss, a learning rate of 0.0006 and flip/rotation test-time augmentation.

1. Align the paths and label mapping in `configs/line1_best.yaml` with the [prepared data](#check-the-data-and-weights). Keep the pinned inventory intact. If you have no `data/split.json` yet, run `python -m scripts.make_split --config configs/line1_best.yaml --from-file prepared_split.json` on the worker. For separate machines, copy the configuration and split to the controller.
2. Obtain the trusted checkpoint separately. Its default worker path is `data/external/microscopynet/resnet34_pretrained_imagenet-microscopynet_v1.0.pth.tar`. Verify it **before training**. Resource discovery starts only after B0 succeeds.
3. Configure [Claude Code and Valency](#run-the-agent-arms) on the controller. Check service permissions for paper text, figure crops and validation diagnostics. For independent runs, set separate `fulltext_cache` and `figure_cache` directories per profile. Both default caches are shared by paper ID.

```bash
python -m scripts.inspect_data --config configs/line1_best.yaml
python -m scripts.check_weights --check-config configs/line1_best.yaml
```

### Start a fresh run

The following pairs **train models, invoke external services and enable downloads**. For Slurm, add `--runner hpc/slurm_runner.sh` to both commands in the chosen pair. The agent also requires a fetch runner with either `--runner` or `--stage` because both profiles use `weight_policy: discovery`. With the [SSH or shared Slurm setup](../HPC.md), append `--fetch-runner hpc/apptainer/jump_fetch.sh` to the agent command. Local execution uses the built-in fetcher. The download allowance is 8 GB per fetch, shared across weights and datasets.

**Claude**

```bash
python -m scripts.trial --config configs/line1_best.yaml --runs runs_synth_all --arm B0 --tag baseline
python -m agent.loop --agent-config configs/agent_synth_all.yaml
```

**Self-hosted Qwen3.6-27B** · [Configure `DP800_MODEL_URL`](#self-hosted-qwen36-27b) first.

```bash
python -m scripts.trial --config configs/line1_best.yaml --runs runs_all_llm3 --arm B0 --tag baseline
python -m agent.loop --agent-config configs/agent_all_llm3.yaml
```

### Follow the evidence and stop

The [controller](../agent/loop.py) searches Valency for papers and resources each iteration. It prioritizes up to two open questions in the next paper search. A separate search for synthesis methods runs on iterations **1, 4, 7, …** after successful refreshes. Only the earlier [data-only profiles](#study-synthetic-training-data) use open questions to trigger an early synthesis search.

The controller attempts full-text extraction for up to three papers per round and figure reading for up to three synthesis papers per refresh. [Audit the source of each change](#audit-one-proposal) and review [resource eligibility](#explore-resources-separately). Use this trace for Claude, replacing both directory names with `runs_all_llm3` for Qwen3.6-27B.

```bash
python -m scripts.valency_trace --runs runs_synth_all --arm B2 --out runs_synth_all/valency_B2.md
```

To finish after the current proposal, create `runs_synth_all/B2/STOP` or `runs_all_llm3/B2/STOP`. Remove the marker and repeat the original agent command with `--resume` to continue before final evaluation.

## Plan a matched comparison

The controlled pilot uses its own `runs` directory and the original **B0**. Keep histories independent and B1 results out of the agent prompts.

| Arm | Who chooses the next experiment? | Supplied settings |
|---|---|---|
| B0 | The team fixes one reference recipe. | [U-Net with ResNet-34](../configs/b0.yaml), random initialization |
| B1 | Researchers choose changes and record rationale, references and time. | Two optional architecture trials, plus manual trials |
| B2 | The agent diagnoses errors, searches Valency and proposes a change. | [Opus for diagnosis, searches and proposal, Sonnet for full text](../configs/agent_b2.yaml) |
| B2-noLit | The agent diagnoses and proposes without paper or resource searches. | [Opus for both steps](../configs/agent_b2_nolit.yaml) |
| B3 | The agent follows the B2 process with a different model mix. | [Sonnet for diagnosis, Haiku for searches and full text, Opus for proposals](../configs/agent_b3.yaml) |

**For a strict single-model B2**, set `models.fulltext` to `opus` before starting. Keep the separate top-level `fulltext: true`. For independent extractions and costs, give each literature arm its own `fulltext_cache` directory, such as `runs/B2/paper_cards` and `runs/B3/paper_cards`. The shipped cache is shared across models and keyed by paper. It can also retain failed full-text lookups.

Before B0, agree on the split, budget, seeds, eligibility of pretrained weights and [selection rules](#read-the-validation-results). The supplied budget is 3,000 optimizer steps per seed, validation every 500 steps, batch size 8 and seeds 0, 1 and 2. B0 uses 512-pixel crops at half scale. If memory is tight, lower the common batch size before launching B0.

Match the default three agent iterations with three B1 trials, or set all agents to two iterations for a two-trial B1. Give B1 comparable literature access. Report attempts, completed fits, GPU time, research time and spend separately. Failed jobs and invalid proposals can leave unequal fit counts.

## Check the data and weights

Use the prepared challenge subset described in the [quick start](../README.md) and preserve attribution to the [source dataset](https://zenodo.org/records/11224127) and [paper](https://doi.org/10.1016/j.matdes.2024.113031). Check the following before training.

- **Split.** Import the supplied 143 training, 20 validation and 7 test IDs. Each ID is a mask stem. Append `--groups groups.json` to `scripts.make_split` when you have a JSON map from every sample ID to its original field ID. Otherwise audit related crops manually. Reserve `--random` for separate exploratory work.
- **Pairs.** Images and grayscale masks must match in size and stem. An image suffix `_0000` is stripped only when it resolves unambiguously to a mask. Run `scripts.inspect_data` with the chosen baseline and visually check ferrite (0), martensite (1) and ignored pixels (255) on training and validation examples.
- **Identity.** The [data signature](../seg/signature.py) covers the split, class order and label mapping. Keep a versioned copy of the input files because replacing pixels under existing filenames leaves the signature unchanged. Split preparation checks test filenames only.

Keep `weight_policy: fixed` for the matched comparison. An empty `weight_inventory` leaves random initialization as the only option. To allow pretrained candidates, place trusted local files on the worker and run the [offline inventory check](../HPC.md#optional-offline-encoder-inventory) **before B0**. Copy the resulting configuration and split to the controller.

```bash
python -m scripts.check_weights --update-config configs/b0.yaml
python -m scripts.check_weights --check-config configs/b0.yaml
```

The [inventory](../seg/weights.py) supports ResNet-34 and ResNet-50 with ImageNet, MicroNet or ImageNet followed by MicroNet. The worker checks SHA-256 digests, tensor keys and shapes locally. All arms, including B2-noLit, can use the approved files. B0 keeps `encoder_weights: none` unless explicitly changed.

## Run B0 and researcher trials

For B0 alone, run this once. Skip it if you use the architecture comparison below.

```bash
export DP800_REQUIRE_CUDA=1
python -m scripts.trial --config configs/b0.yaml --runs runs --arm B0 --tag baseline
```

The [architecture comparison](../scripts/compare_architectures.py) creates or reuses B0 and adds two B1 trials. Across all three architectures this gives nine fits. For a pilot outside the B1 budget, use a separate `--runs architecture_pilot` throughout.

```bash
python -m scripts.compare_architectures --config configs/b0.yaml --runs runs
python -m scripts.validation_panels --runs runs --seed 0 --limit 3
```

| Trial | What changes relative to [U-Net](https://arxiv.org/abs/1505.04597)? | What to inspect |
|---|---|---|
| `unetpp` | [U-Net++](https://arxiv.org/abs/1807.10165) uses nested skips and the single-output SMP decoder without auxiliary deep supervision. | Boundaries and small islands |
| `attention_unet` | The [Attention U-Net](https://arxiv.org/abs/1804.03999) variant uses [four spatial gates](../seg/attention.py) conditioned on decoder features before skip fusion. | False positives and missed thin regions |

Only `model.arch` changes. Model size, runtime and peak GPU memory can differ. The panels command runs where the checkpoints live. It places predictions and error maps for matching validation fields in `runs/architecture_panels/seed_0/`.

For another B1 trial, choose a unique tag and record the reason. The minutes below illustrate the format. Replace them with measured values and log each arm separately.

```bash
python -m scripts.trial --config configs/b0.yaml --runs runs --arm B1 --tag loss01 --set loss.name=ce_dice --note "Test an overlap term for missed islands"
python -m scripts.log_effort --runs runs --arm B1 --phase setup --minutes 10 --what "Configured the experiment environment"
python -m scripts.log_effort --runs runs --arm B1 --minutes 15 --what "Reviewed validation errors and evaluated a loss change"
```

The default phase is recurring research. Record measured zeroes explicitly. Missing logs stay blank.

## Run the agent arms

Configure [Claude Code and Valency](https://github.com/valency-oss/valency-connectors#claude-code) in user scope because the CLI runs in a temporary directory. Check `claude mcp list` and align the YAML `literature_tools` and check command's `--tools` with the server prefix. Set `runs` and `base_config` in each agent YAML. The loop reads these paths directly.

**These calls can incur charges.** The standalone check defaults to Haiku with a USD 1 allowance and ignores the agent YAML, including any self-hosted endpoint. The standard Claude pilots request up to USD 3 per invocation with a USD 60 estimated limit per arm. Check provider charges after timeouts or failures before resuming.

```bash
python -m scripts.check_valency
python -m agent.loop --agent-config configs/agent_b2.yaml
python -m agent.loop --agent-config configs/agent_b2_nolit.yaml
python -m agent.loop --agent-config configs/agent_b3.yaml
```

The controller sends configuration details, validation diagnostics including sample IDs, and research queries to the configured services. Use approved identifiers. The standard workflow keeps DP800 images on the worker. Full-text extraction sends selected paper passages and the optional figure step sends published figure crops.

Use one controller per arm. For longer runs, set the common `iterations` limit in advance and choose `max_total_usd` per arm. To stop B2 after the current proposal, create `runs/B2/STOP`. Remove that marker and repeat the original command with `--resume` to continue. A saved `pending.json` lets the controller collect the worker result without proposing the trial again. Use a fresh run directory and B0 if the split, budget, model choices or comparison protocol change.

### Audit one proposal

1. Read the hypotheses and target in `<runs>/<arm>/history.jsonl`. A proposal states a hypothesis, expected effect and one measured target. Up to two open questions can carry over to the next search.
2. Match the iteration and paper ID (such as `E1`) to `evidence.jsonl`. The controller checks the reported title and identifier against a successful Valency response. Inspect the cited method and limitations yourself to assess whether the paper supports the change.
3. With `fulltext: true`, the [reader](../agent/fulltext.py) attempts open-access PDFs for up to three verified papers by default through arXiv, Semantic Scholar or a PMC fallback. It retains extracted settings only when a supporting quote appears on a page. Check units, model variants and experimental context in the source.
4. Review [parameter sources](../agent/provenance.py) for each change, including individual synthetic settings. Permitted sources are an eligible card, `dp800_stats` or `assumption`. Literature proposals must cite a current paper or route card and ground at least one change in a card. B2-noLit retains diagnosis and excludes retrieval.
5. Compare the observed target change with the acceptance decision. A trial can recover more small islands and still miss the overall selection threshold. Failed jobs leave the hypothesis untested.

<a id="self-hosted-llm3"></a>

### Self-hosted Qwen3.6-27B

The full model name is `Qwen/Qwen3.6-27B`. Its API model ID is `Qwen/Qwen3.6-27B-FP8`. The checked-in profiles use `llm3` as the endpoint alias for compatibility.

The [combined search](../configs/agent_all_llm3.yaml) and [comparison pilot](../configs/agent_b2_llm3.yaml) use Claude Code with an Anthropic Messages-compatible server. Enter its base URL during controller setup. To override that setting for one shell session, export `DP800_MODEL_URL` before starting or resuming the agent. Replace the example URL with your own.

```bash
export DP800_MODEL_URL=https://model.example.org
```

In PowerShell use `$env:DP800_MODEL_URL = "https://model.example.org"`. Keep server addresses and credentials out of tracked files. Both profiles use these settings.

```yaml
models: {diagnose: llm3, literature: llm3, fulltext: llm3, propose: llm3}
model_endpoint: {base_url_env: DP800_MODEL_URL, token: none, free: true}
```

If authentication is required, replace `token: none` with `token_env: DP800_MODEL_TOKEN` and provide the token through the controller environment. With `free: true`, the ledger records zero spend and retains token counts. The CLI applies no per-call USD limit.

For a new pilot, prepare a separate run root with its own B0 and cache, then run `python -m agent.loop --agent-config configs/agent_b2_llm3.yaml` with your usual runner flags. Give B2-noLit the same endpoint and models. For an ongoing study, keep the same server, model names and run directories when you [migrate local settings](../HPC.md#migrate-an-existing-setup).

## Explore resources separately

The combined profiles already enable discovery and external data. Inspect `<runs>/<arm>/resources.json` for resource IDs (`R1`, etc.), separate paper and resource titles, source records and checksums. The [resolver](../scripts/find_data.py) checks links against retrieved material or an explicit DataCite relationship. Review origins, license terms and label semantics before use.

- **Cache only.** Default B2 and B3 can fetch eligible weights locally. Set `fetch_resources: false` for metadata only. Remote or staged submissions need a separate `--fetch-runner` or YAML `fetch_runner` for downloads. The 5 GB default transfer cap applies per fetch across files, including weights. Cached discoveries stay outside the fixed comparison inventory.
- **New weights.** Start a fresh B2 or B3 study with its own B0, `weight_policy: discovery`, pretrained changes, resources and worker fetching enabled. A new MicroNet pair requires a matching fetched resource citation and digest alongside the literature citation.
- **External data.** Enable `resources`, `fetch_resources`, `fetch_datasets` and `allow_external_data` together in a separate literature run. An `extra_data` proposal must cite the fetched open dataset and specify inventoried image and mask folders, label mapping and sampling fraction. External and synthetic crops together can account for at most 60% of training draws. Validation and test stay DP800.

For manual discovery, run the first command on the connected controller with Claude and Valency. Review the results and copy `literature_data/sources.json` to the same relative path on the worker before the optional second command on a download-enabled host.

```bash
python -m scripts.find_data --search --follow --out literature_data
python -m scripts.find_data --download data/external --out literature_data
```

## Study synthetic training data

The two earlier **line 2** configurations isolate synthetic training data with `data_only: true`. Each holds its training recipe fixed. Choose one pair below and begin with a clean run directory. Both use arm B2. They stop after 100 iterations or earlier on budget exhaustion or a `<runs>/B2/STOP` marker.

**Standard B0 recipe.** [The first configuration](../configs/agent_synth.yaml) has a USD 30 estimated budget.

```bash
python -m scripts.trial --config configs/b0.yaml --runs runs_synth --arm B0 --tag baseline
python -m agent.loop --agent-config configs/agent_synth.yaml
```

**Saved line 1 recipe.** [The second configuration](../configs/agent_synth_l1.yaml) has a USD 28 estimated budget and enables figure extraction. Align the paths in [its baseline](../configs/line1_best.yaml) with the prepared data. It requires the exact pinned ResNet-34 ImageNet-to-MicroNet file. Verify it first. This run's B0 is that recipe without synthetic data.

```bash
python -m scripts.check_weights --check-config configs/line1_best.yaml
python -m scripts.trial --config configs/line1_best.yaml --runs runs_synth_l1 --arm B0 --tag baseline
python -m agent.loop --agent-config configs/agent_synth_l1.yaml
```

Both configurations replace the standard paper search with a Valency search for synthesis methods on the first iteration, then **every three iterations or sooner when open questions arise**. A recoverable refresh failure can reuse prior verified cards. Check `<runs>/B2/synth_route.json` for active cards and `synth_route.jsonl` for their history. Proposals enabling the [generator](../seg/synth.py) must cite a route card such as `S1`.

The generator creates grain geometry, places martensite and renders the image with a known mask. If the training data change, recompute `synthetic_reference` with `seg.synth.train_statistics` using real training samples and their input scale. The [figure reader](../agent/figures.py) examines up to three route papers in the second configuration. Distinguish values quoted in the paper from estimates inferred from a micrograph.

## Read the validation results

The [17 December comparison](results.md#how-to-interpret-the-trial-ids) shows why the highest observed mIoU can differ from the selected model. Combined trial `it08` gained 0.033 percentage points on validation, below the 0.30-point threshold. The team reported 89.06% test mIoU for that exploratory trial. The [evaluator](../scripts/selection.py) follows the saved selection.

Each seed keeps its checkpoint with the highest validation mIoU. [Evaluation](../seg/metrics.py) uses native-resolution masks, resizes predicted probabilities before classification and excludes ignored pixels. IoU pools the confusion matrix across fields. Martensite area bias and mean absolute error (MAE) summarize per-field differences in percentage points. Small-island recall counts a reference island of at most 200 pixels as recovered when more than half of it is predicted as martensite.

The default [selection rule](../seg/decision.py) requires a mean validation mIoU gain **greater than 0.003** over the current selection. Fraction MAE may rise by **at most 0.25 percentage points** versus both B0 and the current selection. This limits cumulative drift. For mIoU-only selection, set `selection.max_frac_mae_increase_pp: null` before B0. These thresholds do not establish statistical significance.

Generate the report where Matplotlib and the ledger are available. Run the evidence trace and attribution commands on the controller.

```bash
python -m scripts.report --runs runs --out report
python -m scripts.valency_trace --runs runs --arm B2 --out runs/valency_B2.md
python -m scripts.attribution --runs runs --arm B2 --control B2-noLit
```

| Question | Where to look |
|---|---|
| Which models were selected? | `report/report.md` and `report/results.csv` |
| How did each architecture perform, including rejected trials? | `report/architecture_trials.csv` and `runs/architecture_panels/seed_0/` |
| Which evidence led to which prediction and observed effect? | `runs/valency_B2.md`, `report/experiments.csv` and `runs/ledger.jsonl` |
| What did the search cost? | `report/progress.png` and logged effort in the report |
| Which configurations did both arms test? | `runs/attribution_B2.md` |

Unique configurations show which options each arm explored. A single B2 versus B2-noLit comparison cannot establish a causal effect of literature access.

## Freeze decisions and evaluate once

Finish all trials and effort logs first. For Slurm, follow the [HPC handoff and final submission](../HPC.md#4-finish-on-the-hpc). For an existing GPU allocation, run the commands below where the saved checkpoints live. Include **only completed arms** and use the correct run root. For a combined or data-only study, substitute its directory in both commands, choose a distinct report directory and use `--arms B0 B2`.

```bash
python -m scripts.final_eval --runs runs --arms B0 B1 B2 B3 B2-noLit
python -m scripts.report --runs runs --out report
```

The evaluator logs access before reading test images, loads the selected checkpoints and reuses B0 results for arms that kept the baseline. A repeat skips completed evaluations. Investigate interrupted access before using the recorded `--force` override. The report can reuse saved prediction panels without reopening test images.

Archive the report, `<runs>/<arm>/final_test/`, selected configurations, checkpoints, ledger, citations, code revision and environment versions. Include per-phase precision, recall and IoU with fraction bias and MAE. The seven internal fields support a limited comparison within this dataset.
