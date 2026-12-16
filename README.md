# Agent: Become HUMAN

*Hypothesis-driven Understanding of Microstructures via Agentic literature Navigation.*

**Microscopy Hackathon 3 · Challenge 1.21 · DP800 steel phase segmentation**

Can a research agent use the literature to improve how we identify ferrite and martensite in SEM images of DP800 steel? Agent: Become HUMAN uses Valency MCP to find relevant papers, propose experiments and test hypotheses against validation results.

The B0–B3 workflow compares researcher-led and agent-guided experiments with models including U-Net, U-Net++ and Attention U-Net. Training is opt-in. The repository excludes datasets, trained weights, account settings and run history.

**For a workstation connected to a cluster, start with [HPC.md](HPC.md).** For a single GPU server, use the commands below from the extracted `dp800_agent` directory. The architecture comparison works independently of Claude and Valency.

## What the three models test

| Configuration name | Model | Question for the team |
|---|---|---|
| `Unet` | [U-Net](https://arxiv.org/abs/1505.04597) with ResNet-34 | How well does the shared baseline locate each phase? |
| `UnetPlusPlus` | [U-Net++](https://arxiv.org/abs/1807.10165) with nested skip connections | Does combining features across decoder depths improve boundaries and small islands? |
| `AttentionUnet` | [Attention U-Net](https://arxiv.org/abs/1804.03999) variant with four additive spatial gates | Can decoder context suppress false positives while preserving thin martensite regions? |

The implementations use the same encoder, two output logits, and a single segmentation loss. U-Net++ uses the SMP single-output decoder without auxiliary deep supervision. In `seg/attention.py`, each gate projects the skip and decoder features, aligns them spatially, adds them, and predicts a sigmoid weight for each location before skip fusion. This is a lightweight adaptation. Whether either variant helps on DP800 is an open experimental question.

Model construction is in `seg/model.py`. The two additional models are also available to the agent in `agent/schema.py`. For a matched comparison, only `model.arch` changes. Model size, runtime and memory can still differ.

## Prepare the server

Use Python 3.10–3.12 and a matching PyTorch and torchvision build for the host CUDA installation. Activate the environment before running the following commands. The attention decoder targets segmentation-models-pytorch 0.5.0, pinned in the requirements.

```bash
python -m pip install -r requirements.txt
python -m pip check
```

Use the **prepared challenge subset**. The [challenge folder](https://github.com/KalininGroup/2026_ML_for_Microscopy/tree/main/1.%20Data%20Analysis%20%26%20Reconstruction/1.21_Agent-Guided%20Model%20Design%20and%20Optimization%20for%20Phase%20Segmentation%20in%20Multiphase%20Steels) describes 143 training, 20 validation and 7 internal test pairs. The [original dataset](https://zenodo.org/records/11224127) and [associated paper](https://doi.org/10.1016/j.matdes.2024.113031) provide provenance. Preserve the source attribution.

1. Edit `configs/b0.yaml` to match the server directories. Defaults expect `data/dp800/{imagesTr,labelsTr,imagesTs,labelsTs}`. When training and validation share a pool, keep the supplied split manifest. When the organizers supply separate validation directories, uncomment `val_pool` and set their paths.
2. Check the class mapping. The prepared masks use 0 for ferrite, 1 for martensite and 255 for ignored pixels. Use grayscale class IDs. Image and mask stems must match. A trailing `_0000` on an image is stripped only if it resolves to a mask.
3. Choose **one** split command. The first takes a JSON object with `train`, `val` and `test` arrays of mask stems without file extensions. The second uses separate folders. Append `--groups groups.json` if a map from sample ID to original field ID is available. Without this map, audit related crops manually.

```bash
python -m scripts.make_split --config configs/b0.yaml --from-file prepared_split.json
# Alternatively, for three separate partitions
python -m scripts.make_split --config configs/b0.yaml --from-folders
```

Then run `python -m scripts.inspect_data --config configs/b0.yaml`. It checks training and validation masks and prints phase proportions. Inspect examples visually to confirm class identity. The split check rejects missing pairs, duplicate IDs, wrong counts, overlap and cross-partition groups when supplied. Its signature covers the manifest and label semantics. It cannot detect changed image bytes under an unchanged filename.

## Run the architecture comparison on the server

The following commands **start training** and are intended for an allocated GPU. Set the batch size and step budget once before B0. The supplied configuration uses three seeds, 3,000 optimizer steps per seed, batch size 8, 512-pixel crops at half input scale and random initialization to avoid downloads. The matched comparison runs nine fits. Reserve space for all seed checkpoints. If memory is tight, reduce the batch size for all three models before starting a fresh run.

```bash
export DP800_REQUIRE_CUDA=1
python -m scripts.compare_architectures --config configs/b0.yaml --runs runs
python -m scripts.report --runs runs --out report
python -m scripts.validation_panels --runs runs
```

The first command establishes B0 once and registers two preplanned B1 trials, `unetpp` and `attention_unet`. These count toward the researcher-led budget if the team adopts them. Use a separate `--runs architecture_pilot` directory for an exploratory comparison outside B1. Add `--resume` to collect a staged job or continue an interrupted comparison. Keep one controller per arm. Once you stage or dispatch a run, the controller requires `--stage` or `--runner` on subsequent submissions.

Open `report/architecture_trials.csv` for every variant, including rejected trials. It includes validation mIoU, seed variation, martensite IoU, phase-fraction MAE, time, parameter count and peak allocated GPU memory. The optional panels place all three predictions and error maps beside the same validation field in `runs/architecture_panels/seed_0/`. Choose a different trained seed with `--seed`. No test data are needed for these comparisons.

## Run the research comparison

| Arm | Decision process |
|---|---|
| B0 | Shared U-Net baseline |
| B1 | Team-selected trials with rationale and effort logs |
| B2 | One Claude model for diagnosis, Valency literature and resource searches, and proposal |
| B3 | The same Valency workflow with separate model choices for each task |
| B2-noLit | The same weight inventory and model as B2 with literature and resource discovery disabled |

B2, B3 and B2-noLit start independently from B0. Avoid copying B1 results into agent prompts. If you skip the architecture comparison, first run `python -m scripts.trial --config configs/b0.yaml --arm B0 --tag baseline`. For an additional human-selected trial, use a unique tag and record the actual rationale and time.

```bash
python -m scripts.trial --config configs/b0.yaml --arm B1 --tag loss01 --set loss.name=ce_dice --note "Test an overlap term for missed islands"
python -m scripts.log_effort --arm B1 --phase setup --minutes 10 --what "Configured the experiment environment"
python -m scripts.log_effort --arm B1 --minutes 15 --what "Reviewed validation errors and evaluated a loss change"
```

Replace the example entries with measured minutes for each arm. Use `--phase setup` for one-time work. The default `research` covers recurring work. Record measured zeroes explicitly. Missing logs stay blank. With the default three iterations per agent, plan a third human trial after the two architecture variants or set all three agents to two iterations before starting. Keep access to the same literature available to B1. Retain unsuccessful trials.

On the connected controller, set up [Claude Code and the Valency plugin](https://github.com/valency-oss/valency-connectors#claude-code) in user scope. The CLI starts from a temporary directory, so project-only sign-in may be insufficient. Check the server prefix in the agent YAML files. The following commands invoke an external service and can consume credits. The literature check expects a successful tool response and a matching title and paper identifier.

```bash
python -m scripts.check_valency
python -m agent.loop --agent-config configs/agent_b2.yaml
python -m agent.loop --agent-config configs/agent_b3.yaml
python -m agent.loop --agent-config configs/agent_b2_nolit.yaml
```

### Valency route finding for synthetic training data

This is **line 2** of the study and runs separately from the agent loop (line 1). `configs/agent_synth.yaml` sets `data_only: true`, so the B0 training recipe is fixed and the agent can change only the training data. Start it like any arm, e.g. `python -m agent.loop --agent-config configs/agent_synth.yaml --runner ...`, in a runs directory that holds the shared B0 baseline.

In literature arms with `allow_synthetic: true`, Valency route finding is its own step. Every `synth_route_every` iterations (default 5), the controller asks the literature model to search Valency for the published method that best simulates dual-phase ferrite/martensite SEM micrographs. Each verified paper becomes a synthesis-route card (S1, S2, ...) with a concrete recipe for the generator in `seg/synth.py`. The cards are saved to `<runs>/<arm>/synth_route.json`, the history to `synth_route.jsonl`, and the ledger records them as `kind: synth_route`. The agent may then set the `synthetic` key, which adds procedural micrographs with exact masks to training only. Such a proposal must cite at least one S card, so every trial records the paper its generator follows. External open datasets work the same way through `allow_external_data` and `extra_data`. See CHANGES.md.

Use those last three commands as written only if the controller also has a training GPU. For remote training append the runner flag in [HPC.md](HPC.md). The default pilot allows three iterations per agent arm. Adjust the common budget before starting. The CLI limit is USD 3 per invocation and the estimated guard is USD 60 per arm. Unknown bills after a timeout and provider-side overruns remain possible. Review spend before resuming.

The agent sends configuration, validation diagnostics including sample IDs, and research queries to the configured services. Use approved, non-sensitive IDs. It does not send SEM images. B2/B3 stop if evidence cannot be verified. Cards and tool-result hashes establish retrieval, while the scientific interpretation still needs review. See `runs/<arm>/evidence.jsonl`, `history.jsonl` and the controller ledger.

### Current setup: one open line, grounded in Valency (2026-12-16)

The two lines are now merged. Line 1's best recipe (`configs/line1_best.yaml`, runs5 B2 it26: MicroNet encoder weights, CE+Lovasz, flip/rotate TTA, dataset normalisation, lr 6e-4) is the starting point. From there the agent may change anything the workflow offers: the recipe and architecture, open external datasets, newly discovered weights, full-text values, and synthetic data from Valency route finding with figure reading. Every change still has to be grounded in Valency. Each changed parameter names its source (a Valency card ID, `dp800_stats` or `assumption`), at least one must be a card, and values that could only be assumed go back to Valency as open questions. `python -m scripts.valency_trace --runs <runs>` shows which papers drove which decision.

- `configs/agent_synth_all.yaml`: Claude (Opus, Sonnet for full text and figures), $150 cap.
- `configs/agent_all_llm3.yaml`: the same with the free HU llm3 model, which also reads the figures. It runs continuously.
- `configs/agent_synth_l1.yaml`: the earlier data-only line 2 on the line 1 recipe (synthetic data only), kept for reference.

## How Valency guides an experiment

1. The agent diagnoses validation errors using the current model, measured changes, earlier hypotheses and cited papers from its own history. It can revisit a failed hypothesis or investigate a new error pattern.
2. B2 and B3 must retrieve papers through Valency and cite at least one current verified paper in each proposal. A card records the reported reading level, method, finding, limitation and suggested change. Title and identifier matching confirms retrieval. Check the paper before treating the model's interpretation as fact.
3. A second Valency search uses filtered and unfiltered queries, similar papers, citations and author comments. The controller checks dataset links against the matching tool record, retrieved arXiv or publisher material, or an explicit DataCite relationship. Resource IDs, paper IDs, source hashes and separate paper and dataset titles appear in `runs/<arm>/resources.json`. A URL written only by the model cannot authorize a download.
4. The proposal commits to a hypothesis, expected effect and one target metric before dispatch. The worker only receives the configuration and experiment identity. Validation measures mIoU, fraction MAE in percentage points, small-island recall and boundary error. The decision records how the target changed and separately whether the candidate qualified for selection. Failed jobs leave the hypothesis untested.
5. The next iteration uses these observations, including rejected ideas. Each agent keeps its own `evidence.jsonl`, `history.jsonl` and resumable proposal. No test images or test metrics enter this process.

## Pretrained weights and resource discovery

**Matched comparison.** Keep `weight_policy: fixed` in all three agent files. The default B0 inventory is empty, so all arms start with random initialization. To permit pretrained candidates, prepare the files and run the [worker inventory check](HPC.md#optional-offline-encoder-inventory) **before B0**. Copy that config to the controller. All arms can choose from the same exact files, including B2-noLit. B2 and B3 can still search Valency and cache discoveries for future runs.

**Separate exploration.** Use a fresh run directory, its own B0 and `weight_policy: discovery` with B2 or B3 to make newly discovered weights eligible during the loop. Each new pair requires a matching fetched resource ID, a verified hash and a paper citation. This mode combines literature and resource access. Keep it separate from the B2-noLit comparison.

ResNet-34 and ResNet-50 support local ImageNet, MicroNet and ImageNet-to-MicroNet checkpoints. The controller validates the complete encoder and weight pair, including inherited choices. The worker verifies file bytes and validates the tensor keys and shapes before training. Compute nodes never download missing weights.

The agent fetches eligible weights only when fetching is enabled. With `--stage` or `--runner`, a separate `--fetch-runner` or YAML `fetch_runner` is required for downloads. Otherwise the resource search collects metadata. Dataset downloads require `fetch_datasets: true`. External data never enter the DP800 split. The transfer cap is per fetch invocation across files and includes weights. Completed downloads have a `SOURCE.json` record and checksums. Review the source and terms for each planned use.

For manual discovery run the first command on the controller. Inspect the results, then copy `literature_data/sources.json` to the same relative path on the worker before optionally downloading eligible sources.

```bash
python -m scripts.find_data --search --follow --out literature_data          # controller (needs Claude Code + Valency)
python -m scripts.find_data --download data/external --out literature_data   # worker login node
```

## Continuous runs and attribution

For continuous experiments set the same high `iterations` limit in each agent YAML and set `max_total_usd` per arm. To stop after a round, create `runs/<arm>/STOP`. The current proposal finishes before the controller records the stop. To continue before final handoff, remove the marker and repeat the original command with `--resume`. Compare a completed literature arm with B2-noLit using the automatic reports or run the standalone command.

```bash
python -m scripts.attribution --runs runs --arm B2 --control B2-noLit
```

The attribution table identifies papers, cited resources and complete configurations also evaluated by the control. It distinguishes missing control results from attempted alternatives. Unique settings describe search coverage. Causal claims require more evidence. For an estimate of the literature effect, compare B2 with B2-noLit at matched cost and trial counts using the fixed inventory.

## Full-text settings from Valency papers

Valency returns abstracts. With `fulltext: true` (B2 and B3), each iteration reads the open-access text of the first `fulltext_max_papers` verified papers (`agent/fulltext.py`). The PDF comes from arXiv or from Semantic Scholar's `openAccessPdf` (set `S2_API_KEY` for a higher rate limit). PyMuPDF extracts the pages, the methods, experiments and tables pages are kept, and the `fulltext` model lists the settings and results the authors state: optimizer, learning rate and schedule, batch size, steps or epochs, loss and weights, input size and scale, augmentation, encoder and pretraining, data split and reported metrics, plus data and code links. Every value carries its page and a verbatim quote; values whose quote is not found on a page are dropped. Results are cached per paper in `fulltext_cache` and attached to the evidence card as `full_text`, so the proposal can cite a concrete value with its page.

## Self-hosted model server (HU llm3)

By default every agent call goes to Anthropic's Claude models through Claude Code and is billed to the signed-in Claude account. The agent can instead use any server that speaks the Anthropic Messages API. Claude Code stays the client, so the Valency MCP tools, `--allowedTools` restrictions and evidence verification work unchanged.

**HU llm3.** Humboldt-Universität zu Berlin runs a large language model server for its members, called `llm3`, at `https://llm3-compute.cms.hu-berlin.de`. It offers an OpenAI-compatible API (`/v1/chat/completions`, `/v1/models`) and an Anthropic-compatible API (`/v1/messages`), including tool calls. The model name is `llm3`. No API key is needed (send `none`), but the server is only reachable from the HU network: on campus, through the HU VPN, or through a machine on the HU network (for example a Tailscale route via an HU host). Outside these networks, use Claude. Check access with:

```bash
curl https://llm3-compute.cms.hu-berlin.de/v1/models
```

**Enable it.** `configs/agent_b2_llm3.yaml` is a ready example. The relevant keys are:

```yaml
models: {diagnose: llm3, literature: llm3, fulltext: llm3, propose: llm3}
model_endpoint: {base_url: "https://llm3-compute.cms.hu-berlin.de", token: none, free: true}
```

`model_endpoint` sets `ANTHROPIC_BASE_URL` and `ANTHROPIC_AUTH_TOKEN` for the Claude Code subprocess only. `token_env: NAME` reads a token from an environment variable instead of `token`. With `free: true` the ledger records a cost of 0 and no per-call `--max-budget-usd` is passed, because Claude Code would otherwise price unknown models at Anthropic rates. Token counts are still recorded.

**Fall back to Claude.** Remove `model_endpoint` and set the models back to Claude aliases (`opus`, `sonnet`, `haiku`), as in `configs/agent_b2.yaml`. A run directory keeps the models it started with: the protocol check refuses a resume with different models, so start a fresh run directory when switching.

**Comparisons.** Results from llm3 and from Claude are different experiments. Keep the same backend for an arm and its no-literature control.

## Freeze decisions and evaluate once

Each seed keeps the checkpoint with the highest validation mIoU. The supplied B0 config requires a gain greater than 0.003 in mean validation mIoU over the incumbent. Martensite fraction MAE can increase by at most 0.25 percentage points versus **both** the incumbent and B0. This prevents a series of small accepted increases from accumulating. Set `selection.accept_margin` and `selection.max_frac_mae_increase_pp` before B0. The latter can be set to `null` to use only mIoU. These are selection rules. Statistical significance requires a separate analysis.

Validation and test scores use the original mask resolution. Probabilities are resized before classification. Ignored pixels are excluded. Report signed martensite area bias and mean absolute error in percentage points alongside per-phase precision, recall and IoU.

Only after all planned decisions are final, run the following on the host with the saved weights. Include only completed arms. With separate HPC and controller folders, first hand over the ledger as described in [HPC.md](HPC.md).

```bash
python -m scripts.final_eval --runs runs --arms B0 B1 B2 B3 B2-noLit
python -m scripts.report --runs runs --out report
```

Test access is logged before reading the images. A completed evaluation is skipped on repetition. An interrupted attempt requires investigation before an explicit, recorded `--force` override. The evaluator loads saved checkpoints and reuses B0 results when an arm retained the baseline. A selected model and its reported validation and test metrics share the same source tag.

The report includes `experiments.csv` with hypotheses, references, expected and observed effects, measured changes and decisions. `progress.png` tracks selected validation mIoU by trial, recorded GPU hours and LLM spend. Research minutes saved versus B1 appear only where both arms have effort logs. After final evaluation the report copies a matching field from the existing prediction panels, without accessing the raw test set again.

Deliver the report directory, `runs/<arm>/final_test/`, selected configurations, weights, code, environment versions, references and the experiment ledger. The seven internal fields support a limited comparison. Avoid generalization claims across materials or imaging conditions.
