# DP800 phase segmentation for challenge 1.21

This package compares U-Net, U-Net++ and Attention U-Net on ferrite and martensite in SEM images. It also provides the B0–B3 research workflow with Valency MCP. All training is opt-in. The archive has no dataset, trained weights, account settings or run history.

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

The first command establishes B0 once and registers two preplanned B1 trials, `unetpp` and `attention_unet`. These count toward the researcher-led budget if the team adopts them. Use a separate `--runs architecture_pilot` directory for an exploratory comparison outside B1. Add `--resume` to collect a staged job or continue an interrupted comparison. Keep one controller per run directory.

Open `report/architecture_trials.csv` for every variant, including rejected trials. It includes validation mIoU, seed variation, martensite IoU, phase-fraction MAE, time, parameter count and peak allocated GPU memory. The optional panels place all three predictions and error maps beside the same validation field in `runs/architecture_panels/seed_0/`. Choose a different trained seed with `--seed`. No test data are needed for these comparisons.

## Run the research comparison

| Arm | Decision process |
|---|---|
| B0 | Shared U-Net baseline |
| B1 | Team-selected trials with rationale and effort logs |
| B2 | One Claude model for diagnosis, literature retrieval and proposal |
| B3 | Fixed task-based model choices for diagnosis, literature retrieval and proposal |
| B2-noLit | B2 diagnosis and proposal without the literature search |

B2, B3 and B2-noLit start independently from B0. Avoid copying B1 results into agent prompts. If you skip the architecture comparison, first run `python -m scripts.trial --config configs/b0.yaml --arm B0 --tag baseline`. For an additional human-selected trial, use a unique tag and record the actual rationale and time.

```bash
python -m scripts.trial --config configs/b0.yaml --arm B1 --tag loss01 --set loss.name=ce_dice --note "Test an overlap term for missed islands"
python -m scripts.log_effort --arm B1 --minutes 15 --what "Reviewed validation errors and evaluated a loss change"
```

The effort command above is an example. Replace the entries with measured minutes for each arm. Log setup separately. Keep training budgets and literature access comparable, and include unsuccessful trials.

On the connected controller, set up [Claude Code and the Valency plugin](https://github.com/valency-oss/valency-connectors#claude-code) in user scope. The CLI starts from a temporary directory, so project-only sign-in may be insufficient. Check the server prefix in the agent YAML files. The following commands invoke an external service and can consume credits. The literature check expects a successful tool response and a matching title and paper identifier.

```bash
python -m scripts.check_valency
python -m agent.loop --agent-config configs/agent_b2.yaml
python -m agent.loop --agent-config configs/agent_b3.yaml
python -m agent.loop --agent-config configs/agent_b2_nolit.yaml
```

Use those last three commands as written only if the controller also has a training GPU. For remote training append the runner flag in [HPC.md](HPC.md). The default pilot allows three iterations per agent arm. Adjust the common budget before starting. The CLI limit is USD 3 per invocation and the estimated guard is USD 60 per arm. Unknown bills after a timeout and provider-side overruns remain possible. Review spend before resuming.

The agent sends configuration, validation diagnostics including sample IDs, and research queries to the configured services. Use approved, non-sensitive IDs. It does not send SEM images. B2/B3 stop if evidence cannot be verified. Cards and tool-result hashes establish retrieval, while the scientific interpretation still needs review. See `runs/<arm>/evidence.jsonl`, `history.jsonl` and the controller ledger.

## Data and pretrained weights through Valency

The literature arms (B2, B3) also search Valency for data and weights in every iteration (`resources: true` in the agent YAML). The step is implemented in `agent/resources.py` and `scripts/find_data.py`.

1. **Valency search.** After the literature step, the agent runs a second Valency call with a materials-science filter (`category=cond-mat.mtrl-sci`) and the papers citing the DP800 dataset paper. The queries combine the current diagnosis with data-oriented defaults. Only papers whose title and identifier match a live Valency response are kept, including OpenAlex IDs from the citation graph.
2. **Link following** (no LLM). For each new paper the step reads the arXiv metadata and HTML full text, or the publisher page for a DOI, and collects GitHub, Zenodo, Figshare, Kaggle, NIST, Mendeley and Hugging Face links. GitHub, Zenodo and Figshare entries are resolved through their public APIs to a license, a size and a file list. General tool repositories such as PyTorch or LaTeXML are skipped.
3. **Fetch.** Sources with an open license (CC-BY, CC0, MIT, BSD, Apache, GPL) are downloaded into `resource_dir` (default `data/external`) on the machine that trains, up to `resource_max_gb`. On a remote worker set `fetch_runner` (or `--fetch-runner`), for example `hpc/icesheet/jump_fetch.cmd`, which downloads on the worker's login node because compute nodes are often offline. Sources without a license or behind a login, such as Kaggle, are recorded but never fetched. Each download gets a `SOURCE.json` with the Valency paper ID, URL and license.
4. **Use.** Every resource gets a stable ID (`R1`, `R2`, ...) in `runs/<arm>/resources.json`. The propose step sees the list and may use a fetched resource by citing its R ID together with a literature card. The NASA MicroNet repository is recognised, and its ResNet-34/50 encoder weights are fetched into `data/external/microscopynet/`, so `model.encoder_weights: micronet` or `image-micronet` becomes a valid change. External datasets are listed for provenance; their label sets differ from ferrite/martensite, so they are not added to training.

`allow_pretrained_changes: true` is required for any weight change. ImageNet weights must be cached on the worker as well (`HF_HOME` and `TORCH_HOME` in `hpc/icesheet/worker_env.sh`). B2-noLit has no Valency access and therefore no Valency-sourced resources.

The same stages can be run by hand:

```bash
python -m scripts.find_data --search --follow --out literature_data          # controller (needs Claude Code + Valency)
python -m scripts.find_data --download data/external --out literature_data   # worker login node
```

## Continuous runs and attribution

An agent arm can run open-ended: set a large `iterations` and a `max_total_usd` cap in its YAML. Each round repeats diagnosis, the Valency literature and resource steps, a proposal, training and the acceptance test. To stop after the current round, create `runs/<arm>/STOP`; restart later with `--resume`. Run a no-literature control (B2-noLit) next to it, then measure what Valency contributed:

```bash
python -m scripts.attribution --runs runs --arm B2 --control B2-noLit
```

A gain counts as Valency-specific only when the control never reached the same setting or the change used a resource found through Valency.

## Freeze decisions and evaluate once

The best checkpoint for each seed uses validation mIoU. Across trials the candidate must improve mean validation mIoU by more than `selection.accept_margin` (0.003 by default). This is a selection rule, not a significance test. All validation and test scores use the original mask resolution. Probabilities are resized before classification. Ignored pixels are excluded. Report signed martensite area bias and mean absolute error in percentage points alongside per-phase precision, recall and IoU.

Only after all planned decisions are final, run the following on the host with the saved weights. Include only completed arms. With separate HPC and controller folders, first hand over the ledger as described in [HPC.md](HPC.md).

```bash
python -m scripts.final_eval --runs runs --arms B0 B1 B2 B3 B2-noLit
python -m scripts.report --runs runs --out report
```

Test access is logged before reading the images. A completed evaluation is skipped on repetition. An interrupted attempt requires investigation before an explicit, recorded `--force` override. The evaluator loads saved checkpoints and reuses B0 results when an arm retained the baseline. A selected model and its reported validation and test metrics share the same source tag.

Deliver `report/report.md`, the CSV files and plot, `runs/<arm>/final_test/`, selected configurations, weights, code, environment versions, references and the experiment ledger. The seven internal fields support a limited comparison. Avoid generalization claims across materials or imaging conditions.
