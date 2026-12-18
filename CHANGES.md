# Agent: Become HUMAN · Transfer notes

## Portable cluster setup

Run `python -m scripts.configure` from the repository root to choose an SSH controller, worker, shared checkout or manual handoff. The setup saves site details in Git-ignored local profiles. Check each machine offline with `python -m scripts.configure --check`.

For ongoing studies, [migrate your existing settings](HPC.md#migrate-an-existing-setup) before changing launchers. Preserve the same run paths and model names. The [Slurm helper](HPC.md#2-configure-the-scheduler) applies the worker profile to builds, smoke checks, validation panels and final evaluation. Both self-hosted Qwen3.6-27B configurations read `DP800_MODEL_URL` from the controller.

## 2026-12-17 · DP800 test comparison and video

The [team’s HPC results](docs/results.md) cover ten candidates and seven held-out fields. Claude + Valency reached 89.06% test mIoU and Qwen3.6-27B + Valency reached 88.92% in the combined search. The report distinguishes the highest observed trials from the agent’s automatic selections. The [two-minute video](docs/media/become-human.mp4) follows Line 1 trial 20 and shows the later combined result.

## 2026-12-16 · CycleGAN style transfer for synthetic data

- The synthetic generator now has an optional style-transfer stage, following "Physics Informed Generative AI Enabling Labour Free Segmentation For Microscopy Analysis" (arXiv 2602.01710). An unpaired CycleGAN (`seg/style.py`) translates the procedural or real-patch renders into the look of our real DP800 SEM images, and the exact masks are kept. It uses a ResNet generator with 6 residual blocks, a 70x70 PatchGAN, LSGAN loss, cycle and identity loss weights of 10 and 5, and an image pool of 50. Domain A is `seg.synth` renders with default parameters. Domain B is the real images of the training split only.
- To train on a GPU, run `python -m scripts.train_style --config configs/line1_best.yaml --out data/external/style/cyclegan_<tag>.pt --steps 20000 --scale 0.5`. This saves the A->B generator, a JSON sidecar with the parameters and sha256, and synthetic | translated | mask triptychs every 2000 steps. `--cpu-smoke` runs a tiny test on the CPU.
- `synthetic.style` accepts `none` (the default) or `cyclegan`. With `style: none`, images and the RNG stream are byte-identical to before. With `cyclegan`, the weights come from `DP800_STYLE_WEIGHTS`, or from `synthetic.style_weights` relative to `DP800_RESOURCE_DIR` (default `style/cyclegan.pt`). A label-consistency guard then drops translated images whose Otsu bright-phase fraction differs from the mask fraction by more than `style_max_fraction_gap` (default 0.08), and prints how many it dropped. The geometry seed ignores the style keys, so the CycleGAN version translates exactly the same renders.
- The agent schema accepts `synthetic.style`. The line 2 prompts mention the stage and say it is available only when the weights file exists. Existing trial configs and protocol hashes are unchanged.

## 2026-12-16 · Combined search from the line 1 recipe

- The Claude line 1 runs (`runs5`, `runs5c`) ended with the best recipe saved in `configs/line1_best.yaml`.
- Both combined searches start from that recipe and track the source of each change and open questions for Valency. The Claude profile (`configs/agent_synth_all.yaml`) has a USD 150 estimated limit. The self-hosted profile (`configs/agent_all_llm3.yaml`) uses Qwen3.6-27B for every step, including figures. The Qwen3.6-27B line 1 runs (`runs4`, `runs4c`) were ongoing at the time of this update.
- The data-only study (`configs/agent_synth_l1.yaml`, `runs_synth_l1`) recorded validation mIoU of 0.8770, 0.8768 and 0.8766 over three rounds against a baseline of 0.8772. Synthetic data alone did not raise mIoU. Fraction MAE fell from 1.35 to 1.25 percentage points in round 2.

## 2026-12-16 · Every decision traceable to Valency

The project's aim is to show how literature found through the Valency MCP drives the agent's decisions. That is now built into the workflow:

- **Per-parameter provenance** (`agent/provenance.py`). A proposal must give a source for every changed key, and for every `synthetic` sub-parameter as `synthetic.<name>`. A source is a Valency-verified card ID from this iteration, `dp800_stats` (measured on our training set) or `assumption`. Literature arms must ground at least one parameter in a card, and proposals that break these rules are rejected before training. Each iteration records `provenance` and `valency_share` in the ledger.
- **Open questions back to Valency.** A proposal can list up to 2 literature questions for values it could only assume. They are put first in the next iteration's Valency queries. In line 2 they force a synthesis-route refresh that targets those numbers.
- **Usage report** (`scripts/valency_trace.py --runs <runs>`). Gives Valency calls per step, verified tool calls, papers and cost, plus one table row per iteration: the change, the cited Valency papers with DOIs, the source of each parameter, the questions sent back, and the result.
- **Open-access PDFs via PMC.** Publisher sites such as Cell/Elsevier answer scripted downloads with 403 even for open-access papers, and Semantic Scholar sometimes links only a landing page. Full-text and figure steps now fall back to the same open-licence PDF in the NIH PMC Open Access dataset, found through Europe PMC by DOI. A failed download is not cached, so it is retried later.

## 2026-12-16 · Structured replies, figure reading, line 2 on the line 1 recipe, HPC GPUs

Two ideas from the matextract book (https://matextract.pub, MIT licence), reimplemented here:

- **Schema-checked replies** (`agent/structured.py`). The propose step now has a JSON schema (`PROPOSE_SCHEMA`). Replies are parsed tolerantly (prose around the JSON, code fences, trailing commas, Python literals) and checked against the schema. Only lossless fixes are applied, such as `null` or `"E1"` to `["E1"]` for `evidence_ids`, or `"0.75"` to `0.75` in `changes`. Remaining problems are sent back to the model as a repair prompt: up to 2 retries on the free self-hosted endpoint and 1 on a billed model. Retries never follow a CLI or budget failure. Most invalid proposals in the Qwen3.6-27B runs had been `evidence_ids` in the wrong shape.
- **Figure reading for line 2** (`agent/figures.py`, `figure_extract: true`). For the first `figure_max_papers` synthesis-route cards, the open-access PDF is searched for figures whose captions describe a ferrite/martensite micrograph. Each figure is cropped together with its caption, and a vision model (`figure_model`, which can only Read the copied images) reports martensite fraction, island and grain size, the island-to-grain ratio, morphology and placement. A value marked "stated" keeps that label only if its quote occurs in the paper text; otherwise it becomes "estimated". Results are cached in `literature_cache/figure_cards/` and attached to S cards as `figure_data`.

Line 2 now trains on line 1's best recipe instead of B0 (`configs/line1_best.yaml`, runs5 B2 it26). Its B0 baseline in `runs_synth_l1` is that recipe without synthetic data. The earlier B0-recipe line 2 run (`runs_synth`, 6 iterations, no gain over B0) is kept for reference.

The [held GPU runner](HPC.md#optional-held-gpu-jobs) tries a free slot in a running `hold-*` job, an immediate GPU allocation and then the SSH worker. `DP800_HOLD_PRIORITY` and `DP800_HOLD_RESERVED` can reserve slots for a specific run.

## 2026-12-16 · External and synthetic training data (HPC login-node controller)

Two separate lines now run side by side and may be merged later:

- **Line 1, agent loop** (`configs/agent_b2.yaml`, B2-noLit as control): the agent changes the training recipe from Valency literature. It may also add open external datasets (`allow_external_data`).
- **Line 2, Valency-guided synthetic data** (`configs/agent_synth.yaml`, `data_only: true`): the B0 training recipe stays fixed and only the training data changes. Valency route finding picks how to simulate dual-phase micrographs, and the agent sets the `synthetic` generator from those cards. It shares the B0 baseline, so results compare directly with B0 and line 1.

Literature arms can now add data to TRAINING only. Validation and test stay DP800, and each switch is recorded as a `protocol_change` in the run ledger.

- `allow_external_data` (needs `fetch_datasets`): open-license datasets that Valency links to are downloaded, unpacked and described on the worker. The agent may add one or two with the `extra_data` key (image folder, mask folder, label map, crop fraction).
- Downloads now include GitHub release files and figshare collections on publisher subdomains. `mit-license` counts as open. `scripts/prepare_external.py` runs in the training container after each fetch. It rasterizes polygon annotation tables into 0/1 masks, converts colour masks to integer ids, and lists the mask values of every folder.
- `allow_synthetic` (line 2): Valency route finding is a dedicated step. Every `synth_route_every` iterations (default 5), the literature model searches Valency for the published method that best simulates dual-phase ferrite/martensite micrographs. The verified papers become synthesis-route cards S1, S2, … with a concrete recipe for our generator. They are stored in `<arm>/synth_route.json(l)` and in the ledger (`kind: synth_route`). The agent may then add procedural micrographs with exact masks through the `synthetic` key (`seg/synth.py`: Voronoi grains with log-normal size variation, martensite placed at random, along boundaries and triple junctions or in bands, procedural or real-texture rendering). A synthetic proposal must cite an S card, so each trial records which paper its generator follows. `synthetic_reference` in the agent YAML gives measured DP800 statistics.
- Without these keys the crop sampler and protocol are unchanged, so existing runs resume as before.

## 2026-12-15 · Valency-guided experiments and offline HPC execution

This update expanded Valency and DataCite search and added continuous runs and attribution. It changed the research history format and required a fresh run directory with the same code on the controller and worker.

- B2 and B3 keep mandatory Valency paper citations. The agent records method limitations and compares predicted effects with validation results. B2-noLit shares their fixed weight inventory.
- The default rule requires an mIoU gain above 0.003 and caps the increase in martensite fraction MAE at 0.25 percentage points versus B0 and the current selection. Confirm these pilot settings before B0.
- Resource links carry source evidence. Checked downloads use staged files, checksums and a transfer cap. Worker initialization uses pinned local tensors. New discoveries can enter an explicitly separate exploratory run.
- Direct and jump-host transfers share one SSH route through final handoff. The controller protects parallel ledger writes. A staged run cannot resume training on the controller by omitting the runner flags.
- The report includes measured hypothesis outcomes, research time versus B1, validation progress by GPU hours and LLM cost, and saved comparison panels after final evaluation.

See [HPC.md](HPC.md) for the transfer sequence and [README.md](README.md) for the study design.

## Earlier releases

This revision keeps the existing DP800 experiment design and adds a workstation-to-HPC workflow. Start from a fresh run directory. Earlier ledger files and scaled-mask scores are incompatible with this protocol.

- The matched comparison adds an explicit U-Net++ trial and an Attention U-Net with trainable gates on four ResNet-34 skip paths. Both are also available to the agent.
- All trials score the same native-resolution masks. Split validation checks counts, IDs, optional field groups, dimensions and label values. The prepared subset is supplied separately.
- A shared acceptance rule and model selector keep the reported validation score paired with the tested checkpoint. Every seed saves its weights. Final assessment uses those files directly.
- B2 and B2-noLit both diagnose errors. B2 and B3 require verified references from successful Valency responses. The comparison logs cited papers, attempted changes, cost and outcomes.
- The default configuration uses no downloaded weights and three pilot iterations per agent arm. Slurm templates and a scheduler-independent file handoff are included. Cluster account and environment details remain site-specific.
- The report includes all architecture candidates, per-phase metrics, phase-fraction errors and research costs. Generate optional validation panels using the [worker job](HPC.md#3-submit-from-the-controller).

The archive contains source, configuration, scripts, documentation and tests. It excludes data, credentials, weights, environment packages, caches, logs and benchmark results. No result here establishes that a particular architecture performs best on DP800.

## 2026-12-15: V100 workers, Windows controller and data discovery

- `scripts/find_data.py` adds a Valency-driven search for public data and pretrained weights: a materials-science filtered search and the citation graph of the dataset paper, then link following to GitHub and Zenodo, license checks and opt-in downloads of openly licensed sources only.
- The literature prompt asks for at least one `cond-mat.mtrl-sci` search per query and a citation lookup, so agent arms see more materials-science papers.
- `hpc/apptainer/` holds a CUDA 11.8 Apptainer definition for V100 nodes, its build job, a containerised worker environment, a training header with `--gres-flags=disable-binding`, and a jump-host runner that also works from Windows.
- HPC.md documents the Windows controller (`PYTHONUTF8=1`, Git Bash runner), CRLF pitfalls, parallel agent controllers and recovery from a cancelled job.

## 2026-12-15: data and weights as an agent step

- The resource step (`agent/resources.py`) runs in every iteration of the literature arms: Valency search with a materials filter and the citation graph, link following, open-license fetch on the worker, and R IDs the proposal can cite.
- MicroNet encoder weights load from a local copy (`seg/weights.py`, `DP800_MICRONET_DIR`), so offline compute nodes can use them; `model.encoder_weights` accepts `micronet` and `image-micronet`.
- Evidence verification accepts OpenAlex and Valency paper IDs returned by the citation graph.
- The `hpc/apptainer/jump_fetch.*` helpers download resolved Figshare sources on the worker login node. The worker environment caches ImageNet weights.
- The agent YAML files enable `allow_pretrained_changes` and, for B2 and B3, `resources`.
