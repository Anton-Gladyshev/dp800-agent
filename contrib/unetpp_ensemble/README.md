# U-Net++ baseline, single-LLM agent and paper comparison (contribution)

This folder is a self-contained study that was run on one laptop GPU (RTX PRO 500, 6 GB). It was developed separately from the main `seg/` and `agent/` framework, so it doesn't change the B0–B3 protocol in this repository. **Read [FINDINGS.md](FINDINGS.md) first.** It contains the results and the DBGAN test leakage evidence.

> **Important:** These results use our own seeded split of 144 / 20 / 7 images, not the official prepared 143 / 20 / 7 manifest. The 7 test images are the same in both splits. The training and validation membership differs. Don't mix these numbers with runs from the main framework without noting this.

## Contents

| File | Purpose |
|---|---|
| `prepare_data.py` | Converts the paper's nnU-Net PNG data (`nnU_Net.zip` → `data/training`, `data/testing`) into grayscale images and class-ID masks: 0 = ferrite, 1 = martensite, 255 = ignore. "Damage" (yellow) and black pixels become ignore. Pairs that differ by 1 px (512 vs 513) are cropped to their common size. Writes `data/dp800/splits.json` with seed 42. |
| `train.py` | Config-driven trainer. Its defaults are B0: U-Net++ / ResNet-34 (ImageNet), CE + Dice, 384 px crops, AdamW + OneCycle, 150 epochs, 8-fold TTA. Options cover 9 architectures, 16 encoders, the CE / Dice / focal / Lovász / Tversky losses, boundary-weighted CE, boundary-uncertainty soft labels, EMA, CLAHE, augmentation and the threshold. Uses validation only unless `--test` is given. |
| `ensemble.py` | Deep ensemble. Averages members' TTA probabilities. Members (greedy forward selection) and the threshold are chosen on **validation only**. The test set is scored once. |
| `agent/run_agent.py`, `agent/literature.py` | B2-style single-LLM agent (Claude Opus 5.5 via the Anthropic SDK). Its tools are history, run_experiment, inspect_run, view_errors (sends error-map images), search_literature (Semantic Scholar / arXiv) and finish. It never sees test data. It has hard budgets for experiments, GPU minutes, USD and turns. Every LLM call (tokens, cost, served model) and every experiment (hypothesis, evidence, config, result) is logged. Unlike `agent/` in this repository, it does **not** verify citations. |
| `compare_paper.py`, `plot_paper_comparison.py` | Scores the paper's saved nnU-Net and DBGAN test predictions (`2_ForResults_Presentation/...`) next to ours, on the same ground truth. |
| `score_with_team_metrics.py` | Scores the same predictions with this repository's `seg/metrics.py`. |
| `check_dbgan_leakage.py` | Shows that all 7 test images are inside the DBGAN training file `merged_256_GAN.npz`. |
| `plot_curves.py`, `make_figure.py`, `run_queue.sh` | Learning curves, segmentation panels and a sequential training queue. |
| `configs/` | B0 (`{}` = defaults) and the literature-guided runs R1–R4. |
| `results/` | Metrics JSON/CSV, the agent report and logs, and figures. No images, masks or weights. |

## Reproduce

The scripts expect this layout in the folder they run from. Data and run folders are gitignored.

```
data/raw/nnU_Net/data/{training,testing}/{input,output}/*.png   # from nnU_Net.zip of the paper's data release
2_ForResults_Presentation/DBGAN_vs_nnUNET_512_withGTs_ConfMat/     # paper predictions, for compare_paper.py
1_GAN/GAN_Training_Dataset/merged_256_GAN.npz                     # for check_dbgan_leakage.py
```

```bash
pip install torch torchvision  # CUDA build for your GPU
pip install segmentation-models-pytorch==0.6.0 timm scipy scikit-image pandas pillow matplotlib anthropic requests
python prepare_data.py
python train.py --config configs/b0_unetpp_r34.json --out runs/B0 --test          # about 37 min on a 6 GB laptop GPU
python agent/run_agent.py --name b2_opus --max-experiments 12 --gpu-budget-min 360 --max-llm-usd 25   # ANTHROPIC_API_KEY
python ensemble.py runs/B0 agent_runs/b2_opus/exps/E04_lovasz_ce_60 ... --tune-threshold --out runs/ensemble
python compare_paper.py "B0=runs/B0" "Ensemble=runs/ensemble" && python plot_paper_comparison.py
python check_dbgan_leakage.py
python score_with_team_metrics.py ../.. "B0=runs/B0" "Ensemble=runs/ensemble"   # use this repository's environment
```

Tested with torch 2.11 + CUDA 12.8, segmentation-models-pytorch 0.6.0, timm 1.0.32, numpy 2.4 and anthropic 2.21. This repository pins smp 0.5.0 for `seg/`. Keep the two environments separate.
