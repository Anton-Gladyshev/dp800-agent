# DP800 test results

**17 December 2026** · [Project](../README.md) · [One-page PDF](https://github.com/Anton-Gladyshev/dp800-agent/raw/refs/heads/main/docs/DP800-test-results-2026-12-17.pdf) · [Results CSV](results.csv) · [Two-minute video](media/become-human.mp4)

**Claude + Valency led all ten reported candidates on both validation (87.75% mIoU) and test (89.06% mIoU).** The self-hosted Qwen3.6-27B + Valency run finished 0.14 percentage points behind on the test set. The model was `Qwen/Qwen3.6-27B`, with API model ID `Qwen/Qwen3.6-27B-FP8`.

All ten test scores exceeded their corresponding validation scores by 0.64 to 1.73 percentage points. We see no obvious sign of overfitting to the validation set in this comparison. With only seven held-out fields, the comparison cannot rule it out or show how well the models will perform on other datasets.

## Ten reported candidates

Mean intersection over union (mIoU) measures how closely the predicted regions overlap the labeled ferrite and martensite regions. The test column shows the mean and standard deviation (SD) across three training seeds. Fraction MAE is the mean absolute error in the estimated martensite area fraction. Both SD and MAE are in percentage points (pp).

| Model or training mix | Validation mIoU | Test mIoU ± SD ↑ | Fraction MAE ↓ |
|---|---:|---:|---:|
| **Claude + Valency, combined search** | **87.75%** | **89.06% ± 0.18 pp** | 1.60 pp |
| Qwen3.6-27B + Valency, combined search | 87.72% | 88.92% ± 0.16 pp | 1.50 pp |
| CycleGAN 30% | 87.59% | 88.72% ± 0.21 pp | 1.45 pp |
| CycleGAN 15% | 87.56% | 88.71% ± 0.20 pp | 1.66 pp |
| Claude + Valency, Line 1 best (it26) | 87.72% | 88.60% ± 0.12 pp | 1.68 pp |
| Line 1 + synthetic data (it01) | 87.70% | 88.56% ± 0.32 pp | 1.99 pp |
| Qwen3.6-27B + Valency, Line 1 | 87.27% | 88.20% ± 0.50 pp | 1.69 pp |
| Claude without literature | 87.51% | 88.15% ± 0.02 pp | 1.66 pp |
| Qwen3.6-27B without literature | 87.35% | 88.15% ± 0.05 pp | 1.69 pp |
| Early synthetic data (it03) | 85.27% | 87.00% ± 0.80 pp | **1.26 pp** |

## Highest segmentation score

In `runs_synth_all/B2/it08`, Claude used Valency MCP during the [combined search](workflow.md#run-the-combined-search). The trial kept the [Line 1 U-Net](../configs/line1_best.yaml) with a ResNet-34 encoder pretrained on ImageNet and then MicroNet. It changed only the learning rate, from 0.0006 to 0.001. The search allowed synthetic and external data, but this trial used only DP800 training images.

| Test metric | Value |
|---|---:|
| Mean IoU | **89.06%** |
| Ferrite IoU | 93.23% |
| Martensite IoU | 84.89% |
| Martensite area fraction MAE | 1.60 pp |
| Standard deviation of mIoU across three seeds | 0.18 pp |

## What the comparison shows

### Both agents scored higher with literature access

Valency MCP lets the agent search for papers and trace proposed changes to their sources. In the first search series (Line 1), both agents scored higher on the test set with literature access.

| Agent | Without literature | With Valency, best Line 1 | Difference |
|---|---:|---:|---:|
| Claude | 88.15% | 88.60% | +0.45 pp |
| Qwen3.6-27B | 88.15% | 88.20% | +0.05 pp |

Search budgets and access to pretrained weights differed. A [matched comparison](workflow.md#plan-a-matched-comparison) would help isolate the effect of Valency.

<a id="llm3-came-close-to-claude"></a>

### Qwen3.6-27B came close to Claude

In the combined search, Claude scored **89.06%** and Qwen3.6-27B scored **88.92%**. The 0.14 pp gap is smaller than the seed-to-seed standard deviation of either run. These figures alone cannot establish a reliable advantage for either controller. The Qwen3.6-27B trial estimated the martensite fraction with 0.10 pp less error.

### The most accurate fraction estimate came from a different trial

The early synthetic trial (it03) had the lowest fraction MAE at **1.26 pp** and the lowest test mIoU at **87.00%**. A model can estimate the total area well while placing boundaries inaccurately. Among candidates above 88% test mIoU, CycleGAN 30% had the lowest fraction MAE at **1.45 pp**.

## How to interpret the trial IDs

The [video](media/become-human.mp4) follows Line 1 trial 20, which improved validation mIoU by 0.49 pp. At 1:41 the video turns to the held-out test and a different trial from the later combined search.

The table ranks the trials in the team's 17 December HPC report. The agent applies a separate [validation rule](workflow.md#read-the-validation-results) before it replaces a selected model.

| Search | Highest observed validation score | Selection in the validation log |
|---|---|---|
| Line 1, Claude | `runs5/B2/it26` · 87.72% | `it20` · 87.45%. The team reused the it26 recipe as the combined search baseline. |
| Combined, Claude | `runs_synth_all/B2/it08` · 87.75% | The baseline remained selected. Trial 08 gained 0.033 pp against a required gain above 0.30 pp. |

The test figures come from the team's HPC summary. The earlier validation export confirms the validation scores and selection history. It contains no per-seed test records for independent recalculation. Treat the ranking as exploratory and keep the [frozen evaluation procedure](workflow.md#freeze-decisions-and-evaluate-once) for future comparisons.
