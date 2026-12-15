# Findings

Every number in this file comes from the same 7 internal-test images (25–31) and ground truth. Our models use our 144 / 20 / 7 split, described in [README.md](README.md). The test set was scored only for runs chosen on validation. Pixels labelled ignore are excluded.

## 1. The paper's DBGAN was trained on the test images

`1_GAN/GAN_Training_Dataset/merged_256_GAN.npz` holds 684 patches, which is 171 images × 4 quadrants. All 4 quadrants of **all 7 test images** appear in this file. Each matches a training patch with correlation 1.0 (`check_dbgan_leakage.py`). The DBGAN test score of 0.948 mIoU therefore reflects training-set performance. The paper's **nnU-Net** (0.879) is the valid held-out reference.

The paper's image IDs map to ours as follows. Paper images 27–31 are our 27–31, paper 32 is our 25 and paper 33 is our 26. Ground truths match pixel for pixel.

## 2. Test results

Scored with this repository's `seg/metrics.py`:

| Method | mIoU | IoU F / M | Martensite fraction MAE (pp) | Error rate, boundary band | Small-island recall |
|---|---|---|---|---|---|
| Paper nnU-Net (Medghalchi et al. 2024) | 0.8791 | 0.925 / 0.833 | 1.67 | 0.160 | 0.71 |
| Paper DBGAN ⚠ trained on test | 0.9476 | 0.969 / 0.926 | 1.15 | 0.080 | **0.18** |
| B0 U-Net++ / ResNet-34 (ours) | 0.8914 | 0.933 / 0.850 | 1.46 | 0.151 | 0.67 |
| B2 agent selection E04 (CE + Lovász, 60 ep) | 0.8927 | 0.934 / 0.852 | 1.75 | 0.148 | 0.76 |
| **Ensemble** (E04, E06, B0, E02; chosen on val) | **0.8960** | **0.936 / 0.856** | **1.36** | **0.146** | 0.71 |

- The ensemble improves on B0 by +0.0046 test and +0.0025 validation mIoU. It beats nnU-Net on 6 of 7 images.
- **Test seed noise is large.** The same configuration scored 0.889 with seed 42 and 0.884 with seed 7. Gaps near 0.01 are therefore borderline. This supports the 3-seed mean used in this repository.
- An ensemble of two seeds of one configuration added only about +0.001 test mIoU over the seed mean. The diversity across configurations provides most of the ensemble gain.
- DBGAN keeps only 18% of small martensite islands. Its morphological post-processing appears to remove them.

## 3. B2 single-LLM agent (Claude Opus 5.5, 12 experiments, 0 human interventions)

| | |
|---|---|
| Wall time / GPU / LLM time | 175 / 173 / 1.5 min |
| LLM calls / cost | 15 / about USD 1.85 |
| Selection | E04, CE + Lovász, 60 epochs: val 0.8736, test 0.8927 |

The table below lists validation mIoU with TTA against a matched 60-epoch reference of 0.8731. Seed spread on validation is about 0.002.

| Change | Val mIoU | Verdict |
|---|---|---|
| 60 instead of 150 epochs | 0.8731 vs 0.8732 | same; the validation curve flattens by about epoch 35 |
| 512 px crops | 0.8730 | noise |
| CE + Lovász instead of CE + Dice | 0.8736 (seed 7: 0.8715) | noise |
| Strong augmentation (scale jitter, blur) | 0.8721 | noise |
| Boundary-weighted CE (w = 2) | 0.8718 | noise; best fraction MAE (1.21 pp) |
| scSE decoder attention | 0.8717 | noise; 2.6× slower |
| EfficientNet-B4 encoder | 0.8653 | worse |
| SegFormer MiT-B2 | 0.8667 | worse |
| Encoder learning rate × 0.1 | 0.8671 | worse |
| EMA 0.999 | *invalid* | bug: the EMA copy did not update BatchNorm buffers (`use_buffers=True` was missing) and predicted mostly ferrite. The agent flagged it. Fixed in `train.py`. |

The agent's literature use was weak. It ran 2 searches and cited 0 retrieved papers. The papers it cited came from model memory. This repository's verified Valency evidence step addresses exactly this.

## 4. Literature-guided runs (Valency search, then a 60-epoch screen)

| Run | Source | Val mIoU |
|---|---|---|
| R1 boundary-uncertainty soft labels, w = 2 | Yeung et al. 2021, arXiv 2111.00533 | 0.8729 |
| R2 boundary-uncertainty soft labels, w = 3 | same | 0.8718 |
| R3 DeepLabV3+ / ResNet-34 | Lu et al. 2026, arXiv 2602.04154 | 0.8680 |
| Deep ensemble | Mehrtash et al. 2020, IEEE TMI (arXiv 1911.13273) | **0.8757** (test 0.8960) |

## 5. Why the ceiling is about 0.873 val / 0.89 test

68–87% of errors lie within 2–3 px of a phase boundary. That is the width of the manual annotation noise. Every architecture, loss and augmentation change leaves the same errors on the same images. Image 25 is the hardest for every method, including the paper's nnU-Net. Larger gains probably require better labels, such as boundaries agreed by several annotators, or encoders pretrained on microscopy. We didn't test MicroNet weights because they aren't available on PyPI.

## Suggestions for the main framework

- Report nnU-Net, not DBGAN, as the paper baseline. Add the leakage note.
- B1 candidates that our runs suggest:
  - **ImageNet initialisation and full input scale.** B0 here uses random initialisation at 0.5× scale, and most errors sit at boundaries.
  - **Shorter schedules.** Validation peaks early, consistent with the early-learning / memorisation effect in Liu et al. 2022, arXiv 2110.03740.
- A multi-configuration ensemble is a candidate final step, chosen on validation, if the protocol allows it.
