# Better cancer classification: hill-climbing Hibou-L on PatchCamelyon

This project takes **Hibou-L** ([Nechaev et al. 2024](https://arxiv.org/abs/2406.05074), [weights](https://huggingface.co/histai/hibou-L)), the pathology foundation model with the best published frozen-probe score on the official **PatchCamelyon (PCam)** lymph-node metastasis test split ([kaiko eva leaderboard](https://kaiko-ai.github.io/eva/main/leaderboards/)), and tries to make it more accurate. Every change is pre-registered and tested one step at a time.

**[Paper (PDF)](reports/paper/paper.pdf)** · **[Interactive explorer](https://burnycoder.github.io/better-cancer-classification-with-machine-learning/)** · **[Hugging Face collection](https://huggingface.co/collections/BurnyCoder/pcam-hill-climbing-of-hibou-l-6ae69845aceb3bbab4777782)** · **[Pre-registration](reports/preregistration.md)** · **[Experiment reports](reports/experiments_summary.md)** · **[Run matrix](reports/planned-runs.md)**

**At a glance:**

| | |
|---|---|
| **Task** | Does a 96×96 px lymph-node patch contain breast-cancer metastasis in its centre? Binary classification on PCam. |
| **Starting point** | Hibou-L kept frozen, with a linear probe on its CLS embedding: the published eva protocol. |
| **Methods tried** | Features from other layers and the patch centre, other heads, rotation/flip averaging, label cleaning, LoRA fine-tuning and weight-space scaling; fusion and the final combination are next. |
| **Evaluation** | Balanced accuracy and AUROC with slide-level bootstrap CIs and paired per-slide sign-flip tests. Each step is kept only if it wins on slide-grouped cross-validation and does not hurt validation. The test split and other hospitals stay sealed until the end. |
| **Novelty** | A pre-registered, slide-level test of adaptation tricks on the strongest frozen-probe PCam model, a PCam train–test duplicate traced to its source slide, and scanner evidence on the Camelyon17-WILDS hospitals ([What is new](#what-is-new)). |
| **Features** | Test seal in code, slide-aware statistics, leakage audit, licence enforcement, resumable embedding cache, LoRA fine-tuning, and one command that regenerates every table, figure, report, README block and the paper ([Features](#features)). |
| **Technologies** | Python 3.12 + uv, PyTorch, transformers, peft, timm, scikit-learn, SciPy, matplotlib, Plotly, Typst, GitHub Pages, Hugging Face Hub ([Technologies](#features)). |
| **Status** | Release 3: validation and cross-validation results; the test split is still sealed ([Status and to-do](#status-and-to-do)). |

**The whole study in one image** (for an X/Twitter post; every number is read from `results/`):

![The whole study in one image](reports/figures/summary_x.png)

<!-- BEST:START -->
### 🏆 Best improved model so far: Hibou-L fine-tuned with LoRA (`S5_lora`)

| | Original Hibou-L probe | `S5_lora` |
|---|---|---|
| Validation balanced accuracy [95% CI] | 0.9367 [0.8888, 0.9617] | **0.9444 [0.8962, 0.9695]** |
| Validation AUROC | 0.9823 | **0.9848** |

- **Gain over the original:** +0.77 pt [+0.27, +1.41] balanced accuracy on the 54 validation slides, paired per-slide sign-flip p = 0.0081.
- **Augmentation-matched control:** it beats a frozen Hibou-L head trained on the same patches with the same augmentation recipe by +0.99 pt [+0.58, +1.51], which suggests the gain comes from adapting the network rather than from the augmentation alone.
- **Recipe:** LoRA r=16 lr=0.0001, all 24 blocks, LP-FT, D4+HED, drop-path 0.1, EMA. Weights: [Hugging Face](https://huggingface.co/BurnyCoder/pcam-hibou-hillclimb/tree/main/lora/S5_lora).
- **Caveats:** validation only (the test split and the other-hospital check are still sealed); a single training run; trained before the code-review fixes listed in the [ladder report](reports/experiments/02_ladder_hibou_l.md).
<!-- BEST:END -->

### New method vs. baselines, controls and ablations
Side by side on the validation split and on train cross-validation, with a plain verdict against the original probe. All rows are in the [full results table](#results).

<!-- SCOREBOARD:START -->
| Role | Model | What it is | Valid BA [95% CI] | Valid AUROC | Train-CV (OOF) BA | Δ valid BA vs. original [95% CI] | Verdict vs. original |
|---|---|---|---|---|---|---|---|
| **New method** | `S5_lora` | Hibou-L fine-tuned with LoRA (best so far) | 0.9444 [0.8962, 0.9695] | 0.9848 | 0.9798 (fold 0) | +0.77 pt [+0.27, +1.41] | ✅ better |
| **New method** | `S3b_oof_label_cleaning` | Adopted frozen step: the original probe retrained without suspected label errors | 0.9368 [0.8908, 0.9636] | 0.9833 | 0.9525 | +0.01 pt [-0.76, +0.40] | ➖ no clear difference |
| Baseline | `S0_hibou_l_cls_linear` | The original Hibou-L probe (reference for every Δ) | 0.9367 [0.8888, 0.9617] | 0.9823 | 0.9498 | 0 (reference) | reference |
| Baseline | `S0_eva_exact_hibou_l` | eva-exact reproduction (early stopping on validation, so its validation score is optimistic) | 0.9396 [0.8936, 0.9638] | 0.9833 | — | not paired | not paired; CIs overlap |
| Baseline | Hibou-L (eva) | Published eva leaderboard, Hibou-L (context only) | 0.939 (no CI published) | — | — | — | not paired; different protocol |
| Baseline | UNI2-h (eva) | Published eva leaderboard, best validation score (context only) | 0.944 (no CI published) | — | — | — | not paired; different protocol |
| Baseline | — | Best other foundation model trained here (B\*) and end-to-end ConvNeXt-T | pending | — | — | — | ⏳ not run yet |
| Control | `control_majority` | Always predicts the majority class | 0.5000 [0.5000, 0.5000] | 0.5000 | — | not paired | ❌ worse (CIs disjoint) |
| Control | `control_shuffled_labels` | Hibou-L probe trained on shuffled labels | 0.4731 [0.4280, 0.5212] | 0.4637 | 0.5204 | not paired | ❌ worse (CIs disjoint) |
| Control | `control_color_histogram` | Colour histogram only | 0.8098 [0.7530, 0.8472] | 0.8923 | 0.7870 | not paired | ❌ worse (CIs disjoint) |
| Control | `S0_scan_random_vitl_reg4` | Hibou-L's architecture with random weights | 0.7902 [0.7232, 0.8334] | 0.8721 | 0.7973 | not paired | ❌ worse (CIs disjoint) |
| Control | `S0_scan_dinov2_reg_l` | Same-size network pretrained on everyday photos (DINOv2-L) | 0.8682 [0.8103, 0.9023] | 0.9448 | 0.8797 | not paired | not paired; CIs overlap |
| Ablation | `H4_aug_control` | LoRA's training patches and augmentation, but no fine-tuning (frozen head) | 0.9344 [0.8853, 0.9627] | 0.9780 | 0.9731 (fold 0) | -0.23 pt [-1.01, +0.35] | ➖ no clear difference |
| Ablation | `S5b_wise_0.75` | LoRA update scaled down to 75% (WiSE) | 0.9427 [0.8945, 0.9686] | 0.9843 | 0.9798 (fold 0 minus checkpoint subset) | +0.60 pt [-0.07, +1.19] | ➖ no clear difference |
| Ablation | `S5b_wise_0.5` | LoRA update scaled down to 50% (WiSE) | 0.9416 [0.8935, 0.9681] | 0.9837 | 0.9789 (fold 0 minus checkpoint subset) | +0.49 pt [-0.37, +1.02] | ➖ no clear difference |
| Ablation | `S5b_wise_0.25` | LoRA update scaled down to 25% (WiSE) | 0.9388 [0.8914, 0.9663] | 0.9827 | 0.9782 (fold 0 minus checkpoint subset) | +0.21 pt [-0.88, +0.72] | ➖ no clear difference |
| Ablation | — | Pre-registered S6 ablations: remove one adopted component at a time | pending | — | — | — | ⏳ not run yet |

*Verdicts:* paired rows use the 95% slide-bootstrap CI of the per-slide paired difference (✅ above zero, ❌ below zero, ➖ spans zero). Unpaired rows get a verdict only when the two 95% CIs do not overlap. Published rows come from a different protocol and are context only. OOF subsets other than all train are named in brackets; patch subsets differ, so OOF values are not comparable across those rows.

**Paired ablations.** Each change is compared with its own matched reference on the same patches (Δ = change minus reference, 95% paired slide-bootstrap CI). Both sides are one-seed runs (the WiSE and TTA rows reuse the very same trained weights), so these Δs do not include the seed-count offset that affects one-seed rows compared with the 5-seed original above. H4 is descriptive here: the pre-registered H4 test uses the sealed test split.

| Change tested | Matched reference | Δ train-CV (OOF) BA [95% CI] (patches) | Δ valid BA [95% CI] | Verdict on validation |
|---|---|---|---|---|
| Adapting the backbone: LoRA minus H4 | `H4_aug_control`: same patches and augmentation, frozen backbone | +0.67 pt [+0.48, +0.97] (fold 0) | +0.99 pt [+0.58, +1.51] | ✅ better |
| Scaling the LoRA update to 75% (WiSE α = 0.75) | `S5_lora` (α = 1) | +0.03 pt [-0.07, +0.08] (fold 0 minus checkpoint subset) | -0.17 pt [-0.45, -0.04] | ❌ worse |
| Scaling the LoRA update to 50% (WiSE α = 0.5) | `S5_lora` (α = 1) | -0.06 pt [-0.23, +0.04] (fold 0 minus checkpoint subset) | -0.28 pt [-0.74, -0.07] | ❌ worse |
| Scaling the LoRA update to 25% (WiSE α = 0.25) | `S5_lora` (α = 1) | -0.13 pt [-0.40, +0.01] (fold 0 minus checkpoint subset) | -0.56 pt [-1.19, -0.22] | ❌ worse |
| Averaging over the 8 rotations/flips (D4 TTA) | the same heads without TTA (`S3_no_tta_train64k`) | +0.04 pt [-0.02, +0.13] (train-64k) | -0.09 pt [-0.20, -0.00] | ❌ worse |
<!-- SCOREBOARD:END -->

**In plain words: where it got better or worse.** The highlights below give the numbers.
- **Reproduction.** Our re-implementation of the published Hibou-L probe matches the published validation score.
- **What got better.** Fine-tuning Hibou-L with LoRA is the only change that clearly improves on the original on the validation slides. A frozen model trained on the same patches with the same augmentation recipe does not improve, which suggests that the gain comes from adapting the network rather than from the augmentation (one run each; see the caveats in the ladder report).
- **What did not help.** Reading features from other layers or the patch centre, other classifier heads, and averaging over rotated copies did not improve validation. Logistic regression won on cross-validation by a small margin, but not on validation. The MLP head made validation clearly worse, and rotation averaging slightly worse. Removing suspected mislabelled training patches helped on cross-validation but not measurably on validation. Scaling the LoRA update down (WiSE) made it worse.
- **Controls.** A model trained on shuffled labels is at chance. A colour-only classifier is well above chance but far below Hibou-L. In a network of Hibou-L's size, natural-image weights are far below pathology weights, and random weights (in Hibou-L's exact architecture) are about as good as colour alone.
- **Comparison with published models.** These no-training baselines are context only; the setups are not protocol-matched with later steps of this study.
- **Not yet known.** Whether the LoRA gain holds on the official test split and on hospitals outside the training data: both stay sealed for now.

**Example outputs.** Validation patches drawn at random (seed 0) from four groups defined by whether the original probe and the LoRA model are right, with each model's predicted tumour probability and the true label (the ground truth). The baseline is the original probe; the ablation is H4 (LoRA's training patches and augmentation, but a frozen backbone); the controls are DINOv2-L with natural-image weights and the colour histogram.

![Example outputs](reports/figures/examples.png)

**The improvement ladder as an animation.** Each trained classifier appears in the order it was run, with its paired difference from the original probe on train cross-validation (blue) and validation (orange); adopted steps are green. The same numbers are in the [ladder table](#results).

![Improvement ladder animation](reports/figures/ladder.gif)

## How it works

**In plain words.** A pathologist checks stained slices of lymph nodes under a microscope for clusters of cancer cells. PCam cuts such slides into small square tiles and asks one question per tile: is there cancer in its centre? Hibou-L is a large neural network that has looked at more than a billion tissue tiles without labels and learned to describe each tile as a list of numbers. The usual way to use it keeps the network fixed and trains a small "reader" (a linear probe) that turns those numbers into a yes/no answer. This project asks whether anything beats that reader: reading the numbers differently, a better reader, looking at rotated copies, dropping training tiles with doubtful labels, or gently re-training the network itself (LoRA). Each idea has to beat the original on training slides it did not see (cross-validation) and must not get worse on a separate set of validation slides. The official test slides stay locked until every decision is final, so the final score cannot be tuned.

**Technically:**
- **The model.** Hibou-L is a ViT-L/14 with 4 registers and a SwiGLU MLP block ([config](https://huggingface.co/histai/hibou-L/blob/main/config.json)), about 304M parameters (303.7M in the [Hugging Face weights](https://huggingface.co/histai/hibou-L); neither the card nor the paper states a count), pretrained with DINOv2 and no labels on 1.2B patches from about 1.14M private slides (936,441 H&E + 202,464 non-H&E; [Nechaev et al. 2024](https://arxiv.org/abs/2406.05074)).
- **Features.** We turn every PCam patch into Hibou-L embeddings, train small classifier heads on them, and then try ideas transferred from neighbouring work:
  - features from intermediate layers and from the patch centre ([DINOv2 linear eval](https://github.com/facebookresearch/dinov2), [multi-layer probing](https://arxiv.org/abs/2601.09322));
  - averaging predictions over rotations and flips, as in test-time augmentation on Kaggle's PCam data ([Jaiswal et al. 2019](https://arxiv.org/abs/1906.09587));
  - removing likely mislabelled training patches, as in PANDA 1st place ([write-up](https://www.kaggle.com/c/prostate-cancer-grade-assessment/discussion/169143), [code](https://github.com/kentaroy47/Kaggle-PANDA-1st-place-solution));
  - fusing several foundation models (greedy ensemble selection, [Caruana et al. 2004](https://doi.org/10.1145/1015330.1015432), and stacking);
  - LoRA fine-tuning ([Hu 2021](https://arxiv.org/abs/2106.09685), [Lee 2024](https://arxiv.org/abs/2410.16038)) with LP-FT ([Kumar 2022](https://arxiv.org/abs/2202.10054)), stain augmentation ([Tellez 2019](https://arxiv.org/abs/1902.06543)) and weight averaging ([WiSE-FT](https://arxiv.org/abs/2109.01903), [soups](https://arxiv.org/abs/2203.05482)).
- **Selection.** Each idea is kept only if it wins on cross-validation over training *slides* and does not hurt on the validation split.
- **Sealed test.** The official test split is locked in code until the whole procedure is frozen, and is then scored once.

**Why.** Checking sentinel lymph nodes for metastases is part of breast-cancer staging, and doing it by eye is tedious and time-consuming ([Ehteshami Bejnordi et al. 2017](https://jamanetwork.com/journals/jama/fullarticle/2665774); [Litjens et al. 2018](https://academic.oup.com/gigascience/article/7/6/giy065/5026175)). Foundation models are usually compared with a frozen backbone and a linear probe ([kaiko eva leaderboard](https://kaiko-ai.github.io/eva/main/leaderboards/)). Whether the many adaptation tricks reported elsewhere still help on top of the strongest model is unknown. Measuring that honestly needs slide-level statistics, because patches from one slide are correlated. It also needs a test split that nobody can tune on.

## What is new
- **A pre-registered, slide-level test of adaptation tricks on top of the strongest frozen-probe PCam model.** Adaptation strategies for pathology foundation models have been benchmarked before ([Lee et al. 2024](https://arxiv.org/abs/2410.16038)). Here every step, decision rule and falsification criterion was fixed before any data were loaded, LoRA is compared with an augmentation-matched ablation (H4), and every comparison is a paired per-slide test while the test split stays sealed. Our literature search (2026-12-08) found no pre-registered study of this kind on PCam.
- **A PCam train–test duplicate traced to its source slide.** PCam is known to contain duplicate images from its sampling ([Kaggle competition description](https://www.kaggle.com/c/histopathologic-cancer-detection)). This study traces every cross-split duplicate to one test slide whose patches repeat one training slide at identical coordinates. The official CAMELYON16 README lists that test slide as a duplicate slide that was removed, but PCam still contains it (see the highlights). We did not find this cross-split link reported elsewhere.
- **Evidence on which Camelyon17-WILDS centres are Camelyon16 hospitals**, from colour statistics and the scanner metadata of the official slide files. It indicates that the official WILDS test hospital is not out-of-distribution for PCam-trained models, and it contradicts a published statement about which centres share a scanner (see the highlights).

## Highlights
<!-- HIGHLIGHTS:START -->
- ✅ **Reproduction to the published precision.** Our Hibou-L probe scores **0.9394 ± 0.0007** validation balanced accuracy (BA; 5 seeds), against the published **0.939** ([eva leaderboard](https://kaiko-ai.github.io/eva/main/leaderboards/)). Our remote-code-free model matches Hibou's own code to a mean cosine of 1.000000 (fp32, 256 validation patches).
- ✅ **The original Hibou-L probe under cross-validation** over 216 training slides: OOF BA 0.950 (95% CI 0.937–0.960); validation 0.937 (95% CI 0.889–0.962).
- ✅ **Controls behave as expected.** Shuffled labels: 0.520 (chance). Colour histogram only: 0.787 (95% CI 0.758–0.811). Colour carries signal, but far less than Hibou-L.
- 📈 **Improvement ladder and controls** (validation and cross-validation; test still sealed): Of 6 decided ladder steps, 2 were adopted (`S3b_label_cleaning`, `S5_lora`). No frozen-feature classifier has a validation gain whose 95% CI excludes zero (largest: +0.01 pt [-0.76, +0.40], `S3b_oof_label_cleaning`). LoRA fine-tuning raises validation BA from 0.9367 to 0.9444 (paired Δ +0.77 pt [+0.27, +1.41]). LoRA also beats a frozen head trained on the same patches with the same augmentation recipe (Δ valid +0.99 pt [+0.58, +1.51]). A ViT-L/14-reg4 of Hibou-L's size reaches 0.880 OOF BA with natural-image (DINOv2) weights and 0.797 with random weights, against 0.950 for Hibou-L.
- ⚠️ **Data leak found in PCam.** 33 distinct test images are pixel-identical to train images. All come from test slide `camelyon16_test_049` and train slide `camelyon16_train_tumor_036`, all at identical slide coordinates, which indicates a duplicate scan. The official [CAMELYON16 README](https://camelyon-dataset.s3.amazonaws.com/CAMELYON16/README.md) lists test_049 as a duplicate slide intentionally removed from the data set; PCam still contains it (443 test patches). Every test result will also be reported without it (decided while test was sealed).
- ⚠️ **Validation split is small.** It has 54 slides, 22 with tumour, so the original probe's validation CI is 3.1× wider than its train-CV CI. Ideas are therefore selected on train CV, and validation only checks that nothing gets worse.
- ⚠️ **The official Camelyon17-WILDS test hospital is most likely not out-of-distribution for PCam.** Its colour signature matches UMCU, a Camelyon16 source hospital (L1 0.69 vs. 1.68 to RUMC). The planned out-of-hospital pool is centres 0, 1 and 4, read as CWZ, RST and LPON from [arXiv:2404.11161v1](https://arxiv.org/abs/2404.11161v1) §2.1; it is logged as an open issue in the deviations log (the pre-registration only excludes RUMC and UMCU). The headers of the official CAMELYON17 slide files (`results/wilds_scanners.json`, node 0 of all 100 training patients) give centres 0, 1 and 3 one pixel size (0.2431 µm/px), centre 2 0.2262–0.2269 µm/px and centre 4 a Philips scanner. RUMC's 3DHistech scanner, which also scanned the CWZ and RST slides, gives 0.243 µm/px, UMCU's Hamamatsu 0.226 µm/px and LPON's scanner is a Philips ([Litjens et al. 2018](https://academic.oup.com/gigascience/article/7/6/giy065/5026175); [Ehteshami Bejnordi et al. 2017](https://jamanetwork.com/journals/jama/fullarticle/2665774)). So centre 2 is UMCU and centre 4 is LPON, the statement that centres 0, 3 and 4 share one scanner ([Tomar et al. 2024](https://arxiv.org/abs/2411.09373), §4.1) does not hold, and RUMC, a Camelyon16 hospital, is one of centres 0, 1 and 3. No source we found says which one, and the colour check does not separate them. The pool is re-decided and logged before WILDS is unsealed.
- **Data:** train 262,144 / valid 32,768 / test 32,768 patches from 216 / 54 / 129 slides; no slide is shared between splits.
<!-- HIGHLIGHTS:END -->

## Architecture
**Study pipeline.** From the raw data to the sealed one-shot evaluation.

![Pipeline](reports/figures/pipeline.png)

**Model architecture** (in the style of ML papers): how a patch flows through Hibou-L, where the LoRA adapters sit, and which parts each stage trains. Facts are from Hibou-L's [config](https://huggingface.co/histai/hibou-L/blob/main/config.json) and this repository's code.

![Model architecture](reports/figures/architecture.png)

**The whole study as a conference poster** (landscape, 48×36 in ratio; composed from the generated figures):

![Poster](reports/figures/poster.png)

## Status and to-do
- **Current release: 3.** Published with the [paper (PDF)](reports/paper/paper.pdf), [reports](reports/experiments_summary.md), the [interactive explorer](https://burnycoder.github.io/better-cancer-classification-with-machine-learning/) and the [Hugging Face collection](https://huggingface.co/collections/BurnyCoder/pcam-hill-climbing-of-hibou-l-6ae69845aceb3bbab4777782) (frozen-probe heads and the fine-tuned LoRA model).
- **Release order** (each release is pushed with an updated paper, reports, README, site and Hugging Face):
  - [x] 1. Reproduced Hibou-L with cheap controls and no-training baselines.
  - [x] 2. The **Hibou-L-only improvement** ladder (S1 representation, S2 head, S3 rotation/flip averaging, S3b label cleaning, S5 LoRA, S5b weight averaging), compared with the original Hibou-L, the cheap controls and the published baselines.
  - [x] 3. Control models: DINOv2-L with natural-image weights, randomly initialised ViT-L, and the augmentation-matched frozen control (H4).
- **To do** (postponed to a later day, in this order):
  - [ ] Baseline models: the 9 other foundation models (B\*) and ConvNeXt-T.
  - [ ] Ablations, including those that need no training.
  - [ ] S4 fusion and the S6 final combination.
  - [ ] The seed/hyperparameter sensitivity study.
  - [ ] Re-decide and log the out-of-hospital WILDS pool before WILDS is unsealed (open issue in the deviations log).
  - [ ] Freeze the ladder (`stage_d.freeze`), write the one-shot scoring driver, then score the test split (also without slide test_049) and WILDS once.
  - [ ] Show the new summary figures (X/Twitter image, architecture, poster, ladder animation) on the site and the architecture diagram in the paper.
- **Test split:** stays sealed until the whole ladder (through S6) is frozen.
- **Plan of record:** every hypothesis and decision rule is fixed in the [pre-registration](reports/preregistration.md), which was pushed before any data was loaded.

## Results
Every number below is generated by `uv run python main.py report` from `results/*.json`. The test split is still **sealed**, so all results are on train cross-validation (OOF = out-of-fold) and on the validation split.

<!-- RESULTS:START -->
H2 reproduction gate: valid BA 0.9394 ± 0.0007 (5 seeds) vs. eva's published 0.939 (pre-registered gate ±0.010) → **pass**.

| Arm | Backbone(s) | Head | Dim | OOF BA [95% CI] | OOF patches | Valid BA [95% CI] | Seeds | Valid BA seed SD | Valid AUROC | Publishable |
|---|---|---|---|---|---|---|---|---|---|---|
| `control_color_histogram` | — | logreg | 96 | 0.7870 [0.7580, 0.8106] | all train | 0.8098 [0.7530, 0.8472] | 1 | — | 0.8923 | yes |
| `control_majority` | — | — | — | — | — | 0.5000 [0.5000, 0.5000] | 1 | — | 0.5000 | yes |
| `control_shuffled_labels` | Hibou-L | linear | 1024 | 0.5204 [0.4935, 0.5457] | all train | 0.4731 [0.4280, 0.5212] | 5 | 0.0471 | 0.4637 | yes |
| `H4_aug_control` | Hibou-L | linear | — | 0.9731 [0.9568, 0.9823] | fold0 | 0.9344 [0.8853, 0.9627] | 1 | — | 0.9780 | yes |
| `S0_eva_exact_hibou_l` | Hibou-L | linear | 1024 | — | — | 0.9396 [0.8936, 0.9638] | 5 | 0.0007 | 0.9833 | yes |
| `S0_hibou_l_cls_linear` | Hibou-L | linear | 1024 | 0.9498 [0.9366, 0.9600] | all train | 0.9367 [0.8888, 0.9617] | 5 | 0.0015 | 0.9823 | yes |
| `S0_scan_dinov2_reg_l` | DINOv2-L (natural images) | linear | 1024 | 0.8797 [0.8622, 0.8940] | all train | 0.8682 [0.8103, 0.9023] | 1 | — | 0.9448 | yes |
| `S0_scan_random_vitl_reg4` | ViT-L random init | linear | 1024 | 0.7973 [0.7692, 0.8201] | all train | 0.7902 [0.7232, 0.8334] | 1 | — | 0.8721 | yes |
| `S1_b_cls24_mean24` | Hibou-L | linear | 2048 | 0.9491 [0.9353, 0.9598] | all train | 0.9353 [0.8830, 0.9607] | 5 | 0.0019 | 0.9816 | yes |
| `S1_c_dinov2_last4` | Hibou-L | linear | 5120 | 0.9457 [0.9303, 0.9573] | all train | 0.9316 [0.8712, 0.9593] | 5 | 0.0025 | 0.9796 | yes |
| `S1_d_spread_6_12_18_24` | Hibou-L | linear | 8192 | 0.9469 [0.9318, 0.9585] | all train | 0.9326 [0.8786, 0.9594] | 5 | 0.0020 | 0.9787 | yes |
| `S1_e_best_plus_centre_tokens` | Hibou-L | linear | 2048 | 0.9496 [0.9361, 0.9599] | all train | 0.9352 [0.8839, 0.9608] | 5 | 0.0017 | 0.9817 | yes |
| `S1_f_best_plus_centre_view` | Hibou-L | linear | 2048 | 0.9497 [0.9362, 0.9599] | all train | 0.9354 [0.8889, 0.9609] | 1 | — | 0.9818 | yes |
| `S2_logreg` | Hibou-L | logreg | 1024 | 0.9510 [0.9378, 0.9610] | all train | 0.9365 [0.8886, 0.9618] | 1 | — | 0.9827 | yes |
| `S2_mlp` | Hibou-L | mlp | 1024 | 0.9312 [0.9112, 0.9462] | all train | 0.9054 [0.8227, 0.9423] | 1 | — | 0.9741 | yes |
| `S3_d4_tta` | Hibou-L | linear | 1024 | 0.9522 [0.9396, 0.9617] | train64k | 0.9343 [0.8836, 0.9604] | 1 | — | 0.9823 | yes |
| `S3_no_tta_train64k` | Hibou-L | linear | 1024 | 0.9517 [0.9391, 0.9615] | train64k | 0.9352 [0.8854, 0.9612] | 1 | — | 0.9822 | yes |
| `S3b_oof_label_cleaning` | Hibou-L | linear | 1024 | 0.9525 [0.9394, 0.9624] | all train | 0.9368 [0.8908, 0.9636] | 1 | — | 0.9833 | yes |
| `S5_lora` | Hibou-L | lora | — | 0.9798 [0.9654, 0.9883] | fold0 | 0.9444 [0.8962, 0.9695] | 1 | — | 0.9848 | yes |
| `S5b_wise_0.25` | Hibou-L | lora | — | 0.9782 [0.9638, 0.9872] | fold0_minus_ckpt | 0.9388 [0.8914, 0.9663] | 1 | — | 0.9827 | yes |
| `S5b_wise_0.5` | Hibou-L | lora | — | 0.9789 [0.9644, 0.9879] | fold0_minus_ckpt | 0.9416 [0.8935, 0.9681] | 1 | — | 0.9837 | yes |
| `S5b_wise_0.75` | Hibou-L | lora | — | 0.9798 [0.9655, 0.9885] | fold0_minus_ckpt | 0.9427 [0.8945, 0.9686] | 1 | — | 0.9843 | yes |

**Improvement ladder: every trained classifier vs. the original Hibou-L probe** (paired on the same patches; per-candidate p-values are descriptive, and adoption uses the pre-registered Holm + valid-gate rule):

| Step | Classifier | OOF BA [95% CI] | OOF reference (patches) | Δ OOF vs reference [95% CI] | sign-flip p | Valid BA | Δ valid vs original |
|---|---|---|---|---|---|---|---|
| H4 control (frozen, LoRA's augmentation) | `H4_aug_control` | 0.9731 [0.9568, 0.9823] | original (51,522) | +0.20 pt [-0.10, +0.84] | 0.518 | 0.9344 | -0.23 pt |
| S1 representation | `S1_b_cls24_mean24` | 0.9491 [0.9353, 0.9598] | original (262,144) | -0.07 pt [-0.24, +0.06] | 0.426 | 0.9353 | -0.14 pt |
| S1 representation | `S1_c_dinov2_last4` | 0.9457 [0.9303, 0.9573] | original (262,144) | -0.40 pt [-0.89, -0.12] | 0.0284 | 0.9316 | -0.51 pt |
| S1 representation | `S1_d_spread_6_12_18_24` | 0.9469 [0.9318, 0.9585] | original (262,144) | -0.29 pt [-0.69, -0.04] | 0.0931 | 0.9326 | -0.41 pt |
| S1 representation | `S1_e_best_plus_centre_tokens` | 0.9496 [0.9361, 0.9599] | original (262,144) | -0.01 pt [-0.14, +0.11] | 0.826 | 0.9352 | -0.15 pt |
| S1 representation | `S1_f_best_plus_centre_view` | 0.9497 [0.9362, 0.9599] | original (262,144) | -0.01 pt [-0.15, +0.17] | 0.944 | 0.9354 | -0.13 pt |
| S2 head | `S2_logreg` | 0.9510 [0.9378, 0.9610] | original (262,144) | +0.12 pt [+0.04, +0.31] | 0.0236 | 0.9365 | -0.02 pt |
| S2 head | `S2_mlp` | 0.9312 [0.9112, 0.9462] | original (262,144) | -1.85 pt [-2.81, -1.17] | 0.0001 | 0.9054 | -3.13 pt |
| S3 D4 TTA | `S3_d4_tta` | 0.9522 [0.9396, 0.9617] | S3_no_tta_train64k (65,536) | +0.04 pt [-0.02, +0.13] | 0.247 | 0.9343 | -0.24 pt |
| S3 D4 TTA | `S3_no_tta_train64k` | 0.9517 [0.9391, 0.9615] | original (65,536) | +0.01 pt [-0.03, +0.10] | 0.779 | 0.9352 | -0.15 pt |
| S3b label cleaning | `S3b_oof_label_cleaning` | 0.9525 [0.9394, 0.9624] | original (262,144) | +0.27 pt [+0.10, +0.50] | 0.0032 | 0.9368 | +0.01 pt |
| S5 LoRA | `S5_lora` | 0.9798 [0.9654, 0.9883] | original (51,522) | +0.87 pt [+0.50, +1.56] | 0.0001 | 0.9444 | +0.77 pt |
| S5b weight space | `S5b_wise_0.25` | 0.9782 [0.9638, 0.9872] | original (41,522) | +0.72 pt [+0.45, +1.22] | 0.0001 | 0.9388 | +0.21 pt |
| S5b weight space | `S5b_wise_0.5` | 0.9789 [0.9644, 0.9879] | original (41,522) | +0.80 pt [+0.48, +1.33] | 0.0001 | 0.9416 | +0.49 pt |
| S5b weight space | `S5b_wise_0.75` | 0.9798 [0.9655, 0.9885] | original (41,522) | +0.88 pt [+0.52, +1.49] | 0.0001 | 0.9427 | +0.60 pt |

![Ladder](reports/figures/ladder_deltas.png)
<!-- RESULTS:END -->

![Stage A](reports/figures/stage_a.png)

![Published baselines](reports/figures/published_baselines.png)

**LoRA training.** Training loss (single minibatches every 50 steps, with a running mean) and the checkpoint-selection score of the EMA weights.

![LoRA training](reports/figures/lora_training.png)

## Run matrix
Completed and planned runs and how they differ; status is read from which files exist in `results/` (also in [reports/planned-runs.md](reports/planned-runs.md)).

<!-- RUNS:START -->
| Stage | What is trained or run | Backbone | Data: train → evaluation | Differs from the run above by | Seeds run | Status |
|---|---|---|---|---|---|---|
| S0 eva-exact probe (H2 gate) | linear head on the frozen CLS token, eva protocol: early stopping on validation | Hibou-L (frozen) | full train → valid, compared with the published eva value | first run: reproduces the published number | 5 | ✅ done |
| S0 CV probe (reference) | same linear head with a fixed step count | Hibou-L (frozen) | 5 slide-grouped folds → OOF; full-train refit → valid | fixed steps and cross-validation instead of early stopping on validation | 5 | ✅ done |
| Cheap controls | majority class; linear head on shuffled labels; logistic regression on colour histograms | none / Hibou-L | as the reference | removes the signal (labels or image content) | 1–5 | ✅ done |
| Control backbones | linear head on the frozen CLS token | DINOv2-L (natural images); ViT-L with random weights | as the reference | swaps Hibou-L's pathology weights for natural-image or random weights | 1 | ✅ done |
| S1 representation | linear head on other features: CLS+mean, last-4 CLS, layers 6/12/18/24, centre tokens, centre view | Hibou-L (frozen) | as the reference | changes the input features of the head | 1–5 | ✅ done |
| S2 head | L2 logistic regression (C by inner grouped CV); one-hidden-layer MLP | Hibou-L (frozen) | as the reference | changes the classifier | 1 | ✅ done |
| S3 D4 TTA | linear head; prediction averaged over 8 rotations/flips, plus its no-TTA twin | Hibou-L (frozen) | train-64k subset → OOF; valid | averages predictions at test time | 1 | ✅ done |
| S3b label cleaning | linear head refit without patches whose nested OOF prediction is > 0.9 from the label | Hibou-L (frozen) | train minus flagged patches → OOF on original labels; valid | changes the training labels | 1 | ✅ done |
| S4 fusion | greedy ensemble, embedding concatenation and stacking over Hibou-L and other foundation models | Hibou-L + B\* candidates | as the reference | combines several backbones | — | ⏳ planned |
| S5 LoRA sweep | LoRA, lr × rank grid by successive halving | Hibou-L + LoRA | train-64k → held-out fold 0 | adapts the backbone itself | — | ✅ done |
| S5 LoRA final | LoRA in q/k/v/o of all 24 blocks + head; LP-FT, D4 + HED stain jitter, drop-path, EMA | Hibou-L + LoRA | folds 1–4 (cleaned) → fold-0 OOF; valid | the sweep winner trained on all non-held-out folds | 1 | ✅ done |
| S5b weight space | no training: LoRA update scaled by α (WiSE); soups need the 3 pre-registered seeds | Hibou-L + LoRA | fold 0 minus the checkpoint subset; valid | shrinks the learned update | 1 | ✅ done |
| H4 augmentation-matched control | linear head on LoRA's training patches with LoRA's augmentation recipe | Hibou-L (frozen) | folds 1–4 (cleaned) → fold-0 OOF; valid | same data and augmentation as S5, no backbone adaptation | 1 | ✅ done |
| B\* scan | linear head on the frozen CLS token of each other foundation model in the pool | 9 other foundation models | as the reference | swaps the backbone | — | ⏳ planned |
| ConvNeXt-T baseline | end-to-end ImageNet ConvNeXt-T, all weights trained, D4 + HED | ConvNeXt-T | as S5 LoRA | a conventional CNN trained from ImageNet weights | — | ⏳ planned |
| S6 final combination | logit averaging vs. stacking of all adopted components (inner CV on fold 0) | adopted components | fold 0 → valid | combines the adopted steps | — | ⏳ planned |
| S6 ablations | S6 with one adopted component removed at a time | adopted components | as S6 | removes one component | — | ⏳ planned |
| Seed / hyperparameter sensitivity | re-runs of single-seed arms with more seeds; LoRA sweep table | as each arm | as each arm | measures run-to-run spread | — | ⏳ planned |
| Sealed final scoring | every frozen arm scored once on test (with and without slide test_049) and on the WILDS hospital pool | all arms | frozen models → test, WILDS | first and only use of the sealed data | — | ⏳ planned |

*Seeds run* is read from the arms' result files. The pre-registration planned 5 seeds for the heads and 3 for the final LoRA run; the switch to one seed from Stage B on (author's decision) is logged in its deviations log.
<!-- RUNS:END -->

## Method

| | |
|---|---|
| **Data** | PCam official splits ([Veeling 2018](https://arxiv.org/abs/1806.03962); [Zenodo 2546921](https://zenodo.org/records/2546921)). Patches are 96×96 px, 4× downsampled from the scans: the [PCam README](https://github.com/basveeling/pcam) gives 40× scans at 0.243 µm/px undersampled to 10× (about 0.97 µm/px), while [Ehteshami Bejnordi et al. 2017](https://jamanetwork.com/journals/jama/fullarticle/2665774) give 0.243 µm/px for the RUMC slides and 0.226 µm/px for the UMCU slides (about 0.90 µm/px after downsampling). The label is positive if the centre 32×32 px contains at least one tumour pixel (PCam README). Split sizes and slide counts are in the highlights; splits are slide-disjoint (verified). |
| **Audit** | Exact pixel-hash duplicates are counted within and across splits (`results/data_verification.json`). The train–test duplicates and the sensitivity analysis without the duplicated test slide are in the highlights and the [Stage A report](reports/experiments/01_stage_a_reproduction_controls.md). |
| **Model** | Hibou-L (pinned revision), loaded into transformers' native `Dinov2WithRegistersModel` with no remote code. It is checked numerically against Hibou's own code (see highlights). Embeddings are computed in bf16. |
| **Baseline protocol** | The eva PCam config exactly ([config](https://github.com/kaiko-ai/eva/blob/main/configs/vision/pathology/offline/classification/patch_camelyon.yaml)): resize to 224, CLS token, `nn.Linear` + BCE, AdamW, early stopping on valid BA, 5 seeds. |
| **Selection protocol** | 5 slide-grouped folds of train, stratified by tumour slides. Out-of-fold predictions, fixed-step heads, full-train refits for validation. |
| **Statistics** | Each arm's prediction is its seed-averaged probability. CIs come from a stratified slide-cluster bootstrap ([Field & Welsh 2007](https://doi.org/10.1111/j.1467-9868.2007.00593.x)) with BCa intervals ([Efron 1987](https://doi.org/10.1080/01621459.1987.10478410)). Paired tests use a per-slide sign-flip test with Holm correction ([Holm 1979](https://www.jstor.org/stable/4615733)). |
| **Ladder** | Pre-registered steps S1–S6, each adopted only if (1) its best candidate wins on OOF, (2) passes a Holm-corrected paired test and (3) does not reduce validation BA or AUROC. |
| **Controls** | Shuffled labels, majority class, colour histogram, random-init ViT-L, DINOv2-L trained on natural images. |
| **Baselines** | The reproduced eva probe and published leaderboard and literature numbers, which need no training. The best other foundation model (B*) and a trained ConvNeXt-T are postponed. |
| **Confirmatory hypotheses** (sealed test) | **H1:** the final pipeline beats the reproduced baseline by ≥0.5 pt BA. **H1b:** it also beats B\*. **H4:** LoRA beats a frozen head trained with the same augmentation. **H6:** the gain transfers to the Camelyon17-WILDS hospitals that are not Camelyon16 sources. |
| **Out-of-distribution data** | [Camelyon17-WILDS](https://wilds.stanford.edu/datasets/), ≤1,000 patches per slide. The pre-registration excludes the Camelyon16 hospitals (RUMC, UMCU); which WILDS centres those are is still open (see the highlights), and the pool is decided and logged before WILDS is unsealed. |

## What happens when you run it
1. **`download`** fetches PCam from Zenodo, verifies the md5 sums and decompresses the HDF5 files.
2. **`verify`** checks slides, labels and duplicates and writes `results/data_verification.json`.
3. **`access`** records which licence-accepted models can be loaded (`results/model_pool.json`). This freezes the candidate pool.
4. **`embed`** streams patches from disk. For each patch it resizes to 224, runs the frozen backbone on the GPU in bf16, pools CLS, patch-mean and centre tokens, and appends fp16 rows to a resumable cache on disk. The test split is refused until the ladder is frozen.
5. **`parity`** compares our Hibou-L embeddings with kaiko-eva's, which uses Hibou's own code (run from `tools/eva_parity`).
6. **`stage-a`** fits the eva-exact probe (the H2 reproduction gate), the CV incumbent and the controls.
7. **`stage-b` / `stage-c`** run the ladder: representation, head, TTA, label cleaning, fusion, then LoRA. Each step writes `results/steps/<step>.json` and updates `results/ladder.json`.
8. **Final evaluation (planned).** The ladder is hashed and git-tagged (`stage_d.freeze`); only then are test and WILDS embedded and scored once. The scoring driver and S6 are not written yet; they follow the postponed S4/S6 steps.
9. **`report`** regenerates every table, figure, the experiment reports, the README blocks, the run matrix, the X/Twitter summary, the architecture diagram, the poster, the ladder animation, the site data and the paper PDF.

**Architecture graph** (modules and data flow):
```mermaid
flowchart LR
  A[PCam HDF5<br/>Zenodo 2546921] --> B[data.py<br/>slide-grouped folds, subsets,<br/>D4 / centre views, leakage audit]
  B --> C[backbones.py<br/>Hibou-L + candidates,<br/>licence metadata]
  C --> D[embed.py<br/>multi-layer fp16 cache]
  D --> E[heads.py<br/>linear / logreg / MLP]
  D --> F[stage_b.py<br/>S1-S4: representation, head,<br/>TTA, label cleaning, fusion]
  B --> G[finetune.py / stage_c.py<br/>LoRA, LP-FT, HED stain jitter, EMA, WiSE, soups]
  E --> F
  F --> H[ladder.py<br/>adoption rule]
  G --> H
  H --> I[seal.py<br/>git-tag test seal]
  I --> J[stage_d.py<br/>freeze; one-shot test + WILDS scoring<br/>driver still to be written]
  J --> K[stats.py<br/>slide-cluster bootstrap,<br/>sign-flip, Holm]
  K --> L[report.py / report_readme.py / report_graphics.py / paper.py<br/>tables, figures, README blocks, site, paper]
```

## Features
- **Pre-registration.** Test-split seal enforced in code; deviations log; ladder adoption rule implemented as code (`ladder.py`).
- **Faithful reproduction.** The eva PCam protocol is re-implemented as published, and Hibou-L runs with no remote code; parity is checked against kaiko-eva in an isolated environment.
- **Slide-aware statistics.** Stratified slide-cluster bootstrap (BCa), per-slide sign-flip tests, Holm correction, and seed-averaged arms.
- **Leakage checks.** Slide disjointness, label/meta agreement, pixel-hash duplicates, and a shuffled-label control.
- **Licence enforcement.** Publishing refuses any artifact derived from Virchow2 or Phikon (CC-BY-NC-ND / non-commercial); see [docs/licenses.md](docs/licenses.md).
- **Resumable embedding cache** for every backbone in the model pool (`results/model_pool.json`; Hibou-L and the two control backbones are embedded so far); heads that stream wide features from pinned memory, so multi-layer representations (up to 8,192 features trained here) fit on an 8 GB GPU.
- **LoRA fine-tuning of Hibou-L.** PEFT adapters on all 24 attention blocks with LP-FT initialisation, D4 + HED stain augmentation, drop-path, EMA, a successive-halving lr × rank sweep and WiSE scaling. The adopted model is published on Hugging Face as safetensors with a rebuild config.
- **Generated outputs.** One command regenerates every table and figure, the README blocks, the per-experiment reports, the run matrix, the site data and the paper. Every result number is read from `results/`; model facts and literature values are cited at their source. This includes example outputs drawn by a fixed random rule, the LoRA training curves, the X/Twitter summary image, the poster and the ladder animation.
- **Per-classifier releases.** `release-watch` pushes every newly trained classifier with the regenerated paper, reports, README, site and Hugging Face artifacts.

**Technologies:**
- Python 3.12 managed with [uv](https://docs.astral.sh/uv/).
- PyTorch 2.11 (CUDA 12.8), transformers 5, timm, peft, scikit-learn, SciPy.
- h5py and pyarrow for data.
- matplotlib for figures and the GIF animation (Pillow writer), Plotly for the site, [Typst](https://typst.app/) for the paper.
- GitHub Actions for Pages; Hugging Face Hub for artifacts.

## Setup
Requirements:
- Python 3.12 via [uv](https://docs.astral.sh/uv/), on Windows, Linux or WSL.
- An NVIDIA GPU. Developed on the author's RTX 5070 Laptop GPU (8 GB).
- About 80 GB of disk for what has run so far: PCam raw + HDF5 16 GB, the Hibou-L multi-layer embedding cache of train and valid 43 GB, the two control caches 2.4 GB, the WILDS mirror 12 GB, and model weights. The test-split and other-backbone caches add more.

```bash
git clone https://github.com/BurnyCoder/better-cancer-classification-with-machine-learning
cd better-cancer-classification-with-machine-learning
cp .env.example .env    # set DATA_DIR, EMB_DIR, HF_HUB_CACHE to a large disk; do not set HF_HOME
uv sync
uv run pytest
```

**Model access.** Several backbones need their licence accepted on their Hugging Face page while logged in (`hf auth login`): Hibou-L/B, H-optimus-0, Prov-GigaPath, Virchow and Virchow2. The pipeline uses only the models you can load.

## Usage
```bash
uv run python main.py download        # PCam from Zenodo, md5-verified
uv run python main.py verify          # leakage checks
uv run python main.py access          # freeze the candidate pool
uv run python main.py embed --backbones hibou_l --splits train valid --views full center64   # center64 is S1 f's centre-crop view
uv run python main.py stage-a --parts h2 s0 controls
uv run python main.py published       # no-training baselines (eva leaderboard at a pinned commit + literature)
uv run python main.py stage-b --parts s1 s2   # frozen-feature ladder: representation, head
uv run python main.py embed-tta       # rotated/flipped views for S3
uv run python main.py stage-b --parts s3 s3b  # rotation/flip averaging, label cleaning
uv run python main.py stage-c --parts s5 s5b  # LoRA fine-tuning, WiSE scaling
uv run python main.py embed --backbones dinov2_reg_l random_vitl_reg4 --splits train valid
uv run python main.py stage-a --parts scan --backbones dinov2_reg_l random_vitl_reg4  # control models
uv run python main.py stage-c --parts h4      # augmentation-matched frozen control
uv run python main.py wilds-prepare   # WILDS mirror: count checks, fixed subsample, hospital colour check (no predictions)
uv run python main.py wilds-scanners  # scanner metadata of the official CAMELYON17 slides (centre-to-hospital evidence)
uv run python main.py report          # tables, figures, reports, README blocks, run matrix, summary graphics, site data, paper PDF
uv run python main.py release --title "..."   # report + commit + PR + merge + Hugging Face upload
```
Reproducing the parity check against kaiko-eva is described in [docs/usage.md](docs/usage.md).

## Glossary
Every jargon term used above, in plain words and for experts.

<!-- GLOSSARY:START -->
| Term | In plain words | For experts (source) |
|---|---|---|
| **PCam / PatchCamelyon** | 327,680 small (96×96 px) image patches cut from lymph-node slides; label = tumour in the centre 32×32 px. | Binary patch benchmark from Camelyon16 H&E slides at 10× (about 0.97 µm/px); label 1 if at least one tumour pixel lies in the centre 32×32 px; official slide-disjoint train/valid/test splits ([Veeling et al. 2018](https://arxiv.org/abs/1806.03962); [PCam README](https://github.com/basveeling/pcam)). |
| **Sentinel lymph node / metastasis** | The first lymph node that cancer cells from a breast tumour reach; tumour cells found there (a metastasis) change staging and treatment. | Nodal metastasis detection in H&E sections of sentinel nodes, the Camelyon16 task ([Ehteshami Bejnordi et al. 2017](https://jamanetwork.com/journals/jama/fullarticle/2665774)). |
| **H&E** | The standard pink-and-purple tissue stain: haematoxylin colours cell nuclei blue-purple, eosin colours the rest pink. | Haematoxylin and eosin staining, the routine histology stain ([Fischer et al. 2008](https://doi.org/10.1101/pdb.prot4986)). |
| **Slide (WSI)** | One whole scanned glass slide. Many patches come from one slide and resemble each other, so statistics resample whole slides. | Whole-slide image; patches of one slide share patient, stain and scanner, so the slide is the unit of fold assignment and of resampling ([Field & Welsh 2007](https://doi.org/10.1111/j.1467-9868.2007.00593.x)). |
| **Foundation model** | A large network pretrained without labels on millions of pathology images; reused as a feature extractor. | Encoder pretrained by self-supervised learning on unlabelled histology tiles, then used frozen or adapted for downstream tasks ([Nechaev et al. 2024](https://arxiv.org/abs/2406.05074); [eva leaderboard](https://kaiko-ai.github.io/eva/main/leaderboards/)). |
| **ViT-L/14** | A large vision transformer: it cuts the image into 14×14-pixel squares and lets every square look at every other square. | Vision Transformer, Large: 24 blocks, width 1024, 16 attention heads, patch size 14 ([Dosovitskiy et al. 2020](https://arxiv.org/abs/2010.11929); [Hibou-L config](https://huggingface.co/histai/hibou-L/blob/main/config.json)). |
| **Embedding / CLS token / patch tokens / registers** | The vector a ViT outputs for an image: a summary token (CLS), one token per 14×14 px piece (patch tokens), and extra 'register' tokens that are excluded from averages. | For a 224 px input the sequence is [CLS] + 4 registers + 256 patch tokens; the final-LayerNorm CLS output is the image embedding; registers absorb high-norm artefact tokens ([Darcet et al. 2023](https://arxiv.org/abs/2309.16588)). |
| **SwiGLU** | A gated layer inside each transformer block that decides how much of each signal passes on. | Feed-forward block W₂(SiLU(W₁x) ⊙ W₃x) ([Shazeer 2020](https://arxiv.org/abs/2002.05202)); Hibou-L's config sets `use_swiglu_ffn: true`. |
| **DINOv2** | A way to pretrain an image model without labels: it learns to give matching answers for different crops of the same image. | Self-distillation from a momentum teacher (DINO loss on CLS) plus a masked-token iBOT loss and a KoLeo regulariser ([Oquab et al. 2023](https://arxiv.org/abs/2304.07193)). |
| **Linear probe** | A single linear layer trained on frozen embeddings; the standard way to measure how good the features are (eva protocol). | Logistic model p = σ(wᵀz + b) on frozen features z, a measure of linear separability ([Alain & Bengio 2016](https://arxiv.org/abs/1610.01644)). |
| **eva** | kaiko.ai's open-source tool that tests pathology foundation models in one fixed way; its public leaderboard is the published baseline here. | Evaluation framework for pathology FMs ([kaiko-ai/eva](https://github.com/kaiko-ai/eva)); its PCam protocol is a linear head on the frozen CLS token with BCE, AdamW and early stopping on validation BA ([config](https://github.com/kaiko-ai/eva/blob/main/configs/vision/pathology/offline/classification/patch_camelyon.yaml)). |
| **Logistic regression / MLP head** | Two other small classifiers tried on the frozen features: a linear one that penalises large weights, and one with a hidden layer that can learn curved decision boundaries. | L2 logistic regression on z-scored features with scikit-learn's objective ([docs](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression)), C chosen by inner grouped CV, solved by full-batch [L-BFGS](https://pytorch.org/docs/stable/generated/torch.optim.LBFGS.html); MLP: Linear(d, 512) → GELU → dropout 0.1 → Linear(512, 1) (`heads.py`). |
| **Logit** | The model's raw score before it becomes a probability; above zero means tumour is more likely than not. | Log-odds log(p / (1 − p)); p = σ(logit) with the logistic sigmoid ([logit](https://en.wikipedia.org/wiki/Logit)). |
| **Balanced accuracy (BA)** | Mean of sensitivity and specificity at a 0.5 probability threshold; the primary metric. | BA = ½ (TP / (TP + FN) + TN / (TN + FP)), robust to class imbalance ([Brodersen et al. 2010](https://doi.org/10.1109/ICPR.2010.764)). |
| **AUROC** | Probability that a random tumour patch scores higher than a random normal patch; threshold-free. | Area under the ROC curve, equal to the Mann–Whitney probability P(s⁺ > s⁻) ([Hanley & McNeil 1982](https://doi.org/10.1148/radiology.143.1.7063747)). |
| **pt (percentage point)** | A gain of 1 pt means the score moved by one percent of all cases, e.g. from 93.7% to 94.7%. | Absolute difference of two proportions × 100; not a relative percentage ([percentage point](https://en.wikipedia.org/wiki/Percentage_point)). |
| **OOF (out-of-fold)** | Predictions for each training patch from a model that never saw that patch's slide (5 slide-grouped folds). | k-fold cross-validation with folds grouped by slide and stratified by tumour slides; each patch is predicted by the fold model trained without its slide (slides split by scikit-learn [`StratifiedKFold`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedKFold.html) in `data.make_folds`). |
| **95% CI / slide-cluster bootstrap / BCa** | A range that would contain the true score in about 95% of repeated studies; wide means uncertain. It is computed by resampling whole slides. | Stratified slide-cluster bootstrap (tumour and normal slides resampled separately) with bias-corrected and accelerated intervals ([Efron 1987](https://doi.org/10.1080/01621459.1987.10478410); [Field & Welsh 2007](https://doi.org/10.1111/j.1467-9868.2007.00593.x)). |
| **Sign-flip test** | Paired test of whether one method beats another: randomly flips the sign of each slide's contribution to the BA difference. | ΔBA decomposes exactly into per-slide contributions c_s; under H₀ their signs are exchangeable, so p is the share of random sign assignments with |Σ ±c_s| ≥ |Σ c_s| ([Winkler et al. 2014](https://doi.org/10.1016/j.neuroimage.2014.01.060)). |
| **Holm correction** | Adjusts p-values when several candidates are tested at once, controlling the chance of any false positive. | Step-down family-wise error control: compare the i-th smallest of m p-values with α / (m − i + 1) ([Holm 1979](https://www.jstor.org/stable/4615733)). |
| **Seed / seed SD** | The random starting point of a training run; re-running with other seeds shows how much the score moves by chance. | Standard deviation of validation BA across independently seeded runs; an arm's prediction is its seed-averaged probability. Seed is one of the variance sources [Bouthillier et al. 2021](https://arxiv.org/abs/2103.03098) show can change benchmark conclusions. |
| **Sealed test** | The official test split is not touched until all choices are frozen and git-tagged; then every arm is scored once. | Test labels and images are refused in code until the ladder is hashed and tagged (`seal.py`), which prevents test-set reuse in model selection, a source of optimistic bias ([Cawley & Talbot 2010](https://www.jmlr.org/papers/v11/cawley10a.html)). |
| **TTA (D4)** | Test-time augmentation: average predictions over the 8 rotations/flips of a patch. | Mean logit over the dihedral group D4 (4 rotations × optional flip), the symmetry group used for PCam by [Veeling et al. 2018](https://arxiv.org/abs/1806.03962). |
| **Label cleaning** | Dropping training patches whose label the model strongly disagrees with, then retraining. | Nested OOF filtering: drop patches with |y − p̂| > 0.9 under inner-CV predictions and refit; evaluation labels stay unchanged ([PANDA 1st place](https://www.kaggle.com/c/prostate-cancer-grade-assessment/discussion/169143)). |
| **LoRA** | Fine-tuning by adding small low-rank matrices to the attention layers instead of changing all weights. | W' = W + (α / r) BA with B ∈ ℝ^{d×r}, A ∈ ℝ^{r×k} and W frozen; here on the q/k/v/o projections of all 24 blocks with α = r ([Hu et al. 2021](https://arxiv.org/abs/2106.09685); [peft](https://github.com/huggingface/peft)). |
| **LP-FT** | Start fine-tuning from the linear-probe head, which protects pretrained features (Kumar et al. 2022). | Fit the linear head on frozen features first, then fine-tune backbone and head from it, which limits feature distortion ([Kumar et al. 2022](https://arxiv.org/abs/2202.10054)). |
| **HED jitter** | Stain augmentation: randomly perturbs the haematoxylin, eosin and DAB colour channels. | Colour deconvolution to haematoxylin/eosin/DAB optical density ([scikit-image `rgb2hed`](https://scikit-image.org/docs/stable/api/skimage.color.html#skimage.color.rgb2hed)), per-channel scale and shift drawn from U(1 ± σ) and U(± σ), then back to RGB ([Tellez et al. 2019](https://arxiv.org/abs/1902.06543)). |
| **EMA of weights** | Keep a slowly moving average of the weights during training; the average is usually steadier than the last step. | θ̄ ← d θ̄ + (1 − d) θ after every step, with decay d close to 1 ([Morales-Brotons et al. 2024](https://arxiv.org/abs/2411.18704)); unlike Polyak averaging, which weights all iterates equally. |
| **Drop-path** | Randomly skip whole layers during training so the network does not depend on any single one. | Stochastic depth: each residual branch is dropped per sample with probability p ([Huang et al. 2016](https://arxiv.org/abs/1603.09382)). |
| **WiSE-FT / soup** | Interpolating fine-tuned weights back toward the starting point / averaging several fine-tuned runs. | θ(α) = θ₀ + α (θ_ft − θ₀) ([Wortsman et al. 2022a](https://arxiv.org/abs/2109.01903)); a uniform soup averages fine-tuned weights ([Wortsman et al. 2022b](https://arxiv.org/abs/2203.05482)). Here α scales the LoRA update. |
| **Successive halving** | A cheap way to try many settings: train all briefly, keep the better half, train those longer, repeat. | Budget-doubling elimination for hyperparameter search ([Jamieson & Talwalkar 2016](https://proceedings.mlr.press/v51/jamieson16.html)); here 6 lr × rank configs get 1/4 epoch, the best 3 get 1/2 epoch, and 1 is kept (`stage_c.sweep`). |
| **Fusion: stacking / greedy ensemble** | Combining several models' predictions with a learned second-level model / by forward selection of members. | Stacked generalisation on OOF predictions ([Wolpert 1992](https://doi.org/10.1016/S0893-6080(05)80023-1)); greedy forward ensemble selection ([Caruana et al. 2004](https://doi.org/10.1145/1015330.1015432)). |
| **bf16 / fp16** | Shorter number formats that halve memory and speed up the GPU at a small cost in precision. | bfloat16 keeps float32's 8-bit exponent with a 7-bit mantissa ([Kalamkar et al. 2019](https://arxiv.org/abs/1905.12322)); cached embeddings use IEEE fp16. |
| **Camelyon17-WILDS / OOD** | Patches from 5 Dutch hospitals with the same labelling rule; hospitals not used by PCam test out-of-distribution generalisation. | Patch version of CAMELYON17 with hospital as the domain; out-of-distribution (OOD) means hospitals absent from training ([Koh et al. 2021](https://arxiv.org/abs/2012.07421); [Bándi et al. 2019](https://doi.org/10.1109/TMI.2018.2867350)). |
| **Pre-registration** | Writing down the hypotheses and decision rules before seeing any results, so they cannot be bent to fit the data. | Hypotheses, primary metric, adoption rule and analysis plan committed before data loading, with a deviations log ([Nosek et al. 2018](https://doi.org/10.1073/pnas.1708274114)). |
<!-- GLOSSARY:END -->

## Data, models and licences
- **PCam:** CC0 per the [PCam README](https://github.com/basveeling/pcam); the Zenodo record lists MIT. The README lists the validation and test md5 sums swapped for all three file pairs (images, labels, meta CSVs); the Zenodo API checksums are used here.
- **Camelyon17-WILDS:** CC0 ([WILDS](https://wilds.stanford.edu/datasets/)). Obtained from the Hugging Face mirror `wltjr1007/Camelyon17-WILDS` (revision `d784d53`; its own licence field says "other") because the official CodaLab server's TLS certificate had expired when the data were fetched (early 2026-11-01; it was renewed at 13:42 UTC that day); split sizes were checked against the WILDS paper.
- **Models used under their own licences:**
  - Hibou-L/B, H-optimus-0, Prov-GigaPath, Virchow, OpenMidnight-1.1, DINOv2: Apache-2.0.
  - Midnight-12k: MIT.
  - Virchow2: CC-BY-NC-ND-4.0, aggregates only.
  - Phikon / Phikon-v2: non-commercial, aggregates only.

  Details are in [docs/licenses.md](docs/licenses.md).
- **No clinical use:** this is research code, not a medical device.

## Repository layout
```
main.py              CLI: one subcommand per phase
src/pcam_hc/         data, backbones, embedding cache, heads, ladder stages, LoRA, statistics, seal, publishing, reports, README blocks, summary graphics, paper
tests/               pytest suite
tools/eva_parity/    isolated kaiko-eva environment for the reproduction check
reports/             pre-registration, run matrix (planned-runs.md), experiment reports, summary, figures, tables, paper (Typst + PDF)
docs/                usage, data flow, licences
site/                GitHub Pages explorer
results/             aggregate results (JSON) that every number is generated from
```
