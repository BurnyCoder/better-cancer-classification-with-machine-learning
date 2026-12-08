"""Per-experiment Markdown reports rendered from results/*.json (every result number is read from results/).

Global context: the user's reporting rules require one .md file per experiment plus a summary, with
methodology, learnings and every number traceable to a results file. Each `render_*` function below
fills a fixed narrative template with values read from results/; `build_experiment_reports` writes
them to reports/experiments/. Re-running `main.py report` regenerates them after every stage.
"""

import json
import math
from collections import Counter

from pcam_hc.config import EVA, N_FOLDS, PATHS, PROJECT_ROOT
from pcam_hc.wilds import MIRROR_REVISION

EXP_DIR = PROJECT_ROOT / "reports" / "experiments"
CAMELYON16_README = "https://camelyon-dataset.s3.amazonaws.com/CAMELYON16/README.md"  # lists test_049 as "Duplicate slide"
# SelfClean's PCam label-error estimate (automatic mode, alpha 0.10, q 0.05): 589 of 327,680 images,
# arXiv:2305.17048v3 App. L.1 Table 16. A cited literature constant, not a result of this study.
SELFCLEAN_PCAM_LABEL_ERRORS, PCAM_SIZE = 589, 327_680
SELFCLEAN_RATE = SELFCLEAN_PCAM_LABEL_ERRORS / PCAM_SIZE
LITJENS = "https://academic.oup.com/gigascience/article/7/6/giy065/5026175"
JAMA = "https://jamanetwork.com/journals/jama/fullarticle/2665774"


def wilds_scanner_facts() -> dict | None:
    """Per-centre pixel sizes and makers from results/wilds_scanners.json (`main.py wilds-scanners`), summarised for the text."""
    s = _j("wilds_scanners.json")
    if not s:
        return None
    pc = s["per_centre"]
    shared = [c for c in sorted(pc) if pc[c]["um_per_px"] == pc["0"]["um_per_px"]]
    return {"shared": shared, "shared_um": pc["0"]["um_per_px"][0], "c2_lo": min(pc["2"]["um_per_px"]),
            "c2_hi": max(pc["2"]["um_per_px"]), "c4_maker": (pc["4"]["manufacturer"][0] or "?").title(), "n": s["patients"]}


def wilds_pool_md() -> str:
    """The WILDS out-of-hospital pool and why it is still open (shared by the Stage A report and the README highlights)."""
    out = ("The planned out-of-hospital pool is centres 0, 1 and 4, read as CWZ, RST and LPON from "
           "[arXiv:2404.11161v1](https://arxiv.org/abs/2404.11161v1) §2.1; it is logged as an open issue in the deviations log "
           "(the pre-registration only excludes RUMC and UMCU). ")
    if f := wilds_scanner_facts():
        out += (f"The headers of the official CAMELYON17 slide files (`results/wilds_scanners.json`, node 0 of all {f['n']} training patients) "
                f"give centres {', '.join(f['shared'][:-1])} and {f['shared'][-1]} one pixel size ({f['shared_um']:.4f} µm/px), centre 2 "
                f"{f['c2_lo']:.4f}–{f['c2_hi']:.4f} µm/px and centre 4 a {f['c4_maker']} scanner. RUMC's 3DHistech scanner, which also scanned "
                f"the CWZ and RST slides, gives 0.243 µm/px, UMCU's Hamamatsu 0.226 µm/px and LPON's scanner is a Philips "
                f"([Litjens et al. 2018]({LITJENS}); [Ehteshami Bejnordi et al. 2017]({JAMA})). So centre 2 is UMCU and centre 4 is LPON, "
                "the statement that centres 0, 3 and 4 share one scanner ([Tomar et al. 2024](https://arxiv.org/abs/2411.09373), §4.1) "
                f"does not hold, and RUMC, a Camelyon16 hospital, is one of centres {', '.join(f['shared'][:-1])} and {f['shared'][-1]}. "
                "No source we found says which one, and the colour check does not separate them. ")
    return out + "The pool is re-decided and logged before WILDS is unsealed."


def _j(name: str) -> dict | None:
    path = PATHS.results / name
    return json.loads(path.read_text()) if path.exists() else None


def _arm(name: str) -> dict | None:
    return _j(f"arms/{name}.json")


def _ba(block: dict) -> str:
    lo, hi = block["ci_ba"]
    return f"{block['ba']:.4f} [{lo:.4f}, {hi:.4f}]"


CONTROL_MODELS = {"S0_scan_dinov2_reg_l": "DINOv2-L/14-reg4 with natural-image weights: Hibou-L's size without pathology pretraining "
                                          "(a standard MLP block instead of Hibou-L's SwiGLU)",
                  "S0_scan_random_vitl_reg4": "ViT-L/14-reg4 with random weights, seed 0: Hibou-L's exact architecture config without any pretraining"}


def duplicate_slide(dv: dict) -> dict | None:
    """The train-test duplicate finding from data_verification.json: slides, coordinate matches and the
    test slide's patch counts (keys written by `data.duplicate_audit`)."""
    counts = dv.get("cross_duplicate_slide_counts_train_test")
    if not counts:
        return None
    test_slide, c = next(iter(counts.items()))
    train = [s for s in dv["cross_duplicate_slides_train_test"] if s not in counts]
    n, same = dv["cross_duplicates_train_test"], dv["cross_duplicates_same_coords_train_test"]
    return {"n": n, "same_coords": same, "test_slide": test_slide, "train_slides": train,
            "test_slide_n": c["n"], "test_slide_pos": c["positive"],
            "train_phrase": ("train slide " if len(train) == 1 else "train slides ") + ", ".join(f"`{s}`" for s in train),
            "coords_phrase": "all at identical slide coordinates" if same == n else f"{same} of {n} at identical slide coordinates"}


def render_stage_a() -> str | None:
    dv, parity, gate, s0 = _j("data_verification.json"), _j("parity.json"), _j("h2_gate.json"), _arm("S0_hibou_l_cls_linear")
    eva = _arm("S0_eva_exact_hibou_l")
    if not (dv and parity and gate and s0 and eva):
        return None
    ep = eva["eva_protocol"]
    ctrl = {k: _arm(k) for k in ("control_shuffled_labels", "control_color_histogram", "control_majority")}
    wilds = _j("wilds_data.json")
    lines = [
        "# Experiment 1 — Stage A: data verification, reproduction of Hibou-L (H2), S0 incumbent, controls",
        "",
        "*Generated by `uv run python main.py report` from `results/`; do not edit by hand.*",
        "",
        "## Question",
        "- Can the published eva PCam result for Hibou-L be reproduced with our own pipeline, to the published precision?",
        "- What is the incumbent's cross-validated performance?",
        "- Do the controls behave as sanity checks should?",
        "",
        "## Data verification (`results/data_verification.json`)",
        f"- **Split sizes and slides:**",
        f"  - train {dv['train_n']:,} patches / {dv['train_slides']} slides ({dv['train_tumour_slides']} with tumour);",
        f"  - valid {dv['valid_n']:,} / {dv['valid_slides']} ({dv['valid_tumour_slides']});",
        f"  - test {dv['test_n']:,} / {dv['test_slides']} ({dv['test_tumour_slides']}).",
        f"- **Shared slides between splits:** train–valid {dv['shared_slides_train_valid']}, train–test "
        f"{dv['shared_slides_train_test']}, valid–test {dv['shared_slides_valid_test']}. Labels match the meta CSVs in every split: "
        f"{dv['train_label_matches_meta'] and dv['valid_label_matches_meta'] and dv['test_label_matches_meta']}.",
        "- **Exact pixel duplicates within splits** (extra copies / groups): "
        + ", ".join(f"{s} {dv[f'{s}_within_split_duplicates']:,} / {dv[f'{s}_duplicate_groups']:,}" for s in ("train", "valid", "test")) + ". "
        f"Groups with conflicting labels: {sum(dv[f'{s}_duplicate_groups_label_conflict'] for s in ('train', 'valid', 'test'))}; "
        f"groups spanning more than one slide: {sum(dv[f'{s}_duplicate_groups_multi_slide'] for s in ('train', 'valid', 'test'))}"
        + (", so slide-grouped folds keep every copy in one fold and duplicates cannot leak across CV folds."
           if not any(dv[f'{s}_duplicate_groups_multi_slide'] for s in ('train', 'valid', 'test')) else
           "; those groups can straddle CV folds."),
        f"- **Exact duplicates across splits:** train–test {dv['cross_duplicates_train_test']}, train–valid "
        f"{dv['cross_duplicates_train_valid']}, valid–test {dv['cross_duplicates_valid_test']}.",
    ]
    if dup := duplicate_slide(dv):
        lines += [
            f"  - The {dup['n']} train–test duplicates come from test slide `{dup['test_slide']}` and {dup['train_phrase']}, "
            f"{dup['coords_phrase']}, which indicates a duplicate scan.",
            f"  - The official [CAMELYON16 README]({CAMELYON16_README}) lists test_049 as a \"Duplicate slide\" that was intentionally removed "
            f"from the data set; PCam's test split still contains it ({dup['test_slide_n']:,} patches, {dup['test_slide_pos']:,} with tumour).",
            "  - Decision while test was still sealed: report every test metric also without that slide (deviations log).",
        ]
    lines += [
        "",
        "## Reproducing Hibou-L (H2 gate)",
        f"**Embedding parity** (`results/parity.json`), first {parity['n']} validation patches, against kaiko-eva running Hibou's own remote code "
        "(transformers 4.46.3, pinned in `tools/eva_parity`):",
        f"- fp32 native: mean cosine {parity['fp32_cpu']['mean_cosine']:.6f}, max |Δ| {parity['fp32_cpu']['max_abs_diff']:.2e}. The native transformers class is numerically identical to the remote code.",
        f"- bf16 GPU (used for all embeddings): mean cosine {parity['bf16_gpu']['mean_cosine']:.4f}, minimum {parity['bf16_gpu']['min_cosine']:.4f}. The gate requires > 0.999, so it passes. bf16 rounding perturbs a few patches noticeably.",
        "",
        f"**eva-exact probe** (CLS, `nn.Linear`, AdamW {ep['lr']:g}, batch {ep['batch_size']}, ≤ {ep['max_steps']:,} steps, early stopping on valid BA "
        f"with patience {ep['patience']}, {gate['n_seeds']} seeds):",
        f"- Valid BA per seed: mean {gate['valid_ba_seed_mean']:.4f} ± {gate['valid_ba_seed_sd']:.4f}, against eva's published {gate['target']:.3f}. "
        f"Gate (±{gate['tolerance']:.3f}): **{'pass' if gate['pass'] else 'fail'}**.",
        f"- Seed-averaged prediction: {_ba(eva['valid']['seed_avg'])}, AUROC {eva['valid']['seed_avg']['auroc']:.4f}.",
        "",
        "## S0: the original Hibou-L probe under the CV protocol",
        f"Every later step is compared with this arm: Hibou-L CLS with the eva linear head, a fixed {EVA.max_steps:,} steps and no valid early stopping, "
        f"{N_FOLDS} slide-grouped folds × {s0['oof']['n_seeds']} seeds.",
        f"- OOF BA {_ba(s0['oof']['seed_avg'])}, AUROC {s0['oof']['seed_avg']['auroc']:.4f}, seed SD {s0['oof']['seed_sd']['ba']:.4f}.",
        f"- Valid BA {_ba(s0['valid']['seed_avg'])}.",
        f"- The valid interval is {(s0['valid']['seed_avg']['ci_ba'][1] - s0['valid']['seed_avg']['ci_ba'][0]) / (s0['oof']['seed_avg']['ci_ba'][1] - s0['oof']['seed_avg']['ci_ba'][0]):.1f}× wider than the OOF interval: valid has only {dv['valid_slides']} slides, {dv['valid_tumour_slides']} with tumour. That is why the pre-registration makes valid a one-shot *no-harm* gate and selects on train CV.",
        "",
        "## Controls",
    ]
    for name, r in ctrl.items():
        if r is None:
            continue
        oof = _ba(r["oof"]["seed_avg"]) if "oof" in r else "—"
        lines.append(f"- `{name}`: OOF BA {oof}; valid BA {_ba(r['valid']['seed_avg'])}. {r['description']}.")
    models = {n: _arm(n) for n in CONTROL_MODELS}
    for name, r in models.items():
        if r is not None:
            lines.append(f"- `{name}` ({CONTROL_MODELS[name]}): OOF BA {_ba(r['oof']['seed_avg'])}; valid BA {_ba(r['valid']['seed_avg'])}. "
                         f"Same CLS + eva linear head, CV protocol, {r['oof']['n_seeds']} seed{'s' if r['oof']['n_seeds'] > 1 else ''}.")
    lines += [
        "",
        "**Interpretation:**",
        "- Shuffled labels land at chance, so no leakage path lets labels reach the predictions.",
        "- A colour histogram (32 bins per RGB channel) with logistic regression already separates tumour from normal far above chance, but stays far below the foundation model.",
    ]
    if all(models.values()):
        nat, rnd = (models[n]["oof"]["seed_avg"]["ba"] for n in CONTROL_MODELS)
        hib, col = s0["oof"]["seed_avg"]["ba"], ctrl["control_color_histogram"]["oof"]["seed_avg"]["ba"]
        lines.append(f"- **Same size, different weights** (unpaired point estimates, OOF BA; DINOv2-L also differs in its MLP block): pathology pretraining (Hibou-L) "
                     f"is {100 * (hib - nat):.1f} pt above natural-image pretraining (DINOv2-L), which is {100 * (nat - rnd):.1f} pt above "
                     f"random weights. Random-weight features score close to the colour histogram ({rnd:.3f} vs. {col:.3f}), consistent "
                     "with them carrying mostly colour and texture statistics (not tested directly).")
    lines.append("")
    if wilds:
        hc = wilds["hospital_check"]
        lines += [
            "## Camelyon17-WILDS preparation (`results/wilds_data.json`; no predictions yet)",
            "- **Source:** the official CodaLab download failed on 2026-11-01 because its TLS certificate had expired. The data come from the Hugging Face parquet mirror "
            f"`wltjr1007/Camelyon17-WILDS` (revision `{MIRROR_REVISION[:7]}`).",
            f"- **Count check:** train/val/test sizes match the WILDS paper "
            f"({wilds['train_matches_paper']}/{wilds['val_matches_paper']}/{wilds['test_matches_paper']}); {wilds['n_slides']} slides.",
            f"- **Fixed subsample:** ≤1,000 patches per slide, seed 0, {sum(wilds['subsample_per_center'].values()):,} patches.",
            "- **Hospital check** (L1 distance of mean colour histograms):",
            f"  - The assumed RUMC/UMCU split of PCam slides is far more separated ({hc['pcam_assumed_hospital_split_l1']:.2f}) than a random slide split ({hc['pcam_random_slide_split_l1']:.2f}), which supports the slide-numbering assumption"
            + ("" if "reference.csv" in hc["reference_rule"] else
               " (this run put normal_144, a RUMC slide in the official CAMELYON16 reference.csv, in the UMCU group; fixed in code for the next run)")
            + ".",
            f"  - WILDS centre 2 (the official WILDS *test* hospital) is closest to UMCU ({hc['l1_distance_to_pcam_hospital']['2']['UMCU']:.2f} vs. {hc['l1_distance_to_pcam_hospital']['2']['RUMC']:.2f}), "
            "so it is most likely UMCU, a Camelyon16 source hospital, and not out-of-distribution for PCam-trained models.",
            "  - " + wilds_pool_md(),
            "",
        ]
    lines += [
        "## Learnings",
        "*Timings and rates are approximate observations from the (uncommitted) run logs.*",
        "- **HF login token.** Overriding `HF_HOME` to move the model cache hid the stored Hugging Face login token, and licence-accepted models returned 401. Use `HF_HUB_CACHE` instead.",
        "- **Hibou-L without remote code.** Hibou's custom `Dinov2ModelWithRegisters` maps cleanly onto transformers 5's native `Dinov2WithRegistersModel`, so it runs without remote code. The fp32 outputs are identical.",
        "- **`hf download` reliability.** The `hf download` CLI silently skipped some repositories; `snapshot_download` from Python was reliable.",
        "- **One GPU job at a time.** On an 8 GB laptop GPU with about 2 GB held by the desktop, two concurrent GPU jobs page memory through WDDM and the embedding rate drops from about 160 to about 60 img/s.",
        "- **Bootstrap cost.** AUROC bootstrap CIs over 262k OOF predictions cost about 10 min per arm at 10,000 replicates, so AUROC intervals now use 2,000 (deviation log).",
        "",
    ]
    return "\n".join(lines)


# Static facts about each network, with sources (model cards / papers); metrics are filled from results.
NETWORKS = [
    ("hibou_l", "Hibou-L", "ViT-L/14 + 4 registers, SwiGLU (config), ~304M (HF weights)", "DINOv2 self-supervised (student-teacher distillation, masked tokens)",
     "1.2B patches from 936k H&E + 202k non-H&E private slides", "https://arxiv.org/abs/2406.05074, https://huggingface.co/histai/hibou-L"),
    ("hibou_b", "Hibou-B", "ViT-B/14 + 4 registers, 86M", "DINOv2", "512M tiles, same private data as Hibou-L", "https://arxiv.org/abs/2406.05074"),
    ("prov_gigapath", "Prov-GigaPath (tile)", "ViT-g with 16×16 patches (config), ~1.1B", "DINOv2", "1.3B tiles, 171k Providence slides", "https://doi.org/10.1038/s41586-024-07441-w"),
    ("h_optimus_0", "H-optimus-0", "ViT-g/14 + 4 registers, 1.1B", "DINOv2-style SSL", "proprietary, >500k slides", "https://huggingface.co/bioptimus/H-optimus-0"),
    ("virchow2", "Virchow2", "ViT-H/14 + 4 registers, 632M", "DINOv2 with pathology-specific changes", "3.1M MSKCC slides, mixed magnification", "https://arxiv.org/abs/2408.00738"),
    ("virchow", "Virchow", "ViT-H/14, 632M", "DINOv2", "1.5M MSKCC slides at 20x", "https://huggingface.co/paige-ai/Virchow"),
    ("midnight", "Midnight-12k", "ViT-g/14, 1.1B", "DINOv2 + KDE regulariser, initialised from natural-image DINOv2 ViT-g/14", "12k TCGA slides", "https://arxiv.org/abs/2504.05186"),
    ("openmidnight", "OpenMidnight-1.1", "ViT-g/14 + 4 registers", "DINOv2-style SSL", "not stated on card", "https://huggingface.co/medarc/OpenMidnight-1.1"),
    ("phikon", "Phikon", "ViT-B/16, 86M", "iBOT", "TCGA tiles", "https://huggingface.co/owkin/phikon"),
    ("phikon_v2", "Phikon-v2", "ViT-L/16, 303M", "DINOv2", "public cohorts incl. TCGA, CPTAC, GTEx, TCIA (PANCAN-XL)", "https://huggingface.co/owkin/phikon-v2"),
    ("dinov2_reg_l", "DINOv2-L (control)", "ViT-L/14 + 4 registers, standard MLP (config), ~304M (HF weights)", "DINOv2", "LVD-142M natural images",
     "https://arxiv.org/abs/2304.07193, https://arxiv.org/abs/2309.16588"),
    ("random_vitl_reg4", "Random ViT-L (control)", "Hibou-L's config (ViT-L/14 + 4 registers, SwiGLU), 304M", "none (random init)", "none", "—"),
]

# Jargon used in the README, reports and paper: (term, plain-language explanation, expert definition with source).
# Rendered as a table in the README (report_readme.glossary_md) and as a list in the experiments summary.
GLOSSARY = [
    ("PCam / PatchCamelyon", "327,680 small (96×96 px) image patches cut from lymph-node slides; label = tumour in the centre 32×32 px.",
     "Binary patch benchmark from Camelyon16 H&E slides at 10× (about 0.97 µm/px); label 1 if at least one tumour pixel lies in the centre 32×32 px; "
     "official slide-disjoint train/valid/test splits ([Veeling et al. 2018](https://arxiv.org/abs/1806.03962); [PCam README](https://github.com/basveeling/pcam))."),
    ("Sentinel lymph node / metastasis", "The first lymph node that cancer cells from a breast tumour reach; tumour cells found there (a metastasis) change staging and treatment.",
     "Nodal metastasis detection in H&E sections of sentinel nodes, the Camelyon16 task ([Ehteshami Bejnordi et al. 2017](https://jamanetwork.com/journals/jama/fullarticle/2665774))."),
    ("H&E", "The standard pink-and-purple tissue stain: haematoxylin colours cell nuclei blue-purple, eosin colours the rest pink.",
     "Haematoxylin and eosin staining, the routine histology stain ([Fischer et al. 2008](https://doi.org/10.1101/pdb.prot4986))."),
    ("Slide (WSI)", "One whole scanned glass slide. Many patches come from one slide and resemble each other, so statistics resample whole slides.",
     "Whole-slide image; patches of one slide share patient, stain and scanner, so the slide is the unit of fold assignment and of resampling "
     "([Field & Welsh 2007](https://doi.org/10.1111/j.1467-9868.2007.00593.x))."),
    ("Foundation model", "A large network pretrained without labels on millions of pathology images; reused as a feature extractor.",
     "Encoder pretrained by self-supervised learning on unlabelled histology tiles, then used frozen or adapted for downstream tasks "
     "([Nechaev et al. 2024](https://arxiv.org/abs/2406.05074); [eva leaderboard](https://kaiko-ai.github.io/eva/main/leaderboards/))."),
    ("ViT-L/14", "A large vision transformer: it cuts the image into 14×14-pixel squares and lets every square look at every other square.",
     "Vision Transformer, Large: 24 blocks, width 1024, 16 attention heads, patch size 14 ([Dosovitskiy et al. 2020](https://arxiv.org/abs/2010.11929); "
     "[Hibou-L config](https://huggingface.co/histai/hibou-L/blob/main/config.json))."),
    ("Embedding / CLS token / patch tokens / registers", "The vector a ViT outputs for an image: a summary token (CLS), one token per 14×14 px piece (patch tokens), and extra 'register' tokens that are excluded from averages.",
     "For a 224 px input the sequence is [CLS] + 4 registers + 256 patch tokens; the final-LayerNorm CLS output is the image embedding; registers absorb "
     "high-norm artefact tokens ([Darcet et al. 2023](https://arxiv.org/abs/2309.16588))."),
    ("SwiGLU", "A gated layer inside each transformer block that decides how much of each signal passes on.",
     "Feed-forward block W₂(SiLU(W₁x) ⊙ W₃x) ([Shazeer 2020](https://arxiv.org/abs/2002.05202)); Hibou-L's config sets `use_swiglu_ffn: true`."),
    ("DINOv2", "A way to pretrain an image model without labels: it learns to give matching answers for different crops of the same image.",
     "Self-distillation from a momentum teacher (DINO loss on CLS) plus a masked-token iBOT loss and a KoLeo regulariser ([Oquab et al. 2023](https://arxiv.org/abs/2304.07193))."),
    ("Linear probe", "A single linear layer trained on frozen embeddings; the standard way to measure how good the features are (eva protocol).",
     "Logistic model p = σ(wᵀz + b) on frozen features z, a measure of linear separability ([Alain & Bengio 2016](https://arxiv.org/abs/1610.01644))."),
    ("eva", "kaiko.ai's open-source tool that tests pathology foundation models in one fixed way; its public leaderboard is the published baseline here.",
     ("Evaluation framework for pathology FMs ([kaiko-ai/eva](https://github.com/kaiko-ai/eva)); its PCam protocol is a linear head on the frozen CLS "
      "token with BCE, AdamW and early stopping on validation BA ([config](https://github.com/kaiko-ai/eva/blob/main/configs/vision/pathology/offline/classification/patch_camelyon.yaml)).")),
    ("Logistic regression / MLP head", ("Two other small classifiers tried on the frozen features: a linear one that penalises large weights, "
                                        "and one with a hidden layer that can learn curved decision boundaries."),
     ("L2 logistic regression on z-scored features with scikit-learn's objective ([docs](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression)), "
      "C chosen by inner grouped CV, solved by full-batch [L-BFGS](https://pytorch.org/docs/stable/generated/torch.optim.LBFGS.html); "
      "MLP: Linear(d, 512) → GELU → dropout 0.1 → Linear(512, 1) (`heads.py`).")),
    ("Logit", "The model's raw score before it becomes a probability; above zero means tumour is more likely than not.",
     "Log-odds log(p / (1 − p)); p = σ(logit) with the logistic sigmoid ([logit](https://en.wikipedia.org/wiki/Logit))."),
    ("Balanced accuracy (BA)", "Mean of sensitivity and specificity at a 0.5 probability threshold; the primary metric.",
     "BA = ½ (TP / (TP + FN) + TN / (TN + FP)), robust to class imbalance ([Brodersen et al. 2010](https://doi.org/10.1109/ICPR.2010.764))."),
    ("AUROC", "Probability that a random tumour patch scores higher than a random normal patch; threshold-free.",
     "Area under the ROC curve, equal to the Mann–Whitney probability P(s⁺ > s⁻) ([Hanley & McNeil 1982](https://doi.org/10.1148/radiology.143.1.7063747))."),
    ("pt (percentage point)", "A gain of 1 pt means the score moved by one percent of all cases, e.g. from 93.7% to 94.7%.",
     "Absolute difference of two proportions × 100; not a relative percentage ([percentage point](https://en.wikipedia.org/wiki/Percentage_point))."),
    ("OOF (out-of-fold)", "Predictions for each training patch from a model that never saw that patch's slide (5 slide-grouped folds).",
     ("k-fold cross-validation with folds grouped by slide and stratified by tumour slides; each patch is predicted by the fold model trained without its slide "
      "(slides split by scikit-learn [`StratifiedKFold`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedKFold.html) in `data.make_folds`).")),
    ("95% CI / slide-cluster bootstrap / BCa", "A range that would contain the true score in about 95% of repeated studies; wide means uncertain. It is computed by resampling whole slides.",
     "Stratified slide-cluster bootstrap (tumour and normal slides resampled separately) with bias-corrected and accelerated intervals "
     "([Efron 1987](https://doi.org/10.1080/01621459.1987.10478410); [Field & Welsh 2007](https://doi.org/10.1111/j.1467-9868.2007.00593.x))."),
    ("Sign-flip test", "Paired test of whether one method beats another: randomly flips the sign of each slide's contribution to the BA difference.",
     "ΔBA decomposes exactly into per-slide contributions c_s; under H₀ their signs are exchangeable, so p is the share of random sign assignments with "
     "|Σ ±c_s| ≥ |Σ c_s| ([Winkler et al. 2014](https://doi.org/10.1016/j.neuroimage.2014.01.060))."),
    ("Holm correction", "Adjusts p-values when several candidates are tested at once, controlling the chance of any false positive.",
     "Step-down family-wise error control: compare the i-th smallest of m p-values with α / (m − i + 1) ([Holm 1979](https://www.jstor.org/stable/4615733))."),
    ("Seed / seed SD", "The random starting point of a training run; re-running with other seeds shows how much the score moves by chance.",
     ("Standard deviation of validation BA across independently seeded runs; an arm's prediction is its seed-averaged probability. Seed is one of the variance sources "
      "[Bouthillier et al. 2021](https://arxiv.org/abs/2103.03098) show can change benchmark conclusions.")),
    ("Sealed test", "The official test split is not touched until all choices are frozen and git-tagged; then every arm is scored once.",
     ("Test labels and images are refused in code until the ladder is hashed and tagged (`seal.py`), which prevents test-set reuse in model selection, a source of optimistic bias "
      "([Cawley & Talbot 2010](https://www.jmlr.org/papers/v11/cawley10a.html)).")),
    ("TTA (D4)", "Test-time augmentation: average predictions over the 8 rotations/flips of a patch.",
     "Mean logit over the dihedral group D4 (4 rotations × optional flip), the symmetry group used for PCam by [Veeling et al. 2018](https://arxiv.org/abs/1806.03962)."),
    ("Label cleaning", "Dropping training patches whose label the model strongly disagrees with, then retraining.",
     "Nested OOF filtering: drop patches with |y − p̂| > 0.9 under inner-CV predictions and refit; evaluation labels stay unchanged "
     "([PANDA 1st place](https://www.kaggle.com/c/prostate-cancer-grade-assessment/discussion/169143))."),
    ("LoRA", "Fine-tuning by adding small low-rank matrices to the attention layers instead of changing all weights.",
     "W' = W + (α / r) BA with B ∈ ℝ^{d×r}, A ∈ ℝ^{r×k} and W frozen; here on the q/k/v/o projections of all 24 blocks with α = r "
     "([Hu et al. 2021](https://arxiv.org/abs/2106.09685); [peft](https://github.com/huggingface/peft))."),
    ("LP-FT", "Start fine-tuning from the linear-probe head, which protects pretrained features (Kumar et al. 2022).",
     "Fit the linear head on frozen features first, then fine-tune backbone and head from it, which limits feature distortion ([Kumar et al. 2022](https://arxiv.org/abs/2202.10054))."),
    ("HED jitter", "Stain augmentation: randomly perturbs the haematoxylin, eosin and DAB colour channels.",
     "Colour deconvolution to haematoxylin/eosin/DAB optical density ([scikit-image `rgb2hed`](https://scikit-image.org/docs/stable/api/skimage.color.html#skimage.color.rgb2hed)), "
     "per-channel scale and shift drawn from U(1 ± σ) and U(± σ), then back to RGB ([Tellez et al. 2019](https://arxiv.org/abs/1902.06543))."),
    ("EMA of weights", "Keep a slowly moving average of the weights during training; the average is usually steadier than the last step.",
     "θ̄ ← d θ̄ + (1 − d) θ after every step, with decay d close to 1 ([Morales-Brotons et al. 2024](https://arxiv.org/abs/2411.18704)); "
     "unlike Polyak averaging, which weights all iterates equally."),
    ("Drop-path", "Randomly skip whole layers during training so the network does not depend on any single one.",
     "Stochastic depth: each residual branch is dropped per sample with probability p ([Huang et al. 2016](https://arxiv.org/abs/1603.09382))."),
    ("WiSE-FT / soup", "Interpolating fine-tuned weights back toward the starting point / averaging several fine-tuned runs.",
     "θ(α) = θ₀ + α (θ_ft − θ₀) ([Wortsman et al. 2022a](https://arxiv.org/abs/2109.01903)); a uniform soup averages fine-tuned weights "
     "([Wortsman et al. 2022b](https://arxiv.org/abs/2203.05482)). Here α scales the LoRA update."),
    ("Successive halving", "A cheap way to try many settings: train all briefly, keep the better half, train those longer, repeat.",
     ("Budget-doubling elimination for hyperparameter search ([Jamieson & Talwalkar 2016](https://proceedings.mlr.press/v51/jamieson16.html)); "
      "here 6 lr × rank configs get 1/4 epoch, the best 3 get 1/2 epoch, and 1 is kept (`stage_c.sweep`).")),
    ("Fusion: stacking / greedy ensemble", "Combining several models' predictions with a learned second-level model / by forward selection of members.",
     "Stacked generalisation on OOF predictions ([Wolpert 1992](https://doi.org/10.1016/S0893-6080(05)80023-1)); greedy forward ensemble selection "
     "([Caruana et al. 2004](https://doi.org/10.1145/1015330.1015432))."),
    ("bf16 / fp16", "Shorter number formats that halve memory and speed up the GPU at a small cost in precision.",
     "bfloat16 keeps float32's 8-bit exponent with a 7-bit mantissa ([Kalamkar et al. 2019](https://arxiv.org/abs/1905.12322)); cached embeddings use IEEE fp16."),
    ("Camelyon17-WILDS / OOD", "Patches from 5 Dutch hospitals with the same labelling rule; hospitals not used by PCam test out-of-distribution generalisation.",
     "Patch version of CAMELYON17 with hospital as the domain; out-of-distribution (OOD) means hospitals absent from training "
     "([Koh et al. 2021](https://arxiv.org/abs/2012.07421); [Bándi et al. 2019](https://doi.org/10.1109/TMI.2018.2867350))."),
    ("Pre-registration", "Writing down the hypotheses and decision rules before seeing any results, so they cannot be bent to fit the data.",
     "Hypotheses, primary metric, adoption rule and analysis plan committed before data loading, with a deviations log "
     "([Nosek et al. 2018](https://doi.org/10.1073/pnas.1708274114))."),
]


# Classifiers trained here: (arm, plain-language description, trainable part, algorithm/objective, data/curriculum).
TRAINED = [
    ("S0_hibou_l_cls_linear", "The original: Hibou-L's summary vector of a patch fed to one weighted sum",
     "linear head (1,025 weights); Hibou-L frozen", "AdamW, binary cross-entropy, 12,500 steps", "all train slides; no curriculum"),
    ("S3b_oof_label_cleaning", "The original, retrained after removing patches whose label looked wrong",
     "linear head; Hibou-L frozen", "as above", "train minus patches whose out-of-fold prediction is more than 0.9 away from the label"),
    ("S5_lora", "Best model: Hibou-L itself slightly adjusted for this task",
     "LoRA adapters (rank 16) in all 24 attention blocks + head", "AdamW with warm-up + cosine schedule, BCE, EMA of weights",
     "folds 1–4, cleaned; two stages: linear probe first, then fine-tuning (LP-FT); rotations/flips + stain jitter"),
    ("H4_aug_control", "Control: the original, trained on LoRA's training patches recoloured/rotated with LoRA's augmentation recipe",
     "linear head; Hibou-L frozen", "AdamW, BCE", "folds 1–4, cleaned, one seeded random augmented view per patch (not LoRA's draws)"),
    ("S0_scan_dinov2_reg_l", "Control: a network of Hibou-L's size pretrained on everyday photos instead of pathology",
     "linear head; DINOv2-L frozen", "AdamW, BCE", "all train slides"),
    ("S0_scan_random_vitl_reg4", "Control: Hibou-L's architecture with random, untrained weights",
     "linear head; random ViT-L frozen", "AdamW, BCE", "all train slides"),
    ("control_color_histogram", "Control: uses only the colour distribution of the patch",
     "logistic regression on RGB histograms (3 × 32 bins)", "L-BFGS, logistic loss", "all train slides"),
    ("control_shuffled_labels", "Control: trained on shuffled labels, so it can only guess",
     "linear head; Hibou-L frozen", "AdamW, BCE", "train with permuted labels"),
]


def render_summary() -> str:
    arms = {p.stem: json.loads(p.read_text()) for p in sorted((PATHS.results / "arms").glob("*.json"))}
    lad = _j("ladder.json") or {}
    steps = [json.loads(p.read_text()) for p in sorted((PATHS.results / "steps").glob("*.json"), key=lambda p: p.stat().st_mtime)]
    dv = _j("data_verification.json") or {}
    lines = ["# Summary of all experiments", "",
             "*Generated by `uv run python main.py report`; every result number is read from `results/`.*", "",
             "## In plain words",
             "We take the pathology foundation model with the best published frozen-probe score for spotting breast-cancer metastases "
             "in small lymph-node image patches (Hibou-L, on the kaiko eva leaderboard) and test, one pre-announced idea at a time, "
             "whether it can be made more accurate. "
             "Each idea is kept only if it clearly helps on training data split by slide *and* does not hurt on a separate "
             "validation set. The official test set is locked until the end so that we cannot fool ourselves.", "",
             "## Ladder so far", ""]
    if steps:
        lines += ["| Step | Incumbent | Best candidate | Adopted |", "|---|---|---|---|"]
        for s in steps:
            lines.append(f"| {s['step']} | `{s['incumbent']}` | `{s['winner']}` | {'yes' if s['adopted'] else 'no'} |")
        lines.append(f"\nBest Hibou-L pipeline: `{lad.get('hibou_incumbent', lad.get('incumbent'))}`. Frozen-feature incumbent "
                     f"(the input to the postponed S4 fusion): `{lad.get('incumbent')}`.\n")
    else:
        lines.append("No ladder step decided yet.\n")
    lines += ["## Networks", "",
              "| Network | Architecture | Training objective | Pretraining data | PCam OOF BA (CLS probe, this study) | Source |",
              "|---|---|---|---|---|---|"]
    for key, name, arch, obj, data, src in NETWORKS:
        arm = arms.get("S0_hibou_l_cls_linear" if key == "hibou_l" else f"S0_scan_{key}")
        ba = _ba(arm["oof"]["seed_avg"]) if arm and "oof" in arm else "pending"
        lines.append(f"| {name} | {arch} | {obj} | {data} | {ba} | {src} |")
    lines += ["", f"## Main classifiers ({sum(a in arms for a, *_ in TRAINED)} of the {len(arms)} arms; every arm is in the README results table)", "",
              "All are evaluated on H&E-stained lymph-node patches (PCam, 96×96 px); \"valid BA\" is balanced accuracy on the "
              f"{dv.get('valid_slides', '')} validation slides.", "",
              "| Classifier | In plain words | What is trained | Algorithm and objective | Data and curriculum | Valid BA [95% CI] |",
              "|---|---|---|---|---|---|"]
    for arm, plain, trained, algo, data in TRAINED:
        r = arms.get(arm)
        if r:
            lines.append(f"| `{arm}` | {plain} | {trained} | {algo} | {data} | {_ba(r['valid']['seed_avg'])} |")
    lines += ["", "## Experiments", ""]
    for p in sorted(EXP_DIR.glob("[0-9]*.md")):
        lines.append(f"- [{p.stem}](experiments/{p.name})")
    lines += ["", "## Glossary", ""] + [f"- **{t}**: {plain} *For experts:* {expert}" for t, plain, expert in GLOSSARY]
    return "\n".join(lines) + "\n"


STEP_OF = {"S1_": "S1 representation", "S2_": "S2 head", "S3_": "S3 D4 TTA", "S3b_": "S3b label cleaning",
           "S5_": "S5 LoRA", "S5b_": "S5b weight space", "H4_": "H4 control (frozen, LoRA's augmentation)"}


def ladder_rows() -> list[dict]:
    """One row per trained ladder classifier with its paired difference from the original Hibou-L."""
    rows = []
    for p in sorted((PATHS.results / "comparisons").glob("*_vs_baseline.json")) if (PATHS.results / "comparisons").exists() else []:
        c = json.loads(p.read_text())
        arm = _arm(c["arm"])
        if arm is None:
            continue
        step = next((v for k, v in sorted(STEP_OF.items(), key=lambda kv: -len(kv[0])) if c["arm"].startswith(k)), "?")
        rows.append({"arm": c["arm"], "step": step, "description": arm.get("description", ""),
                     "oof": arm["oof"]["seed_avg"], "valid": arm["valid"]["seed_avg"], "cmp": c,
                     "subset": arm.get("oof_subset", "all train")})
    return rows


def ref_label(cmp: dict) -> str:
    """OOF reference of a paired comparison with its patch count, e.g. 'original (262,144)'."""
    ref = "original" if cmp["reference_oof"] == "S0_hibou_l_cls_linear" else cmp["reference_oof"]
    return f"{ref} ({cmp['oof_patches']:,})"


def ladder_table_md(rows: list[dict]) -> str:
    out = ["| Step | Classifier | OOF BA [95% CI] | OOF reference (patches) | Δ OOF vs reference [95% CI] | sign-flip p | Valid BA | Δ valid vs original |",
           "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        d, v = r["cmp"]["oof"], r["cmp"]["valid"]
        out.append(f"| {r['step']} | `{r['arm']}` | {_ba(r['oof'])} | {ref_label(r['cmp'])} | {100 * d['delta_ba']:+.2f} pt [{100 * d['ci_ba'][0]:+.2f}, "
                   f"{100 * d['ci_ba'][1]:+.2f}] | {d['p_signflip']:.3g} | {r['valid']['ba']:.4f} | {100 * v['delta_ba']:+.2f} pt |")
    return "\n".join(out)


def _s2_learnings(steps: list[dict]) -> list[str]:
    """S2 learnings, every number read from the S2 arm and step files."""
    lr, step = _arm("S2_logreg"), next((s for s in steps if s["step"] == "S2_head"), None)
    if lr is None or step is None:
        return []
    path = ", ".join(f"C={c}: {ba:.4f}" for c, ba in lr["cv_ba_per_C"].items())
    v = step["comparisons"]["S2_logreg"]["valid"]
    lines = ["", "## S2 learnings",
             f"- **Logistic regression prefers the strongest regularisation on the grid.** The inner CV chose C = "
             f"{min(lr['chosen_C_per_fold'])} in all {len(lr['chosen_C_per_fold'])} outer folds. CV BA falls as C "
             f"grows to 1 and is flat beyond ({path}). The optimum probably lies below the pre-registered grid; the grid "
             "was not extended after seeing this, so S2 under-tests logistic regression (limitation).",
             f"- **The gate miss is within noise.** Logistic regression beat the original on OOF (Holm p "
             f"{step['holm_p']['S2_logreg']:.3g}), but its valid ΔBA was {100 * v['delta_ba']:+.2f} pt "
             f"[{100 * v['ci_ba'][0]:+.2f}, {100 * v['ci_ba'][1]:+.2f}]. The pre-registered gate needs ΔBA ≥ 0, so it "
             "was rejected; the valid data cannot tell the two heads apart."]
    if "S2_mlp" in step["comparisons"]:
        m = step["comparisons"]["S2_mlp"]
        lines.append(f"- **The MLP is clearly worse** (Δ OOF {100 * m['oof']['delta_ba']:+.2f} pt, Δ valid "
                     f"{100 * m['valid']['delta_ba']:+.2f} pt). Untested hypothesis, consistent with the C result: inside "
                     f"CV there is no validation split for early stopping, so it trains the full {EVA.max_steps:,} eva steps "
                     f"(≈{EVA.max_steps * EVA.batch_size / (_j('data_verification.json')['train_n'] * (N_FOLDS - 1) / N_FOLDS):.0f} epochs) and overfits the training slides. "
                     "The MLP was not tuned (fixed width 512, dropout 0.1).")
    return lines


def _pt(cm: dict, part: str) -> str:
    """Paired Δ BA with its 95% CI in points, e.g. '+0.77 pt [+0.27, +1.41]'."""
    x = cm[part]
    return f"{100 * x['delta_ba']:+.2f} pt [{100 * x['ci_ba'][0]:+.2f}, {100 * x['ci_ba'][1]:+.2f}]"


REFERENCE_ARMS = {"S3_no_tta_train64k"}  # S3's identity-view reference (the original recipe, 1 seed), not a change


def frozen_changes(rows: list[dict]) -> list[dict]:
    """Ladder rows that are frozen-feature changes (not LoRA, not the H4 control, not a reference arm)."""
    return [r for r in rows if not r["arm"].startswith(("S5", "H4")) and r["arm"] not in REFERENCE_ARMS]


def seed_offset() -> dict | None:
    """The single-seed effect on validation: the original recipe with seed 0 only (S3's identity-view arm)
    vs. the 5-seed original. One-seed head arms carry this offset in their Δ valid vs. the original."""
    c, s0 = _j("comparisons/S3_no_tta_train64k_vs_baseline.json"), _arm("S0_hibou_l_cls_linear")
    return {"cmp": c, "valid_seed_sd": s0["valid"]["seed_sd"]["ba"], "oof_seed_sd": s0["oof"]["seed_sd"]["ba"],
            "n_seeds": s0["valid"]["n_seeds"]} if c and s0 else None


def review_findings() -> list[str]:
    """Code-review findings on S5 and H4 (2026-11-01), every number from results/. Shared by the ladder report
    and the paper's limitations. The code is fixed for future runs; the S5/H4/S5b results above predate the fixes."""
    out = []
    if m := _j("lora_mask_audit.json"):
        out.append(f"Cleaning mask: S5 and H4 trained on folds 1–4 minus {m['dropped_by_used_mask']:,} patches flagged by S3b's full-train OOF "
                   f"predictions, whose heads also saw fold-0 labels. S3b's nested fold-0 mask drops {m['dropped_by_nested_mask']:,}; "
                   f"{m['patches_trained_differently']:,} of {m['lora_train_candidates']:,} patches differ. This is a small label leak into the "
                   "fold-0 comparisons (S5 vs. the original or S3b, S5b selection); the validation comparisons use no validation label and are unaffected.")
    if h := _j("hed_strength.json"):
        out.append(f"Stain augmentation strength: σ = {h['sigma']} in scikit-image stain units (optical density divided by ln(10⁶)) shifts "
                   f"each stain by up to {h['beta_max_optical_density']:.2f} in natural-log optical density "
                   f"({h['beta_max_optical_density'] / math.log(10):.2f} in base-10 OD); random draws change pixels by {h['mean_abs_pixel_change_random']:.0f}/255 "
                   f"on average, and a shift of β = +σ on all three stains darkens mean RGB from {h['mean_rgb_clean']:.0f} to {h['mean_rgb_beta_plus_sigma']:.0f}. "
                   f"Tellez et al. 2018 (App. B, Eqs. 5–7) perturb unscaled optical density, where the same σ shifts a stain by at most {h['sigma']}, "
                   f"so the additive shift here is ln(10⁶) = {math.log(1e6):.1f}× theirs if their logarithm is natural "
                   f"({math.log(1e6) / math.log(10):.0f}× if it is base 10; the paper does not state the base). That is stronger than "
                   "the name \"HED-light\" (Tellez et al. 2019) suggests. H4 is matched to LoRA as pre-registered, "
                   "but its frozen head sees only recoloured patches and is scored on clean ones, which may widen the LoRA − H4 gap.")
    if s := _j("lora_sweep.json"):
        rungs = {}  # budget -> checkpoint BAs of the configs run at that budget
        for k, v in s["runs"].items():
            rungs.setdefault(float(k.rsplit("=", 1)[1]), []).append(v["ckpt_ba"])
        first, top = rungs[min(rungs)], sorted(rungs[max(rungs)], reverse=True)
        ties = max(Counter(round(v, 8) for v in first).values())
        out.append(f"LoRA sweep: the EMA (decay 0.999, no warm-up) still held most of the starting weights at the short rungs; "
                   f"{ties} of {len(first)} first-rung configs scored identically, and the final pick won by {100 * (top[0] - top[1]):.3f} pt "
                   "(about one of the 10k checkpoint patches), so the lr/rank choice is close to arbitrary.")
    out.append("Also fixed: the LoRA adapter initialisation is now seeded, the LoRA head runs in fp32 (logits were bf16; rounding keeps each "
               "logit's sign, so BA at the 0.5 threshold is unaffected, but NLL and ECE are coarsened), predictions are order-safe for unsorted "
               "indices, and test images, labels and meta are guarded by the seal.")
    return out


def ladder_findings() -> list[str]:
    """Headline findings of releases 2+, one sentence each, every number from results/. Shared by the
    paper's abstract and conclusion and the README highlights."""
    rows, out = ladder_rows(), []
    if not rows:
        return out
    steps = [json.loads(p.read_text()) for p in sorted((PATHS.results / "steps").glob("*.json"), key=lambda p: p.stat().st_mtime)]
    adopted = [s["step"] for s in steps if s["adopted"]]
    out.append(f"Of {len(steps)} decided ladder steps, {len(adopted)} were adopted ({', '.join(f'`{s}`' for s in adopted) or 'none'}).")
    frozen = frozen_changes(rows)
    if frozen:
        top = max(frozen, key=lambda r: r["cmp"]["valid"]["delta_ba"])
        sig = any(r["cmp"]["valid"]["ci_ba"][0] > 0 for r in frozen)
        out.append(f"{'At least one' if sig else 'No'} frozen-feature classifier has a validation gain whose 95% CI excludes zero "
                   f"(largest: {_pt(top['cmp'], 'valid')}, `{top['arm']}`).")
    s0, s5, s5c = _arm("S0_hibou_l_cls_linear"), _arm("S5_lora"), _j("comparisons/S5_lora_vs_baseline.json")
    if s5 and s5c:
        out.append(f"LoRA fine-tuning raises validation BA from {s0['valid']['seed_avg']['ba']:.4f} to {s5['valid']['seed_avg']['ba']:.4f} "
                   f"(paired Δ {_pt(s5c, 'valid')}).")
    if h4c := _j("comparisons/S5_lora_vs_H4_aug_control.json"):
        out.append(f"LoRA also beats a frozen head trained on the same patches with the same augmentation recipe (Δ valid {_pt(h4c, 'valid')}).")
    models = [_arm(n) for n in CONTROL_MODELS]
    if all(models):
        out.append(f"A ViT-L/14-reg4 of Hibou-L's size reaches {models[0]['oof']['seed_avg']['ba']:.3f} OOF BA with natural-image (DINOv2) weights "
                   f"and {models[1]['oof']['seed_avg']['ba']:.3f} with random weights, against {s0['oof']['seed_avg']['ba']:.3f} for Hibou-L.")
    return out


def _later_learnings() -> list[str]:
    """S3, S3b and S5 learnings, every number read from the arm, comparison and sweep files."""
    def cmp(arm):
        p = PATHS.results / "comparisons" / f"{arm}_vs_baseline.json"
        return json.loads(p.read_text()) if p.exists() else None

    d, lines = _pt, []
    if (c := cmp("S3_d4_tta")) and (s3 := _j("steps/S3_d4_tta.json")):
        same = s3["comparisons"]["S3_d4_tta"]  # TTA vs identity view, scored by the very same heads
        lines.append(f"- **S3 D4 TTA does not help.** Same heads with and without 8-view averaging: Δ OOF (train-64k) "
                     f"{d(c, 'oof')}, p {c['oof']['p_signflip']:.2g}; Δ valid {d(same, 'valid')}, a slight loss. "
                     "This matches the pre-registered prediction (≤ 0.3 pt) and Hibou-L's rotation/flip pretraining augmentation "
                     "([Hibou §3.1.1](https://arxiv.org/abs/2406.05074)); Hibou-L was also the most rotation-invariant FM by cosine "
                     "distance in [arXiv:2412.11938](https://arxiv.org/abs/2412.11938).")
    if so := seed_offset():
        lines.append(f"- **Seed-count confounder in Δ valid vs the original.** The original's validation BA is a {so['n_seeds']}-seed average, "
                     f"and its per-seed SD is {100 * so['valid_seed_sd']:.2f} pt on validation (vs. {100 * so['oof_seed_sd']:.2f} pt "
                     f"OOF). The same recipe with seed 0 only (`S3_no_tta_train64k`) scores {d(so['cmp'], 'valid')} on "
                     f"validation. One-seed head arms (S1 f, S3, S3b, the S2 MLP, the H4 control) are compared with a "
                     f"{so['n_seeds']}-seed average, so their Δ valid vs the original includes a seed term of this size; logistic regression is "
                     "deterministic. No adoption decision changes: S1 f failed the OOF test, S3 and S5b were decided against same-seed "
                     "references, S3b passed the gate despite the offset, and S5 was gated against the one-seed S3b.")
    if (c := cmp("S3b_oof_label_cleaning")) and (a := _arm("S3b_oof_label_cleaning")):
        fr = list(a["removed_fraction_per_fold"].values())
        lines.append(f"- **S3b label cleaning removed {100 * min(fr):.1f}–{100 * max(fr):.1f}% of training patches per fold** "
                     f"({100 * a['removed_fraction_valid_refit']:.1f}% in the full refit). That is {min(fr) / SELFCLEAN_RATE:.0f}–"
                     f"{max(fr) / SELFCLEAN_RATE:.0f} times SelfClean's PCam label-error estimate ({SELFCLEAN_PCAM_LABEL_ERRORS} of "
                     f"{PCAM_SIZE:,} images, {100 * SELFCLEAN_RATE:.1f}%; [arXiv:2305.17048](https://arxiv.org/abs/2305.17048), v3 App. L.1 Table 16); "
                     "if that estimate holds, most removed patches are hard but correctly labelled. "
                     f"Δ OOF {d(c, 'oof')} exceeds the pre-registered |Δ| ≤ 0.2 pt (prediction falsified). Δ valid "
                     f"{d(c, 'valid')} is indistinguishable from zero; the gate (point estimate ≥ 0, AUROC not lower) passed narrowly.")
    if (c := cmp("S5_lora")) and (a := _arm("S5_lora")):
        run = next(iter(a["lora"]["runs"].values()))
        lines.append(f"- **S5 LoRA is the first change that clearly improves validation:** Δ valid {d(c, 'valid')}, "
                     f"p {c['valid']['p_signflip']:.2g}; Δ fold-0 {d(c, 'oof')} vs the original. Sweep winner lr "
                     f"{a['lora']['lr']}, rank {a['lora']['rank']}; {run['img_per_s']:.0f} img/s, so all 24 blocks were "
                     f"kept (pre-registered fallback threshold 20 img/s). Caveat: the EMA checkpoint (best of {len(run['history'])}) "
                     "was chosen on a 10k subsample of fold 0, and the fold-0 comparison includes those patches; the "
                     "validation comparison has no such overlap.")
    if s := _j("steps/S5b_weight_space.json"):
        per = "; ".join(f"α {n.rsplit('_', 1)[1]}: {d(c, 'valid')}" for n, c in s["comparisons"].items())
        lines.append(f"- **S5b WiSE scaling does not help:** pulling the LoRA weights back toward the LP-FT start lowers "
                     f"validation BA, more so the further it goes (Δ valid vs LoRA, {per}). On the fold-0 selection set the "
                     f"best α ({s['winner'].rsplit('_', 1)[1]}) changes BA by {d(s['comparisons'][s['winner']], 'oof')}. WiSE-FT reported its largest "
                     "gains under distribution shift and smaller ones in distribution (+1.6 pp on ImageNet; [arXiv:2109.01903](https://arxiv.org/abs/2109.01903)); "
                     "here even the in-distribution effect is negative, and the shift case (WILDS) is still sealed.")
    if (c := cmp("H4_aug_control")) and (h := _j("comparisons/S5_lora_vs_H4_aug_control.json")):
        lines.append(f"- **H4 control: a frozen Hibou-L head trained on LoRA's training patches under the same D4 + HED "
                     f"augmentation recipe (one seeded random view per patch, not LoRA's draws).** It differs from the original by {d(c, 'oof')} on fold 0 and {d(c, 'valid')} on valid. "
                     f"LoRA beats it by {d(h, 'oof')} on fold 0 (p {h['oof']['p_signflip']:.2g}) and {d(h, 'valid')} on valid "
                     f"(p {h['valid']['p_signflip']:.2g}). This is descriptive: the pre-registered H4 test uses the sealed test split.")
    return ["", "## S3–S5 learnings and the H4 control"] + lines if lines else []


def _throughput_learning() -> list[str]:
    """LoRA throughput and epoch time, from the S5 run record and the training-set size in lora_mask_audit.json."""
    a, m = _arm("S5_lora"), _j("lora_mask_audit.json")
    if not (a and m):
        return []
    ips = next(iter(a["lora"]["runs"].values()))["img_per_s"]
    n = m["lora_train_candidates"] - m["dropped_by_used_mask"]  # folds 1-4 minus the cleaning mask the run used
    return [f"- **LoRA throughput.** All 24 blocks with rank {a['lora']['rank']}, gradient checkpointing and micro-batch 64 ran at "
            f"{ips:.1f} img/s, below the planned 40–60 but above the pre-registered 20 img/s fallback threshold, so one epoch of the "
            f"{n:,} cleaned fold 1–4 patches took {n / ips / 3600:.1f} h."]


def render_ladder() -> str | None:
    rows = ladder_rows()
    if not rows:
        return None
    steps = [json.loads(p.read_text()) for p in sorted((PATHS.results / "steps").glob("*.json"), key=lambda p: p.stat().st_mtime)] \
        if (PATHS.results / "steps").exists() else []
    base = _arm("S0_hibou_l_cls_linear")
    lines = [
        "# Experiment 2 — Hibou-L improvement ladder (S1-S5b)",
        "",
        "*Generated by `uv run python main.py report` from `results/`; updated after every trained classifier.*",
        "",
        "## What is trained",
        "- **S1–S3b:** Hibou-L stays frozen. Each candidate trains a new classifier on features read from the frozen network: 5 slide-grouped folds plus a full-train refit. S1 b–e used 5 seeds; from S1 f on, 1 seed is used (author's decision; seed sensitivity postponed).",
        "- **S5:** LoRA adapters inside Hibou-L's attention layers are trained as well.",
        "- **Comparison:** every classifier is compared, paired on the same patches, with the original Hibou-L probe:",
        f"  - CLS token + linear head, OOF BA {_ba(base['oof']['seed_avg'])};",
        "  - CIs from the stratified slide-cluster bootstrap (BCa); p from the per-slide sign-flip test.",
        "- **Interpretation:** these per-candidate p-values are descriptive. The pre-registered adoption decision applies Holm across a step's candidates plus the validation no-harm gate.",
        "",
        "## Classifiers trained so far",
        ladder_table_md(rows),
        "",
        "## Step decisions (pre-registered rule)",
    ]
    if steps:
        for s in steps:
            lines.append(f"- **{s['step']}**: best candidate `{s['winner']}`. OOF test passed: {s.get('oof_test_passed')}; "
                         f"valid gate passed: {s.get('valid_gate_passed')} → **{'adopted' if s['adopted'] else 'rejected'}**. Incumbent after: `{s['new_incumbent']}`.")
    else:
        lines.append("- No step decided yet; candidates of the current step are still being trained.")
    lines += _s2_learnings(steps) + _later_learnings()
    if rf := review_findings():
        lines += ["", "## Code-review findings on S5 and H4 (fixed in code; these results predate the fixes)"] + [f"- {x}" for x in rf]
    lines += ["", "## Notes",
              "- **Predictions written before results** (pre-registration): CLS+mean ≈ CLS for Hibou-L; multi-layer features gain far less than the "
              "+5 pp averaged over 9 natural-image ViTs in arXiv:2601.09322; D4 TTA ≤ 0.3 pt; label cleaning ≤ 0.2 pt.",
              "- **Negative results** are kept and reported like positive ones.", "",
              "## Engineering learnings",
              "*Timings marked \"run log\" are approximate observations from the (uncommitted) logs.*",
              "- **Label-cleaning mask after LoRA was adopted.** S5b first crashed with an `IndexError`: once `S5_lora` became the "
              "Hibou-L incumbent, the cleaning mask was looked up through its predictions, which cover fold 0 only. S3b now records the "
              "arm whose full-train OOF predictions define the mask (`clean_source`). The restored mask reproduces S5's training set "
              "exactly (same patch count and steps per epoch), so S5 itself was unaffected; the H4 control would have hit the same bug.",
              "- **Stale code in the release watcher.** The watcher called `release()` in-process, so it kept using the report code "
              "imported when it started and overwrote later report edits (the S2 learnings, the seed-count note). Each release now runs "
              "in a fresh `main.py release` process.",
              *_throughput_learning(),
              "- **Training images in RAM.** Random HDF5 reads from disk (about 1.4 s per 64-patch batch, run log) starved the GPU; loading train "
              "into memory once (about 100 s, run log) fixed it.", ""]
    return "\n".join(lines)


def build_experiment_reports() -> list:
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    written = []
    for fname, fn in [("01_stage_a_reproduction_controls.md", render_stage_a), ("02_ladder_hibou_l.md", render_ladder)]:
        text = fn()
        if text:
            (EXP_DIR / fname).write_text(text, encoding="utf-8")
            written.append(fname)
    (PROJECT_ROOT / "reports" / "experiments_summary.md").write_text(render_summary(), encoding="utf-8")
    return written
