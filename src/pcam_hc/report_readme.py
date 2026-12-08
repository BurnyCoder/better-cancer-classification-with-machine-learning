"""README-only generated blocks: role scoreboard, run matrix and glossary (every result number read from results/).

Global context: the author's README format asks for a side-by-side table of the new method, baselines,
controls and ablations with plain better/worse verdicts, a run matrix of completed and planned runs
(also written to reports/planned-runs.md), and layman + expert explanations of every jargon term.
`report.build()` injects these between <!-- SCOREBOARD -->, <!-- RUNS --> and <!-- GLOSSARY --> markers.
Only aggregate metrics are read, so the output is licence-clean for every backbone.
"""

import json
from pathlib import Path

from pcam_hc.config import PATHS, PROJECT_ROOT
from pcam_hc.report_experiments import _pt

REF = "S0_hibou_l_cls_linear"  # the original Hibou-L probe every paired comparison is made against
B_STAR = ("hibou_b", "prov_gigapath", "h_optimus_0", "virchow2", "virchow", "midnight", "openmidnight", "phikon", "phikon_v2")


def _j(name: str) -> dict | None:
    path = PATHS.results / name
    return json.loads(path.read_text()) if path.exists() else None


def verdict(delta_ci=None, ci=None, ref_ci=None) -> str:
    """Plain verdict against the original probe.

    Paired (a per-slide comparison file exists): the 95% CI of ΔBA decides. Unpaired: a claim is made
    only when the two 95% CIs do not overlap, a conservative rule (disjoint 95% CIs imply p < 0.05;
    Schenker & Gentleman 2001, https://doi.org/10.1198/000313001317097960)."""
    if delta_ci is not None:
        lo, hi = delta_ci
        return "✅ better" if lo > 0 else "❌ worse" if hi < 0 else "➖ no clear difference"
    if ci is not None and ref_ci is not None:
        if ci[1] < ref_ci[0]:
            return "❌ worse (CIs disjoint)"
        if ci[0] > ref_ci[1]:
            return "✅ better (CIs disjoint)"
    return "not paired; CIs overlap"


# Scoreboard rows: (role, arm, plain description). Pending rows have arm None.
SCOREBOARD = [
    ("**New method**", "S5_lora", "Hibou-L fine-tuned with LoRA (best so far)"),
    ("**New method**", "S3b_oof_label_cleaning", "Adopted frozen step: the original probe retrained without suspected label errors"),
    ("Baseline", REF, "The original Hibou-L probe (reference for every Δ)"),
    ("Baseline", "S0_eva_exact_hibou_l", "eva-exact reproduction (early stopping on validation, so its validation score is optimistic)"),
    ("Baseline", "published:Hibou-L", "Published eva leaderboard, Hibou-L (context only)"),
    ("Baseline", "published:best", "Published eva leaderboard, best validation score (context only)"),
    ("Baseline", None, "Best other foundation model trained here (B\\*) and end-to-end ConvNeXt-T"),
    ("Control", "control_majority", "Always predicts the majority class"),
    ("Control", "control_shuffled_labels", "Hibou-L probe trained on shuffled labels"),
    ("Control", "control_color_histogram", "Colour histogram only"),
    ("Control", "S0_scan_random_vitl_reg4", "Hibou-L's architecture with random weights"),
    ("Control", "S0_scan_dinov2_reg_l", "Same-size network pretrained on everyday photos (DINOv2-L)"),
    ("Ablation", "H4_aug_control", "LoRA's training patches and augmentation, but no fine-tuning (frozen head)"),
    ("Ablation", "S5b_wise_0.75", "LoRA update scaled down to 75% (WiSE)"),
    ("Ablation", "S5b_wise_0.5", "LoRA update scaled down to 50% (WiSE)"),
    ("Ablation", "S5b_wise_0.25", "LoRA update scaled down to 25% (WiSE)"),
    ("Ablation", None, "Pre-registered S6 ablations: remove one adopted component at a time"),
]


SUBSET = {"fold0": "fold 0", "fold0_minus_ckpt": "fold 0 minus checkpoint subset", "train64k": "train-64k"}


def _ci(b: dict) -> str:
    return f"{b['ba']:.4f} [{b['ci_ba'][0]:.4f}, {b['ci_ba'][1]:.4f}]"


def _published_row(key: str, pub: dict | None) -> tuple[str, str] | None:
    """(model name, validation BA) from the pinned eva leaderboard snapshot in results/published_baselines.json."""
    if not pub:
        return None
    rows = pub["eva_leaderboard"]["rows"]
    r = next(r for r in rows if r["model"] == "Hibou-L") if key == "Hibou-L" else max(rows, key=lambda r: r["val_ba"])
    return r["model"], f"{r['val_ba']:.3f} (no CI published)"


def scoreboard_md() -> str | None:
    """Side-by-side table: method vs. baselines vs. controls vs. ablations, with verdicts against the original probe."""
    ref = _j(f"arms/{REF}.json")
    if ref is None:
        return None
    ref_ci, pub = ref["valid"]["seed_avg"]["ci_ba"], _j("published_baselines.json")
    rows = ["| Role | Model | What it is | Valid BA [95% CI] | Valid AUROC | Train-CV (OOF) BA | Δ valid BA vs. original [95% CI] | Verdict vs. original |",
            "|---|---|---|---|---|---|---|---|"]
    for role, arm, plain in SCOREBOARD:
        if arm is None:
            rows.append(f"| {role} | — | {plain} | pending | — | — | — | ⏳ not run yet |")
        elif arm.startswith("published:"):
            if p := _published_row(arm.split(":")[1], pub):
                rows.append(f"| {role} | {p[0]} (eva) | {plain} | {p[1]} | — | — | — | not paired; different protocol |")
        elif r := _j(f"arms/{arm}.json"):
            v, c = r["valid"]["seed_avg"], _j(f"comparisons/{arm}_vs_baseline.json")
            sub = r.get("oof_subset", "all train")
            oof = f"{r['oof']['seed_avg']['ba']:.4f}" + ("" if sub == "all train" else f" ({SUBSET.get(sub, sub)})") if "oof" in r else "—"
            if arm == REF:
                delta, verdict_text = "0 (reference)", "reference"
            elif c:
                delta, verdict_text = _pt(c, "valid"), verdict(delta_ci=c["valid"]["ci_ba"])
            else:
                delta, verdict_text = "not paired", verdict(ci=v["ci_ba"], ref_ci=ref_ci)
            rows.append(f"| {role} | `{arm}` | {plain} | {_ci(v)} | {v['auroc']:.4f} | {oof} | {delta} | {verdict_text} |")
    rows += ["", ("*Verdicts:* paired rows use the 95% slide-bootstrap CI of the per-slide paired difference (✅ above zero, ❌ below zero, ➖ spans zero). "
                  "Unpaired rows get a verdict only when the two 95% CIs do not overlap. Published rows come from a different protocol and are context only. "
                  "OOF subsets other than all train are named in brackets; patch subsets differ, so OOF values are not comparable across those rows.")]
    return "\n".join(rows + ablations_md())


# Paired ablations, each against its own matched reference with one seed on both sides, so none carries the
# seed-count offset of Δ vs. the 5-seed original: (change tested, matched reference, result file, key of the step's
# candidate or None for a comparison file, arm whose OOF subset the comparison uses).
ABLATIONS = [
    ("Adapting the backbone: LoRA minus H4", "`H4_aug_control`: same patches and augmentation, frozen backbone",
     "comparisons/S5_lora_vs_H4_aug_control.json", None, "S5_lora"),
    *[(f"Scaling the LoRA update to {int(100 * float(a))}% (WiSE α = {a})", "`S5_lora` (α = 1)", "steps/S5b_weight_space.json",
       f"S5b_wise_{a}", f"S5b_wise_{a}") for a in ("0.75", "0.5", "0.25")],
    ("Averaging over the 8 rotations/flips (D4 TTA)", "the same heads without TTA (`S3_no_tta_train64k`)",
     "steps/S3_d4_tta.json", "S3_d4_tta", "S3_d4_tta"),
]


def ablation_row(change: str, ref: str, cmp: dict, subset: str) -> str:
    """One paired-ablation row; the verdict uses the validation CI (the OOF subsets differ between rows)."""
    return f"| {change} | {ref} | {_pt(cmp, 'oof')} ({subset}) | {_pt(cmp, 'valid')} | {verdict(delta_ci=cmp['valid']['ci_ba'])} |"


def ablations_md() -> list[str]:
    """Paired-ablation table lines appended under the scoreboard (empty before any ablation exists)."""
    rows = []
    for change, ref, path, key, arm in ABLATIONS:
        if (c := _j(path)) and (a := _j(f"arms/{arm}.json")):
            rows.append(ablation_row(change, ref, c["comparisons"][key] if key else c, SUBSET.get(a["oof_subset"], a["oof_subset"])))
    if not rows:
        return []
    note = ("**Paired ablations.** Each change is compared with its own matched reference on the same patches (Δ = change minus reference, "
            "95% paired slide-bootstrap CI). Both sides are one-seed runs (the WiSE and TTA rows reuse the very same trained weights), so these Δs "
            "do not include the seed-count offset that affects one-seed rows compared with the 5-seed original above. "
            "H4 is descriptive here: the pre-registered H4 test uses the sealed test split.")
    return ["", note, "",
            "| Change tested | Matched reference | Δ train-CV (OOF) BA [95% CI] (patches) | Δ valid BA [95% CI] | Verdict on validation |",
            "|---|---|---|---|---|", *rows]


# Run matrix: (stage, what is trained or run, backbone, data: train -> evaluation, how it differs from the run above,
# result files whose existence marks the run done). Specs follow the pre-registration, section 6.
RUN_MATRIX = [
    ("S0 eva-exact probe (H2 gate)", "linear head on the frozen CLS token, eva protocol: early stopping on validation",
     "Hibou-L (frozen)", "full train → valid, compared with the published eva value", "first run: reproduces the published number",
     ("arms/S0_eva_exact_hibou_l.json", "h2_gate.json")),
    ("S0 CV probe (reference)", "same linear head with a fixed step count", "Hibou-L (frozen)",
     "5 slide-grouped folds → OOF; full-train refit → valid", "fixed steps and cross-validation instead of early stopping on validation",
     (f"arms/{REF}.json",)),
    ("Cheap controls", "majority class; linear head on shuffled labels; logistic regression on colour histograms", "none / Hibou-L",
     "as the reference", "removes the signal (labels or image content)",
     ("arms/control_majority.json", "arms/control_shuffled_labels.json", "arms/control_color_histogram.json")),
    ("Control backbones", "linear head on the frozen CLS token", "DINOv2-L (natural images); ViT-L with random weights",
     "as the reference", "swaps Hibou-L's pathology weights for natural-image or random weights",
     ("arms/S0_scan_dinov2_reg_l.json", "arms/S0_scan_random_vitl_reg4.json")),
    ("S1 representation", "linear head on other features: CLS+mean, last-4 CLS, layers 6/12/18/24, centre tokens, centre view",
     "Hibou-L (frozen)", "as the reference", "changes the input features of the head",
     tuple(f"arms/S1_{n}.json" for n in ("b_cls24_mean24", "c_dinov2_last4", "d_spread_6_12_18_24", "e_best_plus_centre_tokens", "f_best_plus_centre_view"))),
    ("S2 head", "L2 logistic regression (C by inner grouped CV); one-hidden-layer MLP", "Hibou-L (frozen)", "as the reference",
     "changes the classifier", ("arms/S2_logreg.json", "arms/S2_mlp.json")),
    ("S3 D4 TTA", "linear head; prediction averaged over 8 rotations/flips, plus its no-TTA twin", "Hibou-L (frozen)",
     "train-64k subset → OOF; valid", "averages predictions at test time", ("arms/S3_d4_tta.json", "arms/S3_no_tta_train64k.json")),
    ("S3b label cleaning", "linear head refit without patches whose nested OOF prediction is > 0.9 from the label", "Hibou-L (frozen)",
     "train minus flagged patches → OOF on original labels; valid", "changes the training labels", ("arms/S3b_oof_label_cleaning.json",)),
    ("S4 fusion", "greedy ensemble, embedding concatenation and stacking over Hibou-L and other foundation models",
     "Hibou-L + B\\* candidates", "as the reference", "combines several backbones", ("steps/S4_fusion.json",)),
    ("S5 LoRA sweep", "LoRA, lr × rank grid by successive halving", "Hibou-L + LoRA", "train-64k → held-out fold 0",
     "adapts the backbone itself", ("lora_sweep.json",)),
    ("S5 LoRA final", "LoRA in q/k/v/o of all 24 blocks + head; LP-FT, D4 + HED stain jitter, drop-path, EMA", "Hibou-L + LoRA",
     "folds 1–4 (cleaned) → fold-0 OOF; valid", "the sweep winner trained on all non-held-out folds", ("arms/S5_lora.json",)),
    ("S5b weight space", "no training: LoRA update scaled by α (WiSE); soups need the 3 pre-registered seeds", "Hibou-L + LoRA",
     "fold 0 minus the checkpoint subset; valid", "shrinks the learned update", tuple(f"arms/S5b_wise_{a}.json" for a in ("0.25", "0.5", "0.75"))),
    ("H4 augmentation-matched control", "linear head on LoRA's training patches with LoRA's augmentation recipe", "Hibou-L (frozen)",
     "folds 1–4 (cleaned) → fold-0 OOF; valid", "same data and augmentation as S5, no backbone adaptation", ("arms/H4_aug_control.json",)),
    ("B\\* scan", "linear head on the frozen CLS token of each other foundation model in the pool", "9 other foundation models",
     "as the reference", "swaps the backbone", tuple(f"arms/S0_scan_{b}.json" for b in B_STAR)),
    ("ConvNeXt-T baseline", "end-to-end ImageNet ConvNeXt-T, all weights trained, D4 + HED", "ConvNeXt-T", "as S5 LoRA",
     "a conventional CNN trained from ImageNet weights", ("arms/baseline_convnext_t.json",)),
    ("S6 final combination", "logit averaging vs. stacking of all adopted components (inner CV on fold 0)", "adopted components",
     "fold 0 → valid", "combines the adopted steps", ("steps/S6_final.json",)),
    ("S6 ablations", "S6 with one adopted component removed at a time", "adopted components", "as S6", "removes one component",
     ()),
    ("Seed / hyperparameter sensitivity", "re-runs of single-seed arms with more seeds; LoRA sweep table", "as each arm", "as each arm",
     "measures run-to-run spread", ()),
    ("Sealed final scoring", "every frozen arm scored once on test (with and without slide test_049) and on the WILDS hospital pool",
     "all arms", "frozen models → test, WILDS", "first and only use of the sealed data", ("final/summary.json",)),
]


def run_status(files: tuple, exists) -> str:
    """Status from which result files exist (`exists(path) -> bool`); an empty spec is still planned."""
    done = sum(bool(exists(f)) for f in files)
    if files and done == len(files):
        return "✅ done"
    return f"◐ {done} of {len(files)} done" if done else "⏳ planned"


def _seeds(files: tuple) -> str:
    """Training seeds actually run, read from the arms' records ("—" before any arm exists)."""
    n = sorted({a["valid"]["n_seeds"] for f in files if f.startswith("arms/") and (a := _j(f))})
    return "—" if not n else str(n[0]) if len(n) == 1 else f"{n[0]}–{n[-1]}"


def run_matrix_md() -> str:
    """Markdown run matrix (README block and reports/planned-runs.md)."""
    exists = lambda f: (PATHS.results / f).exists()
    rows = ["| Stage | What is trained or run | Backbone | Data: train → evaluation | Differs from the run above by | Seeds run | Status |",
            "|---|---|---|---|---|---|---|"]
    rows += [f"| {s} | {what} | {bb} | {data} | {diff} | {_seeds(files)} | {run_status(files, exists)} |"
             for s, what, bb, data, diff, files in RUN_MATRIX]
    return "\n".join(rows + ["", ("*Seeds run* is read from the arms' result files. The pre-registration planned 5 seeds for the heads and 3 for the "
                                  "final LoRA run; the switch to one seed from Stage B on (author's decision) is logged in its deviations log.")])


def write_planned_runs(path: Path = PROJECT_ROOT / "reports" / "planned-runs.md") -> None:
    path.write_text("# Run matrix: completed and planned runs\n\n*Generated by `uv run python main.py report`; status is read from "
                    "which files exist in `results/`. Specifications follow the [pre-registration](preregistration.md), section 6.*\n\n"
                    + run_matrix_md() + "\n", encoding="utf-8")


def glossary_md(entries) -> str:
    """Three-column table: term, plain-language explanation, expert definition with its source."""
    rows = ["| Term | In plain words | For experts (source) |", "|---|---|---|"]
    return "\n".join(rows + [f"| **{t}** | {plain} | {expert} |" for t, plain, expert in entries])
