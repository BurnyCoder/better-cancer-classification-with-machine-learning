"""Explainer graphics for the README: model architecture, X/Twitter summary, conference poster, ladder animation.

Global context: the author's README format asks for an ML-paper-style architecture diagram, the whole study
as one image for an X/Twitter post and as a NeurIPS-style poster, and a video where possible. Every number
drawn here is read from results/ through the same helpers as the README tables; architecture facts come
from Hibou-L's config (https://huggingface.co/histai/hibou-L/blob/main/config.json) and from this repo's
code (backbones.Encoder, finetune.LORA_TARGETS, data.preprocess). The poster reuses the figures that
`report.build()` has already written, so it is regenerated after them.
"""

import datetime
import json
import textwrap

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle

from pcam_hc.config import PATHS
from pcam_hc.report import FIG_DIR, GROUP_COLOR, INK, INK2, SURFACE, _style

FROZEN, TRAIN, DATA, GOOD, BAD = "#dce8f7", "#fde3d3", "#efeeea", "#1f8a4c", "#c0392b"
BLUE, ORANGE = GROUP_COLOR["Hibou-L"], GROUP_COLOR["other foundation model"]
AUTHOR, LAB = 'Libor "Burny" Burian', "Hypercurious Lab"
REPO = "github.com/BurnyCoder/better-cancer-classification-with-machine-learning"
TITLE = "Hill-climbing Hibou-L on PatchCamelyon"
# Ladder steps in the order they were run (animation order); H4 is the control run after S5.
STEP_ORDER = ["S1 representation", "S2 head", "S3 D4 TTA", "S3b label cleaning", "S5 LoRA", "S5b weight space",
              "H4 control (frozen, LoRA's augmentation)"]


def _j(name: str) -> dict | None:
    path = PATHS.results / name
    return json.loads(path.read_text()) if path.exists() else None


def _box(ax, x, y, w, h, text, face, edge=INK2, size=8.5, weight="normal"):
    """Rounded box with centred text (axes coordinates 0..1)."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012", facecolor=face,
                                edgecolor=edge, linewidth=1.1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK, weight=weight, linespacing=1.25)


def _arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops={"arrowstyle": "-|>", "color": INK2, "lw": 1.1})


def architecture_figure() -> None:
    """Paper-style diagram of Hibou-L as used here: input, tokenisation, 24 blocks with LoRA, pooling, heads."""
    fig, ax = plt.subplots(figsize=(14, 6.2), facecolor=SURFACE)
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    top, h = 0.55, 0.3
    _box(ax, 0.005, top, 0.095, h, "PCam patch\n96×96 px, H&E\n\nlabel = tumour\nin centre\n32×32 px", DATA)
    _box(ax, 0.12, top, 0.09, h, "Resize to\n224×224,\nnormalise with\nHibou's RGB\nmean / std\n(eva)", DATA)
    _box(ax, 0.23, top, 0.11, h, "Patch embedding\n16×16 grid of\n14×14 px pieces\n\n[CLS] + 4 registers\n+ 256 patch tokens", FROZEN)
    # transformer block stack
    ax.add_patch(FancyBboxPatch((0.36, 0.43), 0.29, 0.54, boxstyle="round,pad=0.004,rounding_size=0.015", facecolor="#f4f8fd",
                                edgecolor=BLUE, linewidth=1.6))
    ax.text(0.505, 0.925, "Transformer block × 24\n(ViT-L/14: width 1024, 16 heads)", ha="center", va="center", fontsize=9, color=INK,
            weight="bold", linespacing=1.2)
    _box(ax, 0.37, 0.76, 0.12, 0.12, "LayerNorm →\nmulti-head\nself-attention", FROZEN)
    _box(ax, 0.51, 0.76, 0.13, 0.12, "LoRA adapters on the\nq, k, v, o projections:\nW + (α/r)·BA  (S5 only)", TRAIN, edge=ORANGE, size=8)
    ax.text(0.5, 0.82, "+", ha="center", va="center", fontsize=12, color=INK)
    _box(ax, 0.37, 0.60, 0.27, 0.11, "LayerScale + residual  →  LayerNorm  →\nSwiGLU MLP  →  LayerScale + residual", FROZEN)
    _box(ax, 0.37, 0.46, 0.27, 0.10, "after block 24: final LayerNorm\n(intermediate blocks reuse it for S1 features)", FROZEN, size=8)
    _box(ax, 0.67, top, 0.12, h, "Token pooling\n\nCLS token\nmean of patch tokens\n(registers excluded)\ncentre 6×6 tokens\n(S1 candidates)", FROZEN)
    _box(ax, 0.81, top, 0.085, h, "Head\n\nlinear (eva)\nlogistic reg.\nMLP\n(S2 candidates)", TRAIN, edge=ORANGE)
    _box(ax, 0.905, top, 0.09, h, "σ(logit)\n= p(tumour)\n\nloss: binary\ncross-entropy\nvs. label", DATA)
    for x0, x1 in ((0.10, 0.12), (0.21, 0.23), (0.34, 0.36), (0.65, 0.67), (0.79, 0.81), (0.895, 0.905)):
        _arrow(ax, x0, top + h / 2, x1, top + h / 2)
    # training paths
    ax.text(0.005, 0.355, "Two ways of training it", fontsize=10, color=INK, weight="bold")
    _box(ax, 0.005, 0.08, 0.475, 0.24,
         "(a) Frozen backbone (S0–S3b, H4, controls)\n\nHibou-L weights never change. One bf16 forward pass per patch is cached\n"
         "on disk as fp16 features (several blocks, CLS / mean / centre tokens).\nHeads are trained on the cache: 5 slide-grouped folds for selection,\n"
         "a full-train refit for validation. H4 caches one augmented view per patch.", FROZEN, size=8.5)
    _box(ax, 0.52, 0.08, 0.475, 0.24,
         "(b) LoRA fine-tuning (S5, S5b)\n\nLP-FT: the head starts from the frozen linear probe; then LoRA adapters\n"
         "and head train on images (folds 1–4) with D4 rotations/flips + HED stain\njitter, drop-path, an EMA of the weights and bf16.\n"
         "S5b rescales the learned update without training (WiSE).", TRAIN, edge=ORANGE, size=8.5)
    ax.legend(handles=[Patch(facecolor=f, edgecolor=e, label=lab) for f, e, lab in
                       ((FROZEN, INK2, "frozen (pretrained Hibou-L)"), (TRAIN, ORANGE, "trained in this study"), (DATA, INK2, "data / output"))],
              loc="lower center", bbox_to_anchor=(0.5, -0.04), ncol=3, frameon=False, fontsize=9)
    ax.set_title("Hibou-L architecture and what each stage trains", color=INK, fontsize=12, loc="left")
    fig.savefig(FIG_DIR / "architecture.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def _key_numbers() -> dict | None:
    """Numbers shared by the X/Twitter image and the poster, all from results/."""
    from pcam_hc.report_experiments import duplicate_slide, frozen_changes, ladder_rows

    s0, s5, c = _j("arms/S0_hibou_l_cls_linear.json"), _j("arms/S5_lora.json"), _j("comparisons/S5_lora_vs_baseline.json")
    dv, h4 = _j("data_verification.json"), _j("comparisons/S5_lora_vs_H4_aug_control.json")
    if not (s0 and s5 and c and dv):
        return None
    pt = lambda d: f"{100 * d['delta_ba']:+.2f} pt [{100 * d['ci_ba'][0]:+.2f}, {100 * d['ci_ba'][1]:+.2f}]"
    frozen = frozen_changes(ladder_rows())
    return {"s0": s0["valid"]["seed_avg"]["ba"], "s5": s5["valid"]["seed_avg"]["ba"], "gain": pt(c["valid"]),
            "p": c["valid"]["p_signflip"], "slides": dv["valid_slides"], "h4": pt(h4["valid"]) if h4 else None,
            "dup": duplicate_slide(dv), "n_frozen": len(frozen),
            "frozen_sig": any(r["cmp"]["valid"]["ci_ba"][0] > 0 for r in frozen), "dv": dv}


# Models in the summary dot plot: (arm, label, colour).
SUMMARY_ARMS = [("control_color_histogram", "colour histogram (control)", GROUP_COLOR["control"]),
                ("S0_scan_random_vitl_reg4", "random-weight ViT-L (control)", GROUP_COLOR["control"]),
                ("S0_scan_dinov2_reg_l", "DINOv2-L, natural images (control)", GROUP_COLOR["control"]),
                ("H4_aug_control", "H4: LoRA's data, no fine-tuning (ablation)", "#7b6fd0"),
                ("S0_hibou_l_cls_linear", "original Hibou-L probe (baseline)", BLUE),
                ("S5_lora", "Hibou-L + LoRA (new method)", GOOD)]


def _dot_plot(ax, fontsize=9) -> None:
    """Validation BA with 95% slide-bootstrap CIs for SUMMARY_ARMS (one shared axis, CIs as whiskers)."""
    rows = [(lab, col, a["valid"]["seed_avg"]) for arm, lab, col in SUMMARY_ARMS if (a := _j(f"arms/{arm}.json"))]
    for i, (lab, col, b) in enumerate(rows):
        ax.plot(b["ci_ba"], [i, i], color=col, linewidth=2.2)
        ax.plot(b["ba"], i, "o", color=col, ms=8, mec=SURFACE, mew=1.5)
        ax.text(b["ci_ba"][1] + 0.006, i, f"{b['ba']:.3f}", va="center", fontsize=fontsize - 1, color=INK2)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=fontsize, color=INK)
    ax.set_xlim(min(r[2]["ci_ba"][0] for r in rows) - 0.02, 1.0)
    ax.set_xlabel("Validation balanced accuracy (dot) with 95% slide-bootstrap CI (line)", color=INK2, fontsize=fontsize)
    _style(ax)


def x_summary_figure() -> None:
    """The whole study in one 16:9 image for an X/Twitter post (1200×675 px)."""
    k = _key_numbers()
    if k is None:
        return
    fig = plt.figure(figsize=(12, 6.75), dpi=100, facecolor=SURFACE)
    fig.text(0.03, 0.935, "Can the best pathology foundation model get better at spotting breast-cancer metastases?",
             fontsize=15, weight="bold", color=INK)
    fig.text(0.03, 0.89, "Pre-registered, one-change-at-a-time tests on Hibou-L · PatchCamelyon lymph-node patches · "
             "slide-level statistics · test split still sealed", fontsize=10.5, color=INK2)
    ax = fig.add_axes((0.27, 0.17, 0.31, 0.62))
    _dot_plot(ax, fontsize=9)
    ax.set_xlabel("Validation balanced accuracy\n(dot) with 95% slide-bootstrap CI (line)", color=INK2, fontsize=9)
    ax.set_title("Validation split (results so far)", fontsize=11, color=INK, loc="left")
    dup = k["dup"]
    points = [(GOOD, "Fine-tuning helps", f"LoRA fine-tuning: {k['gain']} balanced accuracy vs. the original probe "
               f"(paired over {k['slides']} validation slides, p = {k['p']:.2g})."
               + (f" It also beats its ablation (same data, no fine-tuning) by {k['h4']}." if k["h4"] else "")),
              (GROUP_COLOR["control"], "Cheap tricks do not", (f"{'Some' if k['frozen_sig'] else 'None'} of the {k['n_frozen']} frozen-feature changes "
                                                                "(other layers, heads, rotation averaging, label cleaning) has a validation gain whose CI excludes zero."))]
    if dup:
        points.append((ORANGE, "PCam has a train–test leak", (f"{dup['n']} test images are pixel copies of train images, all from "
                                                               f"slide {dup['test_slide'].replace('camelyon16_', '')}, a duplicate scan; "
                                                               "results will also be reported without it.")))
    y, line = 0.80, 10 * 1.3 / (6.75 * 72)  # one 10-pt text line at linespacing 1.3, in figure fractions
    for col, head, body in points:
        fig.patches.append(Rectangle((0.625, y - 0.013), 0.011, 0.026, transform=fig.transFigure, facecolor=col, edgecolor=col))
        fig.text(0.645, y, head, fontsize=12.5, weight="bold", color=INK, va="center")
        text = textwrap.fill(body, 50)
        fig.text(0.645, y - 0.033, text, fontsize=10, color=INK, va="top", linespacing=1.3)
        y -= 0.033 + line * (text.count("\n") + 1) + 0.055
    fig.text(0.03, 0.04, f"{AUTHOR} · {LAB} · {REPO}", fontsize=9.5, color=INK2)
    fig.savefig(FIG_DIR / "summary_x.png", dpi=100, facecolor=SURFACE)
    plt.close(fig)


def _image(ax, name: str, title: str | None = None) -> None:
    """Place an already generated figure in a poster panel (aspect kept)."""
    ax.set_axis_off()
    path = FIG_DIR / name
    if path.exists():
        ax.imshow(plt.imread(path))
    if title:
        ax.set_title(title, fontsize=15, color=INK, loc="left", weight="bold")


def _panel(ax, title: str, lines: list[str], width: int = 58) -> None:
    """Text panel: bold title and wrapped bullet lines."""
    ax.set_axis_off()
    ax.text(0, 1, title, fontsize=17, weight="bold", color=BLUE, va="top", transform=ax.transAxes)
    body = "\n".join(textwrap.fill(f"• {s.replace('`', '')}", width, subsequent_indent="  ") for s in lines)  # no Markdown code marks
    ax.text(0, 0.9, body, fontsize=12.5, color=INK, va="top", linespacing=1.45, transform=ax.transAxes)


def poster_figure() -> None:
    """The study as a landscape conference poster (48×36 in ratio), composed from the generated figures."""
    k = _key_numbers()
    if k is None:
        return
    from pcam_hc.report_experiments import ladder_findings

    dv, dup = k["dv"], k["dup"]
    fig = plt.figure(figsize=(24, 18), dpi=100, facecolor=SURFACE)
    fig.patches.append(Rectangle((0, 0.915), 1, 0.085, transform=fig.transFigure, facecolor=BLUE, edgecolor=BLUE))
    fig.text(0.015, 0.962, f"{TITLE}: is the strongest frozen pathology model still improvable?", fontsize=30, weight="bold", color="white", va="center")
    fig.text(0.015, 0.93, f"{AUTHOR} · {LAB} · {datetime.date.today().isoformat()} · {REPO}", fontsize=15, color="white", va="center")
    # rows: pipeline strip | question + architecture | method + reproduction + ladder | results + caveats; examples span rows 1-2
    gs = fig.add_gridspec(4, 4, left=0.015, right=0.985, top=0.9, bottom=0.02, height_ratios=[0.11, 0.28, 0.38, 0.23], hspace=0.14, wspace=0.08)
    _image(fig.add_subplot(gs[0, :]), "pipeline.png")
    _panel(fig.add_subplot(gs[1, 0]), "Question and data", [
        "Checking sentinel lymph nodes for breast-cancer metastases is slow by eye; foundation models are ranked with a frozen backbone and a linear probe.",
        "Question: do adaptation tricks reported elsewhere still help on top of Hibou-L, the model with the best published frozen-probe PCam score?",
        f"PCam: train {dv['train_n']:,} / valid {dv['valid_n']:,} / test {dv['test_n']:,} patches (96×96 px) from {dv['train_slides']} / {dv['valid_slides']} / {dv['test_slides']} slides; no slide shared.",
        "Every step, metric and decision rule was pre-registered before any data were loaded."])
    _panel(fig.add_subplot(gs[2, 0]), "Method", [
        "Ladder S1–S6: representation, head, rotation averaging, label cleaning, fusion, LoRA, final combination.",
        "A step is adopted only if its best candidate wins on 5-fold slide-grouped cross-validation (Holm-corrected per-slide sign-flip test) and does not hurt validation.",
        "95% CIs: stratified slide-cluster bootstrap with BCa intervals.",
        "Controls: shuffled labels, majority class, colour histogram, random-weight and natural-image ViT-L; ablation H4: LoRA's data and augmentation without fine-tuning.",
        "The official test split and other hospitals stay sealed in code until the ladder is frozen."])
    _image(fig.add_subplot(gs[1, 1:3]), "architecture.png", "Architecture")
    _image(fig.add_subplot(gs[2, 1]), "stage_a.png", "Reproduction and controls")
    _image(fig.add_subplot(gs[2, 2]), "ladder_deltas.png", "Improvement ladder")
    _panel(fig.add_subplot(gs[3, 0:2]), "Results so far (validation and train CV)", ladder_findings(), width=118)
    _image(fig.add_subplot(gs[1:3, 3]), "examples.png", "Example outputs")
    caveats = ["Validation has few slides, so its CIs are wide; ideas are selected on train CV.",
               "LoRA and H4 are single training runs; seed sensitivity is postponed."]
    if dup:
        caveats.insert(0, f"Leak: {dup['n']} PCam test images are pixel copies of train images (slide {dup['test_slide'].replace('camelyon16_', '')}, a duplicate scan); "
                          "every test result will also be reported without it.")
    caveats += ["Next: other foundation models (B*), fusion (S4), final combination (S6) and its ablations, ConvNeXt-T, then the one-shot sealed test and WILDS hospitals."]
    _panel(fig.add_subplot(gs[3, 2:4]), "Caveats and next steps", caveats, width=118)
    fig.savefig(FIG_DIR / "poster.png", dpi=100, facecolor=SURFACE)
    plt.close(fig)


def ladder_animation() -> None:
    """GIF: the ladder classifiers appear one by one (paired Δ vs. the original probe with 95% CIs) on fixed axes."""
    from pcam_hc.report_experiments import ladder_rows

    rows = sorted(ladder_rows(), key=lambda r: (STEP_ORDER.index(r["step"]) if r["step"] in STEP_ORDER else 99, r["arm"]))
    if not rows:
        return
    adopted = {s["winner"] for p in (PATHS.results / "steps").glob("*.json") if (s := json.loads(p.read_text()))["adopted"]}
    lo = min(100 * min(r["cmp"][k]["ci_ba"][0] for k in ("oof", "valid")) for r in rows) - 0.3
    hi = max(100 * max(r["cmp"][k]["ci_ba"][1] for k in ("oof", "valid")) for r in rows) + 0.3
    fig, ax = plt.subplots(figsize=(9, 6.4), dpi=90, facecolor=SURFACE)
    fig.subplots_adjust(left=0.42, right=0.97, top=0.83, bottom=0.12)

    def draw(i: int) -> None:
        ax.clear()
        _style(ax)
        ax.axvline(0, color=INK2, linewidth=1)
        ax.set_xlim(lo, hi)  # fixed axes for every frame, so positions are comparable across frames
        ax.set_ylim(len(rows) - 0.5, -0.5)
        for j, r in enumerate(rows[: i + 1]):
            for key, dy, col in (("oof", -0.15, BLUE), ("valid", 0.15, ORANGE)):
                d = r["cmp"][key]
                ax.plot([100 * d["ci_ba"][0], 100 * d["ci_ba"][1]], [j + dy] * 2, color=col, linewidth=2)
                ax.plot(100 * d["delta_ba"], j + dy, "o", color=col, ms=6, mec=SURFACE, mew=1)
        refs = {r["arm"]: "" if r["cmp"]["reference_oof"] == "S0_hibou_l_cls_linear" else f" (OOF vs. {r['cmp']['reference_oof']})" for r in rows}
        labels = [f"{r['arm']}{refs[r['arm']]}{'  ✓ adopted' if r['arm'] in adopted else ''}" if j <= i else "" for j, r in enumerate(rows)]
        ax.set_yticks(range(len(rows)), labels, fontsize=8)
        ax.tick_params(axis="y", length=0)
        for t, r in zip(ax.get_yticklabels(), rows):
            t.set_color(GOOD if r["arm"] in adopted else INK)
        ax.set_xlabel("Δ balanced accuracy vs. the original Hibou-L probe (pt), 95% slide-bootstrap CI", color=INK2, fontsize=9)
        ax.plot([], [], "o-", color=BLUE, label="train cross-validation (OOF, paired)")
        ax.plot([], [], "o-", color=ORANGE, label="validation split (paired)")
        ax.legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)  # above the plot, never over a row
        r, v = rows[i], rows[i]["cmp"]["valid"]
        fig.suptitle(f"Improvement ladder, classifier {i + 1} of {len(rows)}: {r['step']}\n{r['arm']}: Δ valid "
                     f"{100 * v['delta_ba']:+.2f} pt [{100 * v['ci_ba'][0]:+.2f}, {100 * v['ci_ba'][1]:+.2f}]"
                     f"{' (adopted)' if r['arm'] in adopted else ''}", fontsize=10.5, color=INK, x=0.02, ha="left")

    frames = list(range(len(rows))) + [len(rows) - 1] * 3  # hold the final frame
    anim = FuncAnimation(fig, draw, frames=frames)
    anim.save(FIG_DIR / "ladder.gif", writer=PillowWriter(fps=1))  # https://matplotlib.org/stable/api/_as_gen/matplotlib.animation.PillowWriter.html
    plt.close(fig)


def build_graphics() -> None:
    architecture_figure()
    x_summary_figure()
    ladder_animation()
    poster_figure()  # last: it embeds architecture.png and the figures report.build() wrote before


if __name__ == "__main__":
    build_graphics()
