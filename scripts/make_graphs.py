"""Make every graph for the paper and the presentation from the saved results, with one command.

  python scripts/make_graphs.py                 # reads results/12types/, writes docs/images/

It runs no model: it only reads results/12types/metrics.json and learning_curve.json, so it takes
a few seconds. Run scripts/evaluate_12types.py first if the results changed.

Graphs
  f1_by_test_set.png          entity F1 of the three models on the three test sets
  field_accuracy.png          share of lines with quantity, unit, and ingredient all correct
  per_type_f1.png             F1 of each entity type on the TASTEset test split
  phenomena_field_accuracy.png  field accuracy by kind of line on the TASTEset test split
  learning_curve.png          CRF validation F1 against the number of training lines
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MODELS = ["rules", "crf", "roberta"]
NAMES = {"rules": "Rules (NYT word lists)", "crf": "CRF", "roberta": "RoBERTa-base (ours)"}
COLORS = {"rules": "#257de0", "crf": "#f47230", "roberta": "#00b894"}  # fixed per model, checked for color blindness
SETS = ["tasteset-test", "unseen", "scraped"]
SET_NAMES = {"tasteset-test": "TASTEset test\n(824 lines)", "unseen": "Unseen lines\n(600 lines)",
             "scraped": "Pinch of Yum\n(151 lines, new site)"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e5e5e5"


def style(ax, title, ylabel=None):
    ax.set_title(title, loc="left", fontsize=12, color=TEXT, pad=12)
    if ylabel:
        ax.set_ylabel(ylabel, color=MUTED)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def grouped_bars(ax, groups, values, label_fmt="{:.3f}", label_best=True):
    """values[model] = list aligned with groups. Bars of a group sit 2 px apart; the best value is labeled."""
    n, width = len(MODELS), 0.26
    best = [max(MODELS, key=lambda mm: values[mm][i]) for i in range(len(groups))]  # first model on ties
    for k, m in enumerate(MODELS):
        xs = [i + (k - (n - 1) / 2) * width for i in range(len(groups))]
        ax.bar(xs, values[m], width * 0.92, color=COLORS[m], label=NAMES[m], edgecolor="white", linewidth=1)
        for i, (x, v) in enumerate(zip(xs, values[m])):
            if not label_best or best[i] == m:
                ax.text(x, v + 0.01, label_fmt.format(v), ha="center", va="bottom", fontsize=8, color=TEXT)
    ax.set_xticks(range(len(groups)), groups)


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / name, dpi=200)
    plt.close(fig)
    print("wrote", out / name)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(ROOT / "results" / "12types"))
    ap.add_argument("--out", default=str(ROOT / "docs" / "images"))
    a = ap.parse_args()
    res, out = Path(a.results), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    m = json.loads((res / "metrics.json").read_text(encoding="utf-8"))["models"]
    MODELS[:] = [x for x in MODELS if x in m]  # a run without the RoBERTa model has two models

    for key, title, name in [("f1", "Entity-level F1 (exact span and type match)", "f1_by_test_set.png"),
                             ("field_acc", "Field accuracy: quantity, unit, and ingredient all correct",
                              "field_accuracy.png")]:
        fig, ax = plt.subplots(figsize=(8, 4.2))
        grouped_bars(ax, [SET_NAMES[s] for s in SETS], {x: [m[x][s][key] for s in SETS] for x in MODELS},
                     label_best=False)
        ax.set_ylim(0, 1.05)
        style(ax, title, "Score (higher is better)")
        ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18), labelcolor=TEXT)
        save(fig, out, name)

    per = {x: m[x]["tasteset-test"]["per_type"] for x in MODELS}
    ref = MODELS[-1]
    types = sorted(per[ref], key=lambda t: -per[ref][t]["support"])
    fig, ax = plt.subplots(figsize=(11, 4.5))
    grouped_bars(ax, [f"{t.replace('_', ' ').lower()}\n(n={per[ref][t]['support']})" for t in types],
                 {x: [per[x].get(t, {"f1": 0})["f1"] for t in types] for x in MODELS}, label_fmt="{:.2f}")
    ax.set_ylim(0, 1.08)
    ax.tick_params(axis="x", labelsize=8)
    style(ax, "F1 by entity type, TASTEset test split (types sorted by number of gold spans; best value labeled)", "F1")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2), labelcolor=TEXT)
    save(fig, out, "per_type_f1.png")

    ph = {x: m[x]["tasteset-test"]["by_phenomenon"] for x in MODELS}
    kinds = sorted(ph[ref], key=lambda k: -ph[ref][k]["lines"])
    fig, ax = plt.subplots(figsize=(10, 4.5))
    short = {"long / chatty (>10 words)": "long\n(>10 words)", "alternative (or)": "alternative\n(or)",
             "parenthetical note": "parenthetical\nnote"}
    grouped_bars(ax, [f"{short.get(k, k)}\n(n={ph[ref][k]['lines']})" for k in kinds],
                 {x: [ph[x][k]["field_acc"] for k in kinds] for x in MODELS}, label_fmt="{:.2f}")
    ax.set_ylim(0, 1.1)
    ax.tick_params(axis="x", labelsize=8)
    style(ax, "Field accuracy by kind of ingredient line, TASTEset test split", "Field accuracy")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2), labelcolor=TEXT)
    save(fig, out, "phenomena_field_accuracy.png")

    lc = json.loads((res / "learning_curve.json").read_text(encoding="utf-8"))
    pts = sorted((v["lines"], v["crf_val_f1"]) for v in lc.values())
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=COLORS["crf"], linewidth=2, marker="o", markersize=8,
            markeredgecolor="white", markeredgewidth=2)
    for x, y in pts:
        ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=9, color=TEXT)
    ax.set_xlabel("Training lines (25%, 50%, 100% of the TASTEset training recipes)", color=MUTED)
    ax.set_ylim(0.88, 0.96)
    style(ax, "CRF validation F1 is still rising at full training size", "Validation F1")
    save(fig, out, "learning_curve.png")


if __name__ == "__main__":
    main()
