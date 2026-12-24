"""Figures from saved results.  python -m experiments.figures --split val"""
import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from experiments.config import RAW, ROOT
from experiments.rq3 import value_rows

BLUE, ORANGE, INK, GREY, LINE = "#257de0", "#f47230", "#191919", "#666666", "#dddddd"
ARM_NAMES = {"lines": "plain lines, no mask", "prompted": "asked for JSON, no mask", "masked": "asked for JSON, masked",
             "masked_indent": "masked, indented JSON", "masked_bare": "masked, schema not in prompt",
             "reason": "reason first, then masked"}
METHOD_NAMES = {"item number": "item number", "ask the model": "ask the model", "agreement": "agreement of 5 samples",
                "mean probability": "mean token probability", "min probability": "lowest token probability",
                "logistic regression": "logistic regression", "boosted trees": "boosted trees (Vernier)"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.labelcolor": GREY,
                     "xtick.color": GREY, "ytick.color": INK, "axes.edgecolor": LINE, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False, "svg.fonttype": "path", "svg.hashsalt": "vernier"})


def save(fig, name):
    for kind in ("svg", "png"):
        fig.savefig(ROOT / f"report/figures/{name}.{kind}", dpi=200, bbox_inches="tight", facecolor="white",
                    metadata={"Date": None} if kind == "svg" else None)
    plt.close(fig)


def dots(ax, names, mid, lo, hi, strong=()):
    y = np.arange(len(names))[::-1]
    for i, n in enumerate(names):
        color = BLUE if n in strong else GREY
        ax.plot([lo[i], hi[i]], [y[i], y[i]], color=color, lw=2, solid_capstyle="round")
        ax.plot(mid[i], y[i], "o", color=color, ms=8, mec="white", mew=1.5)
        ax.annotate(f"{mid[i]:.2f}", (mid[i], y[i]), (0, 7), textcoords="offset points", ha="center", fontsize=8)
    ax.set_yticks(y, names)
    ax.set_ylim(-0.6, len(names) - 0.3)
    ax.tick_params(length=0)
    ax.grid(axis="x", color=LINE, lw=0.6)
    ax.set_axisbelow(True)


def accuracy(model, split):
    r = pd.DataFrame(json.loads((ROOT / f"results/rq1-{model}-{split}.json").read_text())["levels"])
    r = r[r.set == "all"].set_index("arm")
    r = r.loc[[a for a in ARM_NAMES if a in r.index]]
    fig, ax = plt.subplots(figsize=(6, 0.45 * len(r) + 0.6))
    dots(ax, [ARM_NAMES[a] for a in r.index], r.accuracy.tolist(), r.lo.tolist(), r.hi.tolist(),
         [ARM_NAMES["masked"]])
    ax.set_xlabel("share of fields that are right, with 95% interval")
    save(fig, f"accuracy-{model}-{split}")


def detection(model, split):
    r = pd.DataFrame(json.loads((ROOT / f"results/rq3-{model}-{split}.json").read_text())["results"])
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.4), sharey=True, sharex=True)
    for ax, part in zip(axes, ("unseen schemas", "seen schemas")):
        t = r[r.part == part].set_index("method").loc[list(METHOD_NAMES)]
        dots(ax, list(METHOD_NAMES.values()), t.auroc.tolist(), t.lo.tolist(), t.hi.tolist(),
             [METHOD_NAMES["boosted trees"]])
        ax.axvline(0.5, color=GREY, lw=1, ls=":")
        ax.set_title(f"{part} ({t.fields.iloc[0]:,} fields)", fontsize=9, loc="left")
        ax.set_xlabel("AUROC, 0.5 is guessing")
    fig.tight_layout()
    save(fig, f"detection-{model}-{split}")


def reliability(model, split):
    val = pd.read_parquet(RAW / "scores-0.5b-val.parquet")
    val = val[value_rows(val)]
    t = pd.read_parquet(RAW / f"scores-{model}-{split}.parquet")
    t = t[value_rows(t)]
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    ax.plot([0, 1], [0, 1], color=GREY, lw=1, ls=":")
    for name, color in (("min probability", ORANGE), ("boosted trees", BLUE)):
        p = LogisticRegression(C=1e6).fit(val[[name]], val.wrong).predict_proba(t[[name]])[:, 1]
        bins = np.array_split(np.argsort(p, kind="stable"), 10)
        x, y = [p[b].mean() for b in bins], [t.wrong.to_numpy()[b].mean() for b in bins]
        ax.plot(x, y, "-o", color=color, lw=2, ms=6, mec="white", mew=1, label=METHOD_NAMES[name])
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="predicted chance of being wrong", ylabel="share that is wrong")
    ax.grid(color=LINE, lw=0.6)
    ax.tick_params(length=0)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    save(fig, f"reliability-{model}-{split}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="0.5b")
    ap.add_argument("--split", default="val")
    a = ap.parse_args()
    (ROOT / "report/figures").mkdir(exist_ok=True)
    for draw in (accuracy, detection, reliability):
        draw(a.model, a.split)


if __name__ == "__main__":
    main()
