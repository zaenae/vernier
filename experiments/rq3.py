"""RQ3: train the detector on train, tune on validation, report on --split."""
import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.config import RAW, ROOT
from experiments.fields import agreement, table
from experiments.stats import load_raw, p_value, resample
from experiments.synth import HELD_OUT
from vernier.features import GROUPS, NAMES

SEEDS = (0, 1, 2)
BASELINES = ["mean probability", "min probability", "agreement", "ask the model", "item number"]


def logistic(c):
    return lambda seed: make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000, random_state=seed))


def boosted(rate, leaves):
    return lambda seed: HistGradientBoostingClassifier(
        learning_rate=rate, max_leaf_nodes=leaves, max_iter=200, l2_regularization=1.0, min_samples_leaf=40,
        early_stopping=False, max_features=0.5, random_state=seed)


GRID = {
    "logistic regression": {f"C={c}": logistic(c) for c in (0.01, 0.1, 1.0)},
    "boosted trees": {f"rate={r} leaves={n}": boosted(r, n) for r in (0.03, 0.1) for n in (4, 8, 16)},
}


def fit(make, t, names):
    return [make(s).fit(t[names].astype(float), t.wrong) for s in SEEDS]


def score(models, t, names):
    return np.mean([m.predict_proba(t[names].astype(float))[:, 1] for m in models], 0)


def baselines(model, split, t):
    """Every baseline as a doubt score, higher means more likely wrong."""
    out = {"mean probability": -t.raw_mean.to_numpy(), "min probability": -t.raw_min.to_numpy(),
           "agreement": -np.array(agreement(model, split, t))}
    yes = {r["id"]: r["yes"] for r in load_raw(model, split, "ask")}
    out["ask the model"] = -np.array([yes[i][p] for i, p in zip(t.id, t.path)])
    out["item number"] = t["index"].to_numpy(float)
    return out


def auroc_draws(s, wrong, doc, w):
    """AUROC for every row of document weights w, ties counted as half."""
    order = np.argsort(s, kind="stable")
    cuts = np.flatnonzero(np.r_[True, np.diff(s[order]) > 0])
    y, d = wrong[order].astype(np.float32), doc[order]
    out = []
    for part in np.array_split(w, max(1, len(w) * len(s) // 20_000_000)):
        f = part[:, d]
        pos = np.add.reduceat(f * y, cuts, 1)
        neg = np.add.reduceat(f * (1 - y), cuts, 1)
        below = np.cumsum(neg, 1) - neg
        out.append((pos * (below + neg / 2)).sum(1) / (pos.sum(1) * neg.sum(1)))
    return np.concatenate(out)


def ece(p, y, bins=10):
    order = np.argsort(p, kind="stable")
    parts = [x for x in np.array_split(order, bins) if len(x)]
    return float(sum(len(x) * abs(p[x].mean() - y[x].mean()) for x in parts) / len(p))


def caught(s, y, share=0.1):
    """Share of all errors among the most doubtful fields."""
    k = max(1, round(share * len(s)))
    return float(y[np.argsort(-s, kind="stable")[:k]].sum() / y.sum())


def value_rows(t):
    """Fields of finished answers that exist in the gold answer. Invented list items are easy to spot by position."""
    return (~t.cut & ~t.extra).to_numpy()


def parts(t):
    unseen = (t.set == "sob") | t.kind.isin(HELD_OUT)
    value = value_rows(t)
    return {"unseen schemas": unseen & value, "unseen schemas, public only": (t.set == "sob") & value,
            "seen schemas": ~unseen & value, "cord": (t.set == "cord") & value,
            "synth seen": (t.set == "synth") & ~unseen & value, "synth held out": t.kind.isin(HELD_OUT) & value,
            "unseen schemas, every field": unseen, "seen schemas, every field": ~unseen}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="0.5b", help="model whose answers are scored")
    ap.add_argument("--split", default="val")
    a = ap.parse_args()
    train, val = table("0.5b", "train"), table("0.5b", "val")
    result = {"model": a.model, "split": a.split, "train_fields": len(train), "train_wrong": float(train.wrong.mean()),
              "tuning": {}}
    # train on every field or only on the kind the main metric looks at, whichever validates better
    rows = {"every field": train, "values": train[value_rows(train)]}
    unseen = parts(val)["unseen schemas"].to_numpy()
    best = {}
    for kind, grid in GRID.items():
        tuned = {(k, r): roc_auc_score(val.wrong[unseen], score(fit(m, d, NAMES), val[unseen], NAMES))
                 for k, m in grid.items() for r, d in rows.items()}
        result["tuning"][kind] = {", ".join(k): v for k, v in tuned.items()}
        top = max(tuned, key=tuned.get)
        best[kind] = (tuned[top], grid[top[0]], top[1])
    detector = max(best, key=lambda k: best[k][0])
    result["detector"] = detector
    models = {k: fit(m, rows[r], NAMES) for k, (_, m, r) in best.items()}
    _, make, use = best[detector]
    train = rows[use]

    val_scores = baselines("0.5b", "val", val) | {k: score(m, val, NAMES) for k, m in models.items()}
    result["validation AUROC, unseen schemas"] = {
        k: roc_auc_score(val.wrong[unseen], s[unseen]) for k, s in val_scores.items()}
    base = max(BASELINES, key=result["validation AUROC, unseen schemas"].get)
    result["best baseline"] = base
    # one-variable logistic on validation, so calibration is compared on equal terms
    keep = value_rows(val)
    scale = {k: LogisticRegression(C=1e6).fit(s[keep, None], val.wrong[keep]) for k, s in val_scores.items()}

    t = val if (a.model, a.split) == ("0.5b", "val") else table(a.model, a.split)
    scores = baselines(a.model, a.split, t) | {k: score(m, t, NAMES) for k, m in models.items()}
    dropped = {g: fit(make, train, [n for n in NAMES if n not in GROUPS[g]]) for g in GROUPS}
    for g, m in dropped.items():
        scores[f"without {g}"] = score(m, t, [n for n in NAMES if n not in GROUPS[g]])
    # trained without the public set that dominates the unseen schemas
    other = train[train.set != "sob"]
    scores["trained without sob"] = score(fit(make, other, NAMES), t, NAMES)
    y = t.wrong.to_numpy()
    result["results"] = []
    for name, keep in parts(t).items():
        keep = np.asarray(keep)
        if not keep.any() or y[keep].all() or not y[keep].any():
            continue
        doc = pd.factorize(t.id[keep], sort=True)[0]
        w = resample(doc.max() + 1)
        draws = {k: auroc_draws(s[keep], y[keep], doc, w) for k, s in scores.items()}
        for k, s in scores.items():
            row = {"part": name, "method": k, "docs": int(doc.max() + 1), "fields": int(keep.sum()),
                   "wrong": float(y[keep].mean()), "auroc": roc_auc_score(y[keep], s[keep]),
                   "auprc": average_precision_score(y[keep], s[keep]), "caught at 10%": caught(s[keep], y[keep])}
            row["lo"], row["hi"] = np.quantile(draws[k], [0.025, 0.975])
            if k in scale:
                row["ece"] = ece(scale[k].predict_proba(s[keep][:, None])[:, 1], y[keep])
            against = detector if k.startswith(("without", "trained")) else base
            diff = draws[k] - draws[against]
            row["against"] = against
            row["diff"] = row["auroc"] - roc_auc_score(y[keep], scores[against][keep])
            row["diff lo"], row["diff hi"] = np.quantile(diff, [0.025, 0.975])
            row["p"] = p_value(diff) if k != against else 1.0
            result["results"].append(row)
    # spread over seeds, to show the averaging is not hiding anything
    main_part = parts(t)["unseen schemas"].to_numpy()
    result["auroc by seed"] = [
        roc_auc_score(y[main_part], m.predict_proba(t[NAMES].astype(float))[main_part, 1]) for m in models[detector]]
    path = ROOT / "results" / f"rq3-{a.model}-{a.split}.json"
    path.write_text(json.dumps(result, indent=1, default=float) + "\n")
    if a.split == "val":
        joblib.dump({"models": models[detector], "scale": scale[detector], "names": NAMES}, ROOT / "results/detector.joblib")
    chance = {f"{k} chance": m.predict_proba(scores[k][:, None])[:, 1] for k, m in scale.items()}
    t.assign(**{k: scores[k] for k in scale}, **chance).drop(columns="value").to_parquet(
        RAW / f"scores-{a.model}-{a.split}.parquet")
    pd.set_option("display.width", 200)
    r = pd.DataFrame(result.pop("results"))
    print(json.dumps(result, indent=1, default=float))
    print(r[r.part.isin(["unseen schemas", "seen schemas"])].drop(columns=["docs"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
