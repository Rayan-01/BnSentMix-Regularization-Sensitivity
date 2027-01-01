"""Nested tuning of the remaining six classifier families on the BnSentMix training split."""

import os

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
import itertools
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from xgboost import XGBClassifier

folder = Path(__file__).resolve().parents[1] / "work" / "family_search"
folder.mkdir(exist_ok=True, parents=True)
LR = "Logistic regression"
MNB = "Multinomial NB"
CNB = "Complement NB"
RF = "Random forest"
ET = "Extra trees"
XGB = "XGBoost"
families = [LR, MNB, CNB, RF, ET, XGB]


def grid(**params):
    return [dict(zip(params, values)) for values in itertools.product(*params.values())]


def candidates(name):
    if name == LR:
        return grid(
            C=[0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 100.0],
            class_weight=[None, "balanced"],
        )
    if name in (MNB, CNB):
        return grid(
            alpha=[
                0.0001,
                0.001,
                0.003,
                0.01,
                0.03,
                0.1,
                0.3,
                0.5,
                1.0,
                2.0,
                3.0,
                5.0,
                10.0,
                30.0,
                100.0,
            ]
        )
    if name in (RF, ET):
        weights = [None, "balanced_subsample" if name == RF else "balanced"]
        return grid(
            max_depth=[None, 10, 25, 50], min_samples_leaf=[1, 2, 4, 8], class_weight=weights
        )
    # Cover all twelve original candidates and extend each axis around the original boundaries.
    base = grid(max_depth=[3, 5, 7], learning_rate=[0.03, 0.1], reg_lambda=[1.0, 3.0])
    extra = grid(max_depth=[2, 10], learning_rate=[0.1], reg_lambda=[1.0, 3.0])
    extra += grid(max_depth=[7], learning_rate=[0.01, 0.3], reg_lambda=[1.0, 3.0])
    extra += grid(max_depth=[7, 10], learning_rate=[0.1], reg_lambda=[0.0, 10.0])
    return base + extra


def estimator(name, params, seed, trees):
    if name == LR:
        return LogisticRegression(max_iter=4000, solver="lbfgs", random_state=seed, **params)
    if name == MNB:
        return MultinomialNB(**params)
    if name == CNB:
        return ComplementNB(**params)
    settings = dict(n_estimators=trees, random_state=seed, n_jobs=1, **params)
    if name == RF:
        return RandomForestClassifier(**settings)
    if name == ET:
        return ExtraTreesClassifier(**settings)
    return XGBClassifier(
        **settings,
        objective="multi:softprob",
        num_class=4,
        eval_metric="mlogloss",
        tree_method="hist",
        subsample=0.85,
        colsample_bytree=0.85,
        verbosity=0,
    )


def vectorize(text, labels, fit, holdout, tfidf):
    options = dict(
        ngram_range=(1, 2), min_df=2, max_features=20000, lowercase=False, dtype=np.float32
    )
    vect = TfidfVectorizer(sublinear_tf=True, **options) if tfidf else CountVectorizer(**options)
    return (
        vect.fit_transform(text[fit]),
        labels[fit],
        vect.transform(text[holdout]),
        labels[holdout],
    )


def predict(name, params, seed, trees, fold):
    x, y, xval, yval = fold
    clf = estimator(name, params, seed, trees)
    pred = clf.fit(x, y).predict(xval)
    return float(f1_score(yval, pred, average="macro")), pred


def save(path, record):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=1))
    tmp.replace(path)


def evaluate(task):
    index, tfidf, train, holdout, batch = task
    seed = 1042 + index
    rep = "TF-IDF" if tfidf else "BoW"
    split = StratifiedKFold(3, shuffle=True, random_state=seed)
    inner = [
        vectorize(text, labels, train[a], train[b], tfidf)
        for a, b in split.split(text[train], labels[train])
    ]
    outer = vectorize(text, labels, train, holdout, tfidf)
    for name in batch:
        dest = folder / f"{name.replace(' ', '_')}_{index}_{tfidf}.json"
        if dest.exists():
            continue
        started = time.monotonic()
        configs = candidates(name)
        stages = [(12, 4), (50, 2), (200, 1)] if name in (RF, ET, XGB) else [(None, 1)]
        active = list(range(len(configs)))
        record = dict(model=name, features=rep, outer=index, candidates=configs, steps=[])
        for trees, keep in stages:
            scores = {}
            for candidate in active:
                scores[candidate] = [
                    predict(name, configs[candidate], seed, trees, fold)[0] for fold in inner
                ]
            active = sorted(active, key=lambda j: (-np.mean(scores[j]), j))[:keep]
            record["steps"].append(dict(trees=trees, fold_f1=scores, kept=active))
            print(
                name,
                rep,
                index,
                "trees",
                trees,
                "kept",
                active,
                "elapsed",
                round(time.monotonic() - started, 1),
                flush=True,
            )
        winner = configs[active[0]]
        score, pred = predict(name, winner, seed, trees, outer)
        record.update(winner=winner, outer_f1=score, inner_f1=float(np.mean(scores[active[0]])))
        np.savez_compressed(
            dest.with_suffix(".npz"), rows=ids[holdout], gold=labels[holdout], pred=pred
        )
        save(dest, record)
        print(name, rep, index, "done", score, winner, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--group", choices=["all", "linear", "trees"], default="all")
    args = parser.parse_args()
    data = np.load(folder.parent / "split.npz")
    text, labels, ids = [data[key][data["tr"]] for key in ("x", "y", "ids")]
    assert len(text) == 13843
    outer = RepeatedStratifiedKFold(n_splits=3, n_repeats=2, random_state=42)
    splits = list(outer.split(text, labels))
    tasks = []
    if args.group != "trees":
        tasks.extend(
            (i, j, tr, te, families[:3]) for i, (tr, te) in enumerate(splits) for j in (0, 1)
        )
    if args.group != "linear":
        tasks.extend(
            (i, j, tr, te, batch)
            for i, (tr, te) in enumerate(splits)
            for j, batch in [(1, [XGB]), (0, [RF, ET]), (0, [XGB]), (1, [RF, ET])]
        )
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(evaluate, tasks))

    # Export fold summaries without the row identifiers or predictions.
    import csv

    with (folder.parent / "additional_folds.csv").open("w", newline="", encoding="utf8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "model",
                "repeat",
                "fold",
                "features",
                "candidates",
                "selected",
                "inner_f1",
                "outer_f1",
            ]
        )
        for path in sorted(folder.glob("*.json")):
            r = json.loads(path.read_text())
            writer.writerow(
                [
                    r["model"],
                    r["outer"] // 3 + 1,
                    r["outer"] % 3 + 1,
                    r["features"],
                    len(r["candidates"]),
                    json.dumps(r["winner"], sort_keys=True, separators=(",", ":")),
                    r["inner_f1"],
                    r["outer_f1"],
                ]
            )
