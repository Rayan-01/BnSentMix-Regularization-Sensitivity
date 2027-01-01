"""Check XGBoost learning rates at 200 trees using the selected depth and penalty."""

from family_search import XGB, folder, vectorize, predict, save
import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

out = folder.parent / "rate_check"


def check(task):
    index, feature, train, holdout = task
    path = out / f"{index}_{feature}.json"
    if path.exists():
        return
    record = json.loads((folder / f"XGBoost_{index}_{feature}.json").read_text())
    seed = 1042 + index
    splitter = StratifiedKFold(3, shuffle=True, random_state=seed)
    folds = [
        vectorize(text, labels, train[a], train[b], feature)
        for a, b in splitter.split(text[train], labels[train])
    ]
    params = record["winner"]
    baseline = params["learning_rate"]
    last = record["steps"][-1]
    assert last["trees"] == 200
    scores = {baseline: last["fold_f1"][str(last["kept"][0])]}
    for rate in (0.1, 0.3, 0.5, 0.8):
        if rate in scores:
            continue
        candidate = dict(params, learning_rate=rate)
        scores[rate] = [predict(XGB, candidate, seed, 200, fold)[0] for fold in folds]
        print(record["features"], index, rate, np.mean(scores[rate]), flush=True)
    winner = max(scores, key=lambda rate: np.mean(scores[rate]))
    if winner == baseline:
        score = record["outer_f1"]
        with np.load((folder / f"XGBoost_{index}_{feature}.npz")) as data:
            pred = data["pred"]
    else:
        outer = vectorize(text, labels, train, holdout, feature)
        score, pred = predict(XGB, dict(params, learning_rate=winner), seed, 200, outer)
    np.savez_compressed(
        path.with_suffix(".npz"), rows=ids[holdout], gold=labels[holdout], pred=pred
    )
    save(path, dict(scores=scores, chosen=winner, outer_f1=score))
    print("Complete", index, feature, winner, score, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    out.mkdir(exist_ok=True)
    data = np.load(folder.parent / "split.npz")
    text, labels, ids = [data[key][data["tr"]] for key in ("x", "y", "ids")]
    outer = RepeatedStratifiedKFold(n_splits=3, n_repeats=2, random_state=42)
    tasks = [
        (i, j, tr, te)
        for i, (tr, te) in enumerate(outer.split(text, labels))
        for j in (1, 0)
        if i < 3
    ]
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(check, tasks))
    with (folder.parent / "rates.csv").open("w", newline="", encoding="utf8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "repeat",
                "fold",
                "features",
                "inner_0.1",
                "inner_0.3",
                "inner_0.5",
                "inner_0.8",
                "selected_rate",
                "outer_f1",
            ]
        )
        for path in sorted(out.glob("*.json")):
            i, j = map(int, path.stem.split("_"))
            if i >= 3:
                continue
            r = json.loads(path.read_text())
            writer.writerow(
                [
                    i // 3 + 1,
                    i % 3 + 1,
                    "TF-IDF" if j else "BoW",
                    *(np.mean(r["scores"][str(rate)]) for rate in (0.1, 0.3, 0.5, 0.8)),
                    r["chosen"],
                    r["outer_f1"],
                ]
            )
