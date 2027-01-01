"""Repeat the extra experiments from the paper."""

import argparse
import os
import re
import unicodedata
from itertools import product
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import (
    ParameterSampler,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    train_test_split,
)
from sklearn.svm import LinearSVC

work = Path(__file__).resolve().parents[1] / "work"


def normalize(text):
    text = str(text).replace("\u200c", "").replace("\u200d", "").lower().strip()
    text = re.sub(r"https?://\S+|www\.\S+", " url ", text)
    text = re.sub(r"\b\S+@\S+\.\S+\b", " email ", text)
    text = "".join(
        c if c.isspace() or c in "!?.,'\"-" or unicodedata.category(c)[0] in "LNM" else " "
        for c in text
    )
    return " ".join(text.split())


def load_data(filename, column):
    data = pd.read_csv(work / filename, keep_default_na=False)
    data["text"] = data[column].map(normalize)
    data = data[data.text.ne("") & data.Label.ne("")].copy()
    data["Label"] = data.Label.astype(int)
    consistent = data.groupby("text").Label.transform("nunique").eq(1)
    data = data[consistent].drop_duplicates("text")
    print(filename, len(data), "comments")
    return data


def prepare():
    data = load_data("dataset.csv", "Sentence")
    remaining, test = train_test_split(
        np.arange(len(data)), test_size=0.15, stratify=data.Label, random_state=42
    )
    train, valid = train_test_split(
        remaining, test_size=0.15 / 0.85, stratify=data.Label.iloc[remaining], random_state=42
    )
    assert [len(train), len(valid), len(test)] == [13843, 2967, 2967]
    np.savez(
        work / "split.npz",
        ids=data.index.to_numpy(),
        x=data.text.to_numpy(dtype=str),
        y=data.Label.to_numpy(),
        tr=train,
        va=valid,
        te=test,
    )


def vectorizer(feature):
    options = dict(
        ngram_range=(1, 2), max_features=20000, min_df=2, dtype=np.float32, lowercase=False
    )
    if feature == "BoW":
        return CountVectorizer(**options)
    return TfidfVectorizer(sublinear_tf=True, **options)


def mixed_errors():
    data = np.load(work / "split.npz")
    train, test = data["tr"], data["te"]
    texts, labels = data["x"], data["y"]
    predictions = {}
    for feature, c in [("BoW", 0.1), ("TF-IDF", 0.5)]:
        words = vectorizer(feature)
        model = LinearSVC(C=c, dual="auto", random_state=42, max_iter=10000)
        model.fit(words.fit_transform(texts[train]), labels[train])
        predictions[feature] = model.predict(words.transform(texts[test]))

    # The original TF-IDF model gave these five words the highest weights for Mixed.
    pattern = re.compile(r"\b(?:but|kintu|bt|though|tobe)\b")
    mixed = labels[test] == 3
    marker = np.array([bool(pattern.search(text)) for text in texts[test]])
    both_negative = (predictions["BoW"] == 1) & (predictions["TF-IDF"] == 1)
    print("Mixed comments both models called Negative", sum(mixed & both_negative))
    for label, name in enumerate(["Positive", "Negative", "Neutral", "Mixed"]):
        selected = mixed & (predictions["TF-IDF"] == label)
        print(name, sum(selected & marker), "with a marker out of", sum(selected))


def settings(model, seed):
    if model == "SGD":
        parameter = "alpha"
        original = [1e-6, 1e-5, 1e-4, 1e-3]
        expanded = [1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 0.001, 0.003, 0.01, 0.03, 0.1]
    else:
        parameter = "C"
        original = [0.1, 0.5, 1.0, 2.0, 5.0]
        expanded = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 0.5, 1.0, 2.0, 5.0]
    weights = [None, "balanced"]
    sample = ParameterSampler(
        {parameter: original, "class_weight": weights}, n_iter=4, random_state=seed
    )
    return {
        "four": [(item[parameter], item["class_weight"]) for item in sample],
        "original_full": list(product(original, weights)),
        "expanded": list(product(expanded, weights)),
    }


def make_model(model, setting, seed):
    value, weight = setting
    if model == "SGD":
        return SGDClassifier(
            alpha=value,
            class_weight=weight,
            random_state=seed,
            loss="modified_huber",
            max_iter=4000,
            tol=1e-4,
        )
    return LinearSVC(C=value, class_weight=weight, dual="auto", random_state=seed, max_iter=10000)


def compare(texts, labels, train, holdout, feature, model, seed):
    grids = settings(model, seed)
    scores = {setting: [] for setting in grids["expanded"]}
    inner = StratifiedKFold(3, shuffle=True, random_state=seed)

    # Each search uses the same scores for settings it has in common.
    for fit, valid in inner.split(texts[train], labels[train]):
        words = vectorizer(feature)
        x_train = words.fit_transform(texts[train[fit]])
        x_valid = words.transform(texts[train[valid]])
        for setting in scores:
            classifier = make_model(model, setting, seed)
            classifier.fit(x_train, labels[train[fit]])
            predicted = classifier.predict(x_valid)
            scores[setting].append(f1_score(labels[train[valid]], predicted, average="macro"))

    words = vectorizer(feature)
    x_train = words.fit_transform(texts[train])
    x_holdout = words.transform(texts[holdout])
    result = {}
    for name, options in grids.items():
        best = max(options, key=lambda candidate: np.mean(scores[candidate]))
        classifier = make_model(model, best, seed)
        classifier.fit(x_train, labels[train])
        result[name] = f1_score(labels[holdout], classifier.predict(x_holdout), average="macro")
    return result


def nested():
    data = np.load(work / "split.npz")
    sent = load_data("Train.csv", "Data")
    assert len(sent) == 11070
    rows = []
    outer = RepeatedStratifiedKFold(n_splits=3, n_repeats=2, random_state=42)
    for dataset, model in [
        ("BnSentMix", "Linear SVM"),
        ("BnSentMix", "SGD"),
        ("SentNoB", "Linear SVM"),
    ]:
        if dataset == "SentNoB":
            texts, labels = sent.text.to_numpy(dtype=str), sent.Label.to_numpy()
        else:
            texts, labels = data["x"][data["tr"]], data["y"][data["tr"]]
        for index, (train, holdout) in enumerate(outer.split(texts, labels)):
            print(dataset, model, "round", index + 1, flush=True)
            bow, tfidf = [
                compare(texts, labels, train, holdout, feature, model, 1042 + index)
                for feature in ["BoW", "TF-IDF"]
            ]
            for search in bow:
                rows.append(
                    [
                        dataset,
                        model,
                        search,
                        index // 3 + 1,
                        index % 3 + 1,
                        bow[search],
                        tfidf[search],
                        tfidf[search] - bow[search],
                    ]
                )
    scores = pd.DataFrame(
        rows,
        columns=["dataset", "model", "search", "repeat", "fold", "BoW", "TF-IDF", "difference"],
    )
    scores.to_csv(work / "nested.csv", index=False)
    print(scores.groupby(["dataset", "model", "search"], sort=False).difference.mean().round(5))


if __name__ == "__main__":
    actions = {"prepare": prepare, "mixed": mixed_errors, "nested": nested}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("steps", nargs="+", choices=list(actions))
    for step in parser.parse_args().steps:
        actions[step]()
