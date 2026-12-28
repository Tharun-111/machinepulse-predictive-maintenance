"""Leakage-aware failure classification for the UCI AI4I benchmark."""
from pathlib import Path
import gzip
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
    confusion_matrix, fbeta_score, precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA = Path(__file__).resolve().parents[1] / "data" / "ai4i2020.csv.gz"
FEATURES = ("Type", "Air temperature [K]", "Process temperature [K]",
            "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]")
TARGET = "Machine failure"
EXTRA = ("Temperature difference [K]", "Power estimate [W]", "Wear torque interaction")
SEED = 42


def validate_inputs(frame):
    """Strictly validate six available sensor fields; ignore unrelated columns."""
    if not isinstance(frame, pd.DataFrame) or not len(frame):
        raise ValueError("Provide at least one sensor record.")
    missing = set(FEATURES).difference(frame.columns)
    if missing:
        raise ValueError(f"Missing fields: {', '.join(sorted(missing))}")
    out = frame.loc[:, FEATURES].copy()
    if not out["Type"].isin(["L", "M", "H"]).all():
        raise ValueError("Type must be L, M or H.")
    for name in FEATURES[1:]:
        out[name] = pd.to_numeric(out[name], errors="coerce")
        if not np.isfinite(out[name]).all():
            raise ValueError(f"{name} must contain finite numbers.")
    if (out[list(FEATURES[1:4])] <= 0).any().any():
        raise ValueError("Temperatures and speed must be positive.")
    if (out[list(FEATURES[4:])] < 0).any().any():
        raise ValueError("Torque and tool wear must be nonnegative.")
    return out


def engineered(frame):
    out = validate_inputs(frame)
    out[EXTRA[0]] = out[FEATURES[2]] - out[FEATURES[1]]
    out[EXTRA[1]] = out[FEATURES[3]] * out[FEATURES[4]] * 2 * np.pi / 60
    out[EXTRA[2]] = out[FEATURES[4]] * out[FEATURES[5]]
    return out


def load_data(path=DATA):
    df = pd.read_csv(path)
    validate_inputs(df)
    if not df[TARGET].isin([0, 1]).all() or df[TARGET].nunique() != 2:
        raise ValueError("Expected two machine failure labels.")
    return df


def split_data(df):
    """Ordered split to reduce optimistic results from adjacent random-walk rows."""
    a, b = int(0.7 * len(df)), int(0.85 * len(df))
    return [(engineered(sub), sub[TARGET].to_numpy()) for sub in
            (df.iloc[:a], df.iloc[a:b], df.iloc[b:])]


def pipeline(classifier):
    transform = ColumnTransformer([
        ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["Type"]),
        ("numeric", StandardScaler(), list(FEATURES[1:]) + list(EXTRA)),
    ])
    return Pipeline([("preprocess", transform), ("classifier", classifier)])


def choose_threshold(y, score):
    # Choose the threshold on validation only. F2 favors recall over precision.
    thresholds = np.unique(np.r_[0.01, np.arange(0.025, 1, 0.025)])
    return float(max(thresholds, key=lambda t: (fbeta_score(y, score >= t, beta=2,
                 zero_division=0), -t)))


def metrics(y, score, threshold):
    pred = score >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"average_precision": float(average_precision_score(y, score)),
            "roc_auc": float(roc_auc_score(y, score)),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "f2": float(fbeta_score(y, pred, beta=2, zero_division=0)),
            "threshold": float(threshold), "tn": int(tn), "fp": int(fp),
            "fn": int(fn), "tp": int(tp)}


def data_sha256(path=DATA):
    """SHA-256 of the original CSV bytes, regardless of compression."""
    path = Path(path)
    raw = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
    return hashlib.sha256(raw).hexdigest()


def train(path=DATA):
    df = load_data(path)
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = split_data(df)
    candidates = {
        "Logistic regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED),
        "Random forest": RandomForestClassifier(n_estimators=160, max_depth=10,
            min_samples_leaf=2, class_weight="balanced_subsample", n_jobs=1, random_state=SEED),
    }
    selection, fitted = {}, {}
    for name, model in candidates.items():
        fitted[name] = pipeline(model).fit(x_train, y_train)
        val_score = fitted[name].predict_proba(x_val)[:, 1]
        selection[name] = metrics(y_val, val_score, choose_threshold(y_val, val_score))
    winner = max(selection, key=lambda name: selection[name]["average_precision"])
    best = fitted[winner]
    threshold = selection[winner]["threshold"]
    baseline = DummyClassifier(strategy="prior").fit(x_train, y_train)
    info = {"dataset_rows": len(df), "data_sha256": data_sha256(path),
            "failure_count": int(df[TARGET].sum()), "selected_model": winner,
            "splits": {"train": {"rows": len(y_train), "failures": int(y_train.sum())},
                       "validation": {"rows": len(y_val), "failures": int(y_val.sum())},
                       "test": {"rows": len(y_test), "failures": int(y_test.sum())}},
            "validation": selection,
            "test": {winner: metrics(y_test, best.predict_proba(x_test)[:, 1], threshold),
                     "Prior-only baseline": metrics(y_test, baseline.predict_proba(x_test)[:, 1], 0.5)}}
    bounds = {name: (float(x_train[name].min()), float(x_train[name].max()))
              for name in FEATURES[1:]}
    return best, threshold, bounds, info


def predict(model, threshold, bounds, frame):
    validated = validate_inputs(frame)
    scores = model.predict_proba(engineered(validated))[:, 1]
    out = validated.copy()
    out["Failure score"] = scores
    out["Review"] = np.where(scores >= threshold, "Review recommended", "No model alert")
    out["Outside training range"] = np.logical_or.reduce(
        [~validated[name].between(*bounds[name]) for name in FEATURES[1:]])
    return out


if __name__ == "__main__":
    print(json.dumps(train()[3], indent=2))
