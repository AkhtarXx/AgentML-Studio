"""Replay Random Acts of Pizza with request-time features."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from benchmark.kaggle.mle_grading import PIN, grade


TASK = "random-acts-of-pizza"
TARGET = "requester_received_pizza"
NUMERIC = [
    "requester_account_age_in_days_at_request",
    "requester_days_since_first_post_on_raop_at_request",
    "requester_number_of_comments_at_request",
    "requester_number_of_comments_in_raop_at_request",
    "requester_number_of_posts_at_request",
    "requester_number_of_posts_on_raop_at_request",
    "requester_number_of_subreddits_at_request",
    "requester_upvotes_minus_downvotes_at_request",
    "requester_upvotes_plus_downvotes_at_request",
]


def features(rows):
    text = rows.request_title.fillna("") + " " + rows.request_text_edit_aware.fillna("")
    counts = rows[NUMERIC].astype(float)
    counts = np.sign(counts) * np.log1p(abs(counts))
    counts["request_words"] = np.log1p(text.str.split().str.len())
    counts["gratitude"] = text.str.contains(r"\b(?:thanks|thank you|grateful|appreciate)\b", case=False).astype(int)
    counts["link"] = text.str.contains(r"https?://", case=False).astype(int)
    timestamps = pd.to_datetime(rows.unix_timestamp_of_request_utc, unit="s", utc=True)
    counts["community_time"] = rows.unix_timestamp_of_request_utc / (86400 * 30)
    counts["weekday_sin"] = np.sin(2 * np.pi * timestamps.dt.dayofweek / 7)
    counts["weekday_cos"] = np.cos(2 * np.pi * timestamps.dt.dayofweek / 7)
    return counts.assign(text=text)


def run(checkout, data_dir, output):
    public = data_dir / TASK / "prepared" / "public"
    rows, test = (pd.DataFrame(json.loads((public / name).read_text(encoding="utf-8")))
                  for name in ("train.json", "test.json"))
    sample = pd.read_csv(public / "sampleSubmission.csv")
    if not rows.request_id.is_unique or not test.request_id.is_unique or not sample.request_id.equals(test.request_id):
        raise ValueError("Expected unique record identifiers in prepared row order")
    train, prediction = features(rows), features(test)
    labels = rows[TARGET].astype(int)
    fit, valid = train_test_split(np.arange(len(rows)), test_size=.2, stratify=labels, random_state=42)
    fields = [name for name in train.columns if name != "text"]
    numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    language = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50_000, sublinear_tf=True)
    components = {"text": (language, "text"), "metadata": (numeric, fields)}
    trials = {
        "text": ("text",), "metadata": ("metadata",), "text_and_metadata": ("text", "metadata"),
    }

    def learner(parts):
        transforms = [(name, *components[name]) for name in parts]
        return make_pipeline(ColumnTransformer(transforms), LogisticRegression(max_iter=500))

    validation = {"class_prior": .5}
    for name, parts in trials.items():
        pipeline = learner(parts).fit(train.iloc[fit], labels.iloc[fit])
        validation[name] = float(roc_auc_score(labels.iloc[valid], pipeline.predict_proba(train.iloc[valid])[:, 1]))
    selected = max(validation, key=validation.get)
    if selected == "class_prior":
        sample[TARGET] = labels.mean()
    else:
        sample[TARGET] = learner(trials[selected]).fit(train, labels).predict_proba(prediction)[:, 1]
    output.mkdir(parents=True, exist_ok=True)
    submission = output / "submission.csv"
    sample.to_csv(submission, index=False)
    return {
        "competition": TASK, "mle_bench_commit": PIN, "training_rows": len(rows), "prediction_rows": len(test),
        "validation_rows": len(valid), "selected": selected, "validation_roc_auc": validation,
        "submission_sha256": hashlib.sha256(submission.read_bytes()).hexdigest(),
        "official_grade": grade(checkout, data_dir, submission, TASK),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("checkout", "data_dir", "output"):
        parser.add_argument(arg, type=lambda value: Path(value).resolve())
    args = parser.parse_args()
    print(json.dumps(run(args.checkout, args.data_dir, args.output), indent=2, allow_nan=False))
