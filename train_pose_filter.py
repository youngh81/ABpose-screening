#!/usr/bin/env python3
"""Train pose-quality filters from interface-aware Boltz/PyRosetta features."""

from __future__ import annotations

import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path

from train_pose_reranker import FEATURES, feature_dict, mean, median, to_float, write_tsv


OUT_DIR = Path("data/boltz_gold300_300_evobind_hhblits")
FEATURE_TABLE = OUT_DIR / "interface_feature_matrix_with_pyrosetta.tsv"
MODEL_DIR = OUT_DIR / "pose_filter"


TARGETS = {
    "strict_pose": lambda r: to_float(r, "native_interface_ca_rmsd", 999.0) <= 2.0 and to_float(r, "dockq_like") >= 0.80,
    "usable_pose": lambda r: to_float(r, "native_interface_ca_rmsd", 999.0) <= 4.0 and to_float(r, "dockq_like") >= 0.49,
}


def read_tsv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def make_folds(case_ids: list[str], n_folds: int = 5) -> list[list[str]]:
    ids = sorted(case_ids)
    rng = random.Random(17)
    rng.shuffle(ids)
    return [ids[i::n_folds] for i in range(n_folds)]


def fit_scaler(rows: list[dict]) -> tuple[dict[str, float], dict[str, float]]:
    values = {name: [feature_dict(row)[name] for row in rows] for name in FEATURES}
    centers = {name: mean(vals) for name, vals in values.items()}
    scales = {}
    for name, vals in values.items():
        var = mean((v - centers[name]) ** 2 for v in vals)
        scales[name] = math.sqrt(var) or 1.0
    return centers, scales


def vectorize(row: dict, centers: dict[str, float], scales: dict[str, float]) -> list[float]:
    feats = feature_dict(row)
    return [(feats[name] - centers[name]) / scales[name] for name in FEATURES]


def dot(weights: list[float], xs: list[float]) -> float:
    return sum(w * x for w, x in zip(weights, xs))


def sigmoid(x: float) -> float:
    if x > 40:
        return 1.0
    if x < -40:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def train_logistic(rows: list[dict], labels: dict[int, int], centers: dict[str, float], scales: dict[str, float]) -> tuple[list[float], float]:
    rng = random.Random(31)
    examples = [(vectorize(row, centers, scales), labels[id(row)]) for row in rows]
    pos = sum(y for _x, y in examples)
    neg = len(examples) - pos
    pos_weight = len(examples) / (2 * pos) if pos else 1.0
    neg_weight = len(examples) / (2 * neg) if neg else 1.0
    weights = [0.0 for _ in FEATURES]
    bias = 0.0
    lr = 0.035
    l2 = 0.0015
    for epoch in range(900):
        rng.shuffle(examples)
        rate = lr / (1.0 + epoch / 250)
        for xs, y in examples:
            pred = sigmoid(dot(weights, xs) + bias)
            sample_weight = pos_weight if y else neg_weight
            grad = (y - pred) * sample_weight
            for idx, x in enumerate(xs):
                weights[idx] += rate * (grad * x - l2 * weights[idx])
            bias += rate * grad
    return weights, bias


def predict(row: dict, model: dict) -> float:
    xs = vectorize(row, model["centers"], model["scales"])
    return sigmoid(dot(model["weights"], xs) + model["bias"])


def roc_auc(labels: list[int], scores: list[float]) -> float:
    pairs = sorted(zip(scores, labels), key=lambda x: x[0])
    pos = sum(labels)
    neg = len(labels) - pos
    if pos == 0 or neg == 0:
        return float("nan")
    rank_sum = 0.0
    idx = 0
    while idx < len(pairs):
        end = idx + 1
        while end < len(pairs) and pairs[end][0] == pairs[idx][0]:
            end += 1
        avg_rank = (idx + 1 + end) / 2
        rank_sum += avg_rank * sum(label for _score, label in pairs[idx:end])
        idx = end
    return (rank_sum - pos * (pos + 1) / 2) / (pos * neg)


def pr_auc(labels: list[int], scores: list[float]) -> float:
    pairs = sorted(zip(scores, labels), key=lambda x: x[0], reverse=True)
    pos = sum(labels)
    if pos == 0:
        return float("nan")
    tp = 0
    fp = 0
    prev_recall = 0.0
    area = 0.0
    for _score, label in pairs:
        if label:
            tp += 1
        else:
            fp += 1
        recall = tp / pos
        precision = tp / (tp + fp)
        area += (recall - prev_recall) * precision
        prev_recall = recall
    return area


def threshold_metrics(labels: list[int], scores: list[float], threshold: float) -> dict:
    tp = fp = tn = fn = 0
    for y, s in zip(labels, scores):
        pred = s >= threshold
        if pred and y:
            tp += 1
        elif pred:
            fp += 1
        elif y:
            fn += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    return {"threshold": threshold, "precision": precision, "recall": recall, "f1": f1, "specificity": specificity, "tp": tp, "fp": fp, "tn": tn, "fn": fn}


def best_threshold(labels: list[int], scores: list[float]) -> float:
    candidates = sorted(set(scores))
    best = (0.0, 0.5)
    for threshold in candidates:
        metrics = threshold_metrics(labels, scores, threshold)
        if metrics["f1"] > best[0]:
            best = (metrics["f1"], threshold)
    return best[1]


def summarize_pose_quality(rows: list[dict]) -> dict:
    dockq = [to_float(row, "dockq_like") for row in rows]
    rmsd = [to_float(row, "native_interface_ca_rmsd") for row in rows]
    return {
        "n": len(rows),
        "mean_dockq_like": mean(dockq),
        "median_dockq_like": median(dockq),
        "median_native_interface_ca_rmsd": median(rmsd),
        "fraction_rmsd_le_2A": mean(v <= 2.0 for v in rmsd),
        "fraction_rmsd_le_4A": mean(v <= 4.0 for v in rmsd),
        "fraction_dockq_ge_0.49": mean(v >= 0.49 for v in dockq),
        "fraction_dockq_ge_0.80": mean(v >= 0.80 for v in dockq),
    }


def evaluate_target(rows: list[dict], target_name: str, target_fn) -> tuple[list[dict], dict, dict]:
    cases = sorted({row["case_id"] for row in rows})
    folds = make_folds(cases, 5)
    cv_rows = []
    all_labels = []
    all_scores = []
    thresholds = []
    for fold_idx, test_cases in enumerate(folds, 1):
        test_set = set(test_cases)
        train_rows = [row for row in rows if row["case_id"] not in test_set]
        test_rows = [row for row in rows if row["case_id"] in test_set]
        train_labels = {id(row): int(target_fn(row)) for row in train_rows}
        centers, scales = fit_scaler(train_rows)
        weights, bias = train_logistic(train_rows, train_labels, centers, scales)
        model = {"features": FEATURES, "weights": weights, "bias": bias, "centers": centers, "scales": scales}
        train_scores = [predict(row, model) for row in train_rows]
        threshold = best_threshold([train_labels[id(row)] for row in train_rows], train_scores)
        thresholds.append(threshold)
        for row in test_rows:
            label = int(target_fn(row))
            score = predict(row, model)
            all_labels.append(label)
            all_scores.append(score)
            out = {
                "target": target_name,
                "fold": fold_idx,
                "case_id": row["case_id"],
                "sample_index": row["sample_index"],
                "filter_score": f"{score:.8f}",
                "label": label,
                "dockq_like": row["dockq_like"],
                "native_interface_ca_rmsd": row["native_interface_ca_rmsd"],
                "contact_f1": row["contact_f1"],
                "threshold": f"{threshold:.8f}",
            }
            cv_rows.append(out)
        print(f"{target_name}: fold {fold_idx}/5 done", flush=True)

    threshold = median(thresholds)
    pose_metrics = threshold_metrics(all_labels, all_scores, threshold)
    pose_metrics.update({"roc_auc": roc_auc(all_labels, all_scores), "pr_auc": pr_auc(all_labels, all_scores), "positive_rate": mean(all_labels)})

    by_case = defaultdict(list)
    row_by_key = {(row["case_id"], row["sample_index"]): row for row in rows}
    for pred in cv_rows:
        by_case[pred["case_id"]].append(pred)

    chosen_filter = []
    chosen_top1 = []
    chosen_oracle = []
    accepted = []
    for case_id, preds in by_case.items():
        preds = sorted(preds, key=lambda r: int(r["sample_index"]))
        case_rows = [row_by_key[(case_id, pred["sample_index"])] for pred in preds]
        chosen_top1.append(case_rows[0])
        chosen_filter.append(row_by_key[(case_id, max(preds, key=lambda r: float(r["filter_score"]))["sample_index"])])
        chosen_oracle.append(max(case_rows, key=lambda r: to_float(r, "dockq_like")))
        accepted.extend(row_by_key[(case_id, pred["sample_index"])] for pred in preds if float(pred["filter_score"]) >= threshold)

    summary = {
        "target": target_name,
        "pose_level": pose_metrics,
        "threshold_median": threshold,
        "top1_case_choice": summarize_pose_quality(chosen_top1),
        "filter_case_choice": summarize_pose_quality(chosen_filter),
        "oracle_case_choice": summarize_pose_quality(chosen_oracle),
        "accepted_pose_pool": summarize_pose_quality(accepted),
        "accepted_pose_count": len(accepted),
    }

    centers, scales = fit_scaler(rows)
    labels = {id(row): int(target_fn(row)) for row in rows}
    weights, bias = train_logistic(rows, labels, centers, scales)
    final_model = {
        "target": target_name,
        "features": FEATURES,
        "weights": weights,
        "bias": bias,
        "centers": centers,
        "scales": scales,
        "threshold": threshold,
        "label_definition": "strict_pose: RMSD<=2A and DockQ>=0.80; usable_pose: RMSD<=4A and DockQ>=0.49",
    }
    return cv_rows, summary, final_model


def main() -> int:
    rows = read_tsv(FEATURE_TABLE)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    all_cv_rows = []
    summaries = {}
    for name, fn in TARGETS.items():
        cv_rows, summary, model = evaluate_target(rows, name, fn)
        all_cv_rows.extend(cv_rows)
        summaries[name] = summary
        (MODEL_DIR / f"{name}_filter_model.json").write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")
        weight_rows = [
            {"target": name, "feature": feat, "weight": f"{weight:.8f}", "center": f"{model['centers'][feat]:.8g}", "scale": f"{model['scales'][feat]:.8g}"}
            for feat, weight in sorted(zip(FEATURES, model["weights"]), key=lambda item: abs(item[1]), reverse=True)
        ]
        write_tsv(MODEL_DIR / f"{name}_feature_weights.tsv", weight_rows, ["target", "feature", "weight", "center", "scale"])
    write_tsv(MODEL_DIR / "pose_filter_cv_predictions.tsv", all_cv_rows, list(all_cv_rows[0].keys()))
    (MODEL_DIR / "pose_filter_cv_summary.json").write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summaries, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
