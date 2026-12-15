"""Offline prediction evaluation. Never called by training or used as its reward.

Input JSONL rows: {id, prediction: {points: ...}, ground_truth: {points: ...}}.
Report invalid rate and raw normalized-coordinate distances; no reward weights.
"""
import argparse
import json
from pathlib import Path
from statistics import mean, median
from snooker_vlm.geometry import trajectory, trajectory_distances, resample, discrete_frechet


def evaluate(rows, samples=128):
    errors, valid, invalid, counts, post = [], 0, 0, [], []
    for row in rows:
        truth, pred = trajectory(row.get("ground_truth")), trajectory(row.get("prediction"))
        if truth is None:
            continue
        valid += 1
        if pred is None:
            invalid += 1
            continue
        errors.append(trajectory_distances(pred, truth, samples))
        counts.append(len(pred)==len(truth))
        post.append(discrete_frechet(resample(pred[1:], samples), resample(truth[1:], samples)))
    return {"reference_count": valid, "invalid_predictions": invalid,
            "invalid_rate": invalid / valid if valid else None,
            "point_count_accuracy_valid": mean(counts) if counts else None,
            "post_contact_distance_1k": {"mean": mean(post), "median": median(post)} if post else {},
            "distance_1k": {key: {"mean": mean(e[key] for e in errors), "median": median(e[key] for e in errors)}
                            for key in ("start", "contact", "end", "route")} if errors else {}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(json.loads(line) for line in args.predictions.read_text().splitlines()), indent=2))
