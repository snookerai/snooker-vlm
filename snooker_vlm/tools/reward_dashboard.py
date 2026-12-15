#!/usr/bin/env python3
"""Follow saved train rollouts and publish existing reward components to TB.

No inference or scoring is rerun. Invalid predictions contribute zero geometry
reward, as in training. Every exported batch must reconstruct recorded rewards.
"""
import argparse
import fcntl
import json
import math
import time
from pathlib import Path

import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from tensorboard.compat.proto import event_pb2, summary_pb2
from tensorboard.summary.writer.event_file_writer import EventFileWriter


def aggregate(rows, weights, version='v1'):
    if version not in ('v1', '20261105_01'):
        raise ValueError(f'Unknown reward version: {version}')
    if not rows:
        raise ValueError("Empty rollout")
    totals = {}
    for row in rows:
        details = row.get("reward_extra_item") or {}
        raw = {"format": float(row.get("format_reward", 0))}
        raw.update({k: float(details.get(k + "_reward", 0)) for k in ("start", "contact", "end", "route")})
        if version == '20261105_01':
            raw['count'] = float(details.get('count_reward', 0))
        contributions = {k: weights[k] * v for k, v in raw.items()}
        if version == '20261105_01':
            contributions['invalid'] = float(details.get('invalid_contribution', 0))
        contributions["repetition"] = weights["repetition"] * float(row.get("repetition_penalty", 0))
        contributions["overlong"] = float(row.get("overlong_reward", 0))
        # rollout `score` is the scorer output, before DAPO's length penalty.
        expected = float(row["score"]) + contributions["overlong"]
        if not math.isclose(sum(contributions.values()), expected, rel_tol=1e-5, abs_tol=1e-6):
            raise ValueError("Reward components do not reproduce recorded score")
        for group, values in [("raw", raw), ("contribution", contributions)]:
            for key, value in values.items():
                if not math.isfinite(value):
                    raise ValueError("Non-finite reward component")
                tag = f"snooker_reward/{group}/{key}"
                totals[tag] = totals.get(tag, 0.0) + value
    return {k: v / len(rows) for k, v in totals.items()}


def follow(job, logdir, watch=False):
    # Only one exporter may write this run's breakdown at a time.
    with (job / "reward-dashboard.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg = yaml.safe_load((job / "train/reward_config.yaml").read_text())["snooker"]
        weights, version = cfg['weights'], cfg.get('version', 'v1')
        events = EventAccumulator(str(logdir), size_guidance={"scalars": 0})
        events.Reload()
        tag = "snooker_reward/contribution/overlong"
        done = {r.step for r in events.Scalars(tag)} if tag in events.Tags()["scalars"] else set()
        writer = EventFileWriter(str(logdir), filename_suffix=".snooker-reward-breakdown")
        try:
            while True:
                metric_lines = (job / "train-metrics.jsonl").read_bytes().splitlines(keepends=True)
                for line in metric_lines:
                    # Ignore a partially written final JSON line until the next poll.
                    if not line.endswith(b"\n"):
                        continue
                    metric = json.loads(line)
                    step = int(metric["step"])
                    if step in done:
                        continue
                    path = job / "train-rollouts" / f"{step}.jsonl"
                    if not path.exists():
                        continue
                    rows = [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
                    if any(int(r["step"]) != step for r in rows):
                        raise ValueError("Mismatched rollout step")
                    values = aggregate(rows, weights, version)
                    total = sum(v for k, v in values.items() if "/contribution/" in k)
                    if not math.isclose(total, metric["data"]["critic/score/mean"], rel_tol=1e-5, abs_tol=1e-6):
                        raise ValueError(f"Batch reward mismatch at step {step}")
                    writer.add_event(event_pb2.Event(
                        wall_time=path.stat().st_mtime, step=step,
                        summary=summary_pb2.Summary(value=[summary_pb2.Summary.Value(tag=k, simple_value=v) for k, v in values.items()]),
                    ))
                    writer.flush()
                    done.add(step)
                    print(f"Exported step {step}: {len(rows)} responses; reward={total:.6f}", flush=True)
                state = json.loads((job / "status.json").read_text())["state"]
                if not watch or state in ("training_completed", "failed"):
                    break
                time.sleep(15)
        finally:
            writer.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--job", type=Path, required=True)
    p.add_argument("--logdir", type=Path, required=True)
    p.add_argument("--watch", action="store_true")
    a = p.parse_args()
    follow(a.job, a.logdir, a.watch)
