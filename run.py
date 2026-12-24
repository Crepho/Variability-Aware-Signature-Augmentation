"""Command line entry point for the two signature benchmarks."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from data_io import features, load
from training import train
from verification import INTERVALS, METHODS, Evaluation, calibrate

SPLITS = {"msds": (102, 100, 8), "mcyt": (130, 100, 20)}


def save(path, header, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["train", "evaluate", "calibrate", "all", "smoke"])
    p.add_argument("--dataset", choices=SPLITS, default="msds")
    p.add_argument("--profile", choices=["paper", "scripts"], default="paper")
    p.add_argument("--data", type=Path)
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument(
        "--methods", choices=list(METHODS) + ["all"], nargs="+", default=["combination"]
    )
    p.add_argument("--r", type=int, nargs="+", default=[1, 2, 3, 4])
    p.add_argument("--d", type=int, nargs="+", default=[20])
    p.add_argument("--calibrated", action="store_true")
    p.add_argument("--tag", default="results")
    args = p.parse_args()
    if (
        not args.tag.replace("-", "").replace("_", "").isalnum()
        or args.tag == "training"
    ):
        p.error("Use a simple result name other than training.")
    name = args.dataset
    ms = name == "msds"
    demo = args.stage == "smoke"
    split = SPLITS[name]
    out = args.out / name / args.profile / ("smoke" if demo else "full")
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    paper = args.profile == "paper"
    if demo:
        split = (3, 2, 2)
        args.epochs = args.repeats = 1
        args.d, args.r, args.methods = [2], [1], ["all"]
        print("Synthetic smoke test. Discard all metrics.")
    if min(args.r + args.d + [args.epochs, args.repeats]) < 1 or max(args.r) >= (
        10 if ms else 25
    ):
        p.error(
            "Positive arguments required. Reserve at least one genuine test sample."
        )
    _, a, _ = split
    if args.stage in ("all", "train", "smoke"):
        if demo:
            trajectories = [
                features(rng.normal(size=(32, 4)), paper)
                for _ in range(7 * (2 if ms else 1) * 2 * 4)
            ]
            x = torch.stack(trajectories).reshape(7, -1, 2, 4, 11, 512)
        else:
            x = load(args.data or Path("data") / name, ms, paper)
        (out / "intervals.json").unlink(missing_ok=True)
        (out / "complete.json").unlink(missing_ok=True)
        logs = train(x, split, args, out)
        save(
            out / "training.csv",
            ["network", "epoch", "loss", "writer_accuracy", "binary_accuracy"],
            logs,
        )
        (out / "complete.json").write_text(
            json.dumps(vars(args), default=str, indent=2)
        )
        if args.stage == "train":
            return
    if not (out / "complete.json").exists():
        p.error("Run train first for this dataset and profile.")
    x = torch.load(out / "embeddings.pt", map_location="cpu", weights_only=True)
    with threadpool_limits(limits=1):
        if args.stage == "calibrate" or demo:
            intervals = calibrate(
                x[:a],
                rng,
                **({"steps": 2, "count": 2, "copies": 2, "repeats": 1} if demo else {}),
            )
            save(
                out / "pso.csv",
                ["target", "low", "high", "abs_silhouette", "seconds_per_search"],
                [[k, *row] for k, row in zip("gf", intervals, strict=True)],
            )
            (out / "intervals.json").write_text(
                json.dumps([row[:2] for row in intervals])
            )
            if not demo:
                return
        if args.calibrated and not (out / "intervals.json").exists():
            p.error("Run calibrate after training before using --calibrated.")
        intervals = (
            json.loads((out / "intervals.json").read_text())
            if args.calibrated or demo
            else INTERVALS[name]
        )
        ev = Evaluation(x, a, out, intervals, paper)
        rows = []
        for method in METHODS if "all" in args.methods else args.methods:
            for r in args.r:
                for d in [0] if method == "baseline" else args.d:
                    values = [
                        ev.run(method, r, d, args.seed + j)
                        for j in range(1 if method == "baseline" else args.repeats)
                    ]
                    means = np.mean(values, axis=1)
                    if not np.isfinite(means).all():
                        raise ValueError("Nonfinite EER")
                    row = [
                        method,
                        r,
                        d,
                        np.mean(means),
                        np.std(means),
                        json.dumps(values),
                    ]
                    print(row[:5], flush=True)
                    rows.append(row)
        save(
            out / (args.tag + ".csv"),
            ["method", "r", "d", "mean_eer_pct", "std_pct", "session_eers_by_repeat"],
            rows,
        )
        (out / (args.tag + ".json")).write_text(
            json.dumps(dict(vars(args), intervals=intervals), default=str, indent=2)
        )


if __name__ == "__main__":
    torch.set_num_threads(2)
    main()
