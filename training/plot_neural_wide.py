"""SPDX-License-Identifier: BSL-1.0"""
import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["svg.hashsalt"] = "negamix-ivey"
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description="Plot exact Ivey exploitability")
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--nash-milestones", action="store_true")
    args = parser.parse_args()

    rows = json.loads(args.results.read_text())
    fields = {"ivey": "Exact Ivey exploitability", "nash_loss": "Loss vs. Nash reference"}
    if not rows or any(not math.isfinite(row[key]) for row in rows for key in fields):
        parser.error("expected finite Ivey and Nash measurements")

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for key, label in fields.items():
        epochs = [row["epoch"] for row in rows]
        losses = [row[key] if row[key] > 0 else math.nan for row in rows]
        omitted = sum(math.isnan(loss) for loss in losses)
        if omitted:
            label += f" ({omitted} nonpositive values omitted)"
        ax.plot(epochs, losses, marker=".", markersize=3, label=label)
    if args.nash_milestones:
        ax.axhline(1, linestyle="--", color="0.4", label="1 mbb/hand Nash milestone")
        ax.axhline(.1, linestyle=":", color="0.4", label="0.1 mbb/hand Nash target")
    else:
        ax.axhline(1, linestyle="--", color="0.4", label="1 mbb/hand Ivey target")
    ax.set(xlabel="Training epoch (100,000 hands per epoch)",
           ylabel="mbb/hand", yscale="log")
    ax.ticklabel_format(axis="x", style="plain", useOffset=False)
    ax.grid(axis="y", which="both", alpha=0.25)
    ax.legend()
    fig.savefig(args.output, metadata={"Date": None})
    if args.output.suffix.lower() == ".svg":
        args.output.write_text("\n".join(line.rstrip() for line in args.output.read_text().splitlines()) + "\n")


if __name__ == "__main__":
    main()
