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
    args = parser.parse_args()

    rows = json.loads(args.results.read_text())
    if not rows or any(not math.isfinite(row["ivey"]) or row["ivey"] < 0 for row in rows):
        parser.error("expected finite, nonnegative Ivey exploitability measurements")
    hands = [row["epoch"] * 100_000 for row in rows]
    losses = [row["ivey"] for row in rows]
    positive = [(x, y) for x, y in zip(hands, losses) if y > 0]

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    if positive:
        ax.plot(*zip(*positive), marker=".", label="Exact Ivey")
    if 0 in losses:
        floor = min([1.0] + [y for _, y in positive]) / 2
        ax.scatter([x for x, y in zip(hands, losses) if y == 0],
                   [floor] * losses.count(0), marker="v", label="Zero (shown at plot floor)")
    ax.axhline(1, linestyle="--", color="0.4", label="1 mbb/hand target")
    ax.set(xlabel="Self-play hands", ylabel="Exploitability (mbb/hand)", yscale="log")
    ax.ticklabel_format(axis="x", style="plain", useOffset=False)
    ax.grid(axis="y", which="both", alpha=0.25)
    ax.legend()
    fig.savefig(args.output, metadata={"Date": None})


if __name__ == "__main__":
    main()
