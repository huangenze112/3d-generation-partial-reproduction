"""Compare direct O-Voxel conversion with official shape SC-VAE round trips."""
from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path

import six

sys.modules.setdefault("six.moves", six.moves)
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "co3d_scvae_20261203" / "summary.json"


def main() -> None:
    records = json.loads(SOURCE.read_text(encoding="utf-8"))
    successful = [record for record in records if record["status"] == "ok"]
    if not successful:
        raise RuntimeError("No successful SC-VAE records")
    with (HERE / "co3d_scvae_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, sorted({key for row in records for key in row}))
        writer.writeheader()
        writer.writerows(records)
    summary = {
        "n_independent_objects": len({r["item_id"] for r in successful}),
        "n_successful_resolution_cases": len(successful),
        "n_scvae_md_greater_than_direct": sum(r["scvae_md_x1e6"] > r["direct_md_x1e6"] for r in successful),
        "n_scvae_fscore_lower_than_direct": sum(r["scvae_fscore"] < r["direct_fscore"] for r in successful),
        "by_resolution": {},
        "metric_scope": "Both outputs compared with the same TRELLIS-generated input mesh; shape only, no material.",
    }
    for resolution in (256, 512):
        rows = [r for r in successful if r["resolution"] == resolution]
        summary["by_resolution"][str(resolution)] = {
            "n_objects": len(rows),
            "mean_direct_md_x1e6": statistics.mean(r["direct_md_x1e6"] for r in rows),
            "mean_scvae_md_x1e6": statistics.mean(r["scvae_md_x1e6"] for r in rows),
            "mean_direct_fscore": statistics.mean(r["direct_fscore"] for r in rows),
            "mean_scvae_fscore": statistics.mean(r["scvae_fscore"] for r in rows),
            "median_latent_tokens": statistics.median(r["latent_tokens"] for r in rows),
        }
    (HERE / "co3d_scvae_aggregate.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    x = list(range(len(successful)))
    for axis, direct_key, learned_key, title, ylabel in (
        (axes[0], "direct_md_x1e6", "scvae_md_x1e6", "Mesh distance ↓", "MD × 10⁶"),
        (axes[1], "direct_fscore", "scvae_fscore", "Mesh F-score ↑", "F-score"),
    ):
        axis.bar([v - 0.19 for v in x], [r[direct_key] for r in successful], 0.38,
                 label="direct O-Voxel", color="#F4B000")
        axis.bar([v + 0.19 for v in x], [r[learned_key] for r in successful], 0.38,
                 label="shape SC-VAE", color="#287AA5")
        axis.set_title(title)
        axis.set_ylabel(ylabel)
        axis.set_xticks(x, [r["item_id"].split("_")[0] + "\n" + str(r["resolution"]) for r in successful],
                        rotation=45, ha="right", fontsize=8)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_yscale("log")
    axes[1].set_ylim(0, 1.05)
    axes[0].legend(frameon=False)
    fig.suptitle("Real-photo derived meshes: direct conversion vs shape compression", fontsize=12)
    fig.savefig(HERE / "co3d_scvae_vs_direct.png", dpi=180)
    plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
