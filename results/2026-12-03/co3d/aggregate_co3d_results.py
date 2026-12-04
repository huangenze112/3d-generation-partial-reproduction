"""Summarize real-photo TRELLIS -> O-Voxel results by independent CO3D object."""
from __future__ import annotations

import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import six

sys.modules.setdefault("six.moves", six.moves)
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
INPUTS = HERE / "co3d_inputs_v2_20261203"
TRELLIS = HERE / "co3d_trellis_20261203"
OVOXEL = HERE / "co3d_ovoxel_20261203"


def main() -> None:
    manifest = json.loads((INPUTS / "manifest.json").read_text(encoding="utf-8"))
    raw = json.loads((OVOXEL / "summary.json").read_text(encoding="utf-8"))
    objects = {item["item_id"] for item in manifest["items"]}
    successful = [record for record in raw if record["status"] == "ok"]
    by_object = defaultdict(list)
    for record in successful:
        by_object[record["item_id"]].append(record)
    if not successful:
        raise RuntimeError("No successful O-Voxel cases")
    rows = []
    for item_id in sorted(objects):
        cases = by_object[item_id]
        if not cases:
            continue
        row = {"item_id": item_id, "category": cases[0]["category"], "n_seed_meshes": len(cases)}
        for resolution in (256, 512):
            row[f"mean_md_x1e6_{resolution}"] = statistics.mean(case[f"md_x1e6_{resolution}"] for case in cases)
            row[f"mean_fscore_{resolution}"] = statistics.mean(case[f"fscore_{resolution}"] for case in cases)
            row[f"mean_vxz_mb_{resolution}"] = statistics.mean(case[f"vxz_{resolution}_bytes"] for case in cases) / 1e6
        rows.append(row)
    with (HERE / "co3d_per_object_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "n_downloaded_independent_objects": len(objects),
        "n_successful_generated_meshes": len(successful),
        "n_objects_with_successful_meshes": len(rows),
        "n_cases_512_lower_md": sum(case["md_x1e6_512"] < case["md_x1e6_256"] for case in successful),
        "mean_object_md_x1e6_256": statistics.mean(row["mean_md_x1e6_256"] for row in rows),
        "mean_object_md_x1e6_512": statistics.mean(row["mean_md_x1e6_512"] for row in rows),
        "mean_object_fscore_256": statistics.mean(row["mean_fscore_256"] for row in rows),
        "mean_object_fscore_512": statistics.mean(row["mean_fscore_512"] for row in rows),
        "metric_scope": "Input for O-Voxel is the TRELLIS generated mesh; MD/F-score measure conversion error, not image-to-3D correctness.",
        "statistical_unit": "CO3D object sequence; multiple seeds from one sequence are correlated.",
    }
    (HERE / "co3d_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    x = list(range(len(rows)))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), constrained_layout=True)
    for resolution, offset, color in ((256, -0.18, "#F4B000"), (512, 0.18, "#287AA5")):
        axes[0].bar([n + offset for n in x],
                    [max(row[f"mean_md_x1e6_{resolution}"], 1e-10) for row in rows],
                    width=0.35, label=f"{resolution}³", color=color)
        axes[1].bar([n + offset for n in x], [row[f"mean_fscore_{resolution}"] for row in rows],
                    width=0.35, label=f"{resolution}³", color=color)
        axes[2].bar([n + offset for n in x], [row[f"mean_vxz_mb_{resolution}"] for row in rows],
                    width=0.35, label=f"{resolution}³", color=color)
    labels = [row["item_id"].split("_")[0] + "\n" + row["item_id"].split("_")[1] for row in rows]
    for axis in axes:
        axis.set_xticks(x, labels, rotation=35, ha="right", fontsize=7)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_yscale("log")
    axes[0].set_title("O-Voxel mesh distance ↓")
    axes[0].set_ylabel("MD × 10⁶, log scale")
    axes[1].set_title("O-Voxel mesh F-score ↑")
    axes[1].set_ylim(0, 1.05)
    axes[2].set_title("O-Voxel storage")
    axes[2].set_ylabel("Mean .vxz size (MB) ↓")
    axes[0].legend(frameon=False)
    fig.suptitle("Real-photo inputs: TRELLIS-generated meshes converted by O-Voxel", fontsize=11)
    fig.savefig(HERE / "co3d_ovoxel_tradeoff.png", dpi=180)
    plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
